import os

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".triton_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", _CACHE_DIR)
os.environ.setdefault("TRITON_HOME", _CACHE_DIR)

import torch
import triton

from gpu_fused_bench import (
    MODEL_PATH,
    read_gguf_q4k_tensors,
    dequant_q4k_to_bf16_torch,
)
from gpu_rvq_bench import (
    gpu_kmeans,
    encode_vq_chunked,
    rvq_fused_matvec_g4_kernel,
    rvq_fused_matvec_g2_kernel,
)


def make_hadamard_matrix(b: int, device: str = "cuda") -> torch.Tensor:
    """Builds normalized orthogonal Walsh-Hadamard matrix H of shape (b, b), H @ H.T = I."""
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < b:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / (b ** 0.5)


@torch.no_grad()
def apply_fwht_blocks(w_f32: torch.Tensor, h_mat: torch.Tensor) -> torch.Tensor:
    """Applies block-wise FWHT along last dimension (cols must be divisible by B)."""
    b = h_mat.shape[0]
    orig_shape = w_f32.shape
    return (w_f32.view(-1, b) @ h_mat).view(orig_shape)


@torch.no_grad()
def build_fwht_rvq_layers(bf16_layers, h_mat: torch.Tensor, group_g: int, table_sizes: tuple):
    encoded_layers = []
    total_orig_bytes = 0
    total_comp_bytes = 0
    total_sq_err_orig_space = 0.0
    total_sq_ref_orig_space = 0.0

    for name, rows, cols, w_bf16 in bf16_layers:
        w_f32 = w_bf16.to(torch.float32)
        total_orig_bytes += rows * cols * 2
        total_sq_ref_orig_space += (w_f32 * w_f32).sum().item()

        # 1. Block-wise FWHT (B = 128) along input dim K
        w_rot = apply_fwht_blocks(w_f32, h_mat)

        # 2. Column-wise RMS normalization
        s_k = torch.sqrt((w_rot * w_rot).mean(dim=0)) + 1e-6  # (cols,)
        w_norm = (w_rot / s_k.unsqueeze(0)).view(-1, group_g)  # (N_vec, G)

        # 3. Additive RVQ K-Means on normalized rotated weights
        residual = w_norm.clone()
        recon_norm = torch.zeros_like(w_norm)
        tables = []
        indices = []

        for k in table_sizes:
            c = gpu_kmeans(residual, k=k, iters=10)
            idx = encode_vq_chunked(residual, c, chunk=32768)
            stage = c[idx]
            residual -= stage
            recon_norm += stage

            tables.append(c.to(torch.bfloat16).contiguous())
            total_comp_bytes += k * group_g * 2
            indices.append(idx.to(torch.uint8).contiguous())
            total_comp_bytes += w_norm.shape[0] * 1

        # Store s_k in BF16 (2 bytes * cols)
        s_k_bf16 = s_k.to(torch.bfloat16).contiguous()
        total_comp_bytes += cols * 2

        # Measure true reconstruction error in original weight space:
        # err = || (recon_norm * s_k) @ H^T - W ||^2 == || (recon_norm - w_norm) * s_k ||^2 (since H is orthogonal)
        err_rot = (residual.view(rows, cols)) * s_k.unsqueeze(0)
        total_sq_err_orig_space += (err_rot * err_rot).sum().item()

        encoded_layers.append((rows, cols, tables, indices, s_k_bf16))

    sqnr_db = 10.0 * torch.log10(torch.tensor(total_sq_ref_orig_space / max(total_sq_err_orig_space, 1e-12))).item()
    return {
        "layers": encoded_layers,
        "orig_bytes": total_orig_bytes,
        "comp_bytes": total_comp_bytes,
        "sqnr_db": sqnr_db,
    }


def bench_fwht_rvq(rvq_res, group_g: int, h_mat: torch.Tensor, x_bf16: torch.Tensor, y_ref_list, y_out: torch.Tensor):
    stages = len(rvq_res["layers"][0][2])
    kernel = rvq_fused_matvec_g4_kernel if group_g == 4 else rvq_fused_matvec_g2_kernel
    h_bf16 = h_mat.to(torch.bfloat16)
    b = h_mat.shape[0]

    # Verify Cosine Similarity of y = W_norm @ (FWHT(x) * s_k) vs exact cuBLAS W @ x
    cos_sims = []
    for idx_l, (rows, cols, tables, indices, s_k_bf16) in enumerate(rvq_res["layers"]):
        x_rot = (x_bf16[:cols].view(-1, b) @ h_bf16).view(cols)
        x_scaled = (x_rot * s_k_bf16).contiguous()

        t1, i1 = tables[0], indices[0]
        t2 = tables[1] if stages >= 2 else t1
        i2 = indices[1] if stages >= 2 else i1
        t3 = tables[2] if stages >= 3 else t1
        i3 = indices[2] if stages >= 3 else i1
        kernel[(rows,)](i1, t1, i2, t2, i3, t3, x_scaled, y_out[:rows], rows, cols, STAGES=stages, BLOCK_K=256)
        cos = torch.nn.functional.cosine_similarity(y_out[:rows], y_ref_list[idx_l], dim=0).item()
        cos_sims.append(cos)
    torch.cuda.synchronize()

    ITERS = 40
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(ITERS):
        for rows, cols, tables, indices, s_k_bf16 in rvq_res["layers"]:
            x_rot = (x_bf16[:cols].view(-1, b) @ h_bf16).view(cols)
            x_scaled = x_rot * s_k_bf16
            t1, i1 = tables[0], indices[0]
            t2 = tables[1] if stages >= 2 else t1
            i2 = indices[1] if stages >= 2 else i1
            t3 = tables[2] if stages >= 3 else t1
            i3 = indices[2] if stages >= 3 else i1
            kernel[(rows,)](i1, t1, i2, t2, i3, t3, x_scaled, y_out[:rows], rows, cols, STAGES=stages, BLOCK_K=256)
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / ITERS
    return ms, sum(cos_sims) / len(cos_sims)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {triton.__version__}")
    raw_tensors = read_gguf_q4k_tensors(MODEL_PATH, max_tensors=24)

    bf16_layers = []
    for name, rows, cols, raw in raw_tensors:
        assert cols % 128 == 0, f"cols={cols} not divisible by 128"
        w_bf16 = dequant_q4k_to_bf16_torch(raw, rows, cols)
        bf16_layers.append((name, rows, cols, w_bf16))

    h128 = make_hadamard_matrix(128, device="cuda")
    max_cols = max(l[2] for l in bf16_layers)
    max_rows = max(l[1] for l in bf16_layers)
    x_bf16 = (((torch.arange(max_cols, device="cuda") % 17) - 8).float() * 0.05).to(torch.bfloat16)
    y_out = torch.empty(max_rows, device="cuda", dtype=torch.float32)

    y_ref_list = [torch.mv(w, x_bf16[:c]).float() for _, r, c, w in bf16_layers]

    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        for _, r, c, w in bf16_layers:
            torch.mv(w, x_bf16[:c])
    torch.cuda.synchronize()
    s.record()
    for _ in range(40):
        for _, r, c, w in bf16_layers:
            torch.mv(w, x_bf16[:c])
    e.record()
    torch.cuda.synchronize()
    ms_cublas = s.elapsed_time(e) / 40
    total_gb = sum(r * c * 2 for _, r, c, _ in bf16_layers) / (1024 ** 3)
    print(f"Baseline cuBLAS BF16: {total_gb*1024:.2f} MB | {ms_cublas:.3f} ms/pass | {total_gb/(ms_cublas/1000):.2f} GB/s\n")

    configs = [
        ("FWHT128+RMS 256 G=4 [L1]",       4, (256,)),
        ("FWHT128+RMS 256 G=4 [L1+L2]",    4, (256, 256)),
        ("FWHT128+RMS 256 G=4 [L1+L2+L3]", 4, (256, 256, 256)),
        ("FWHT128+RMS 256 G=2 [L1]",       2, (256,)),
        ("FWHT128+RMS 256 G=2 [L1+L2]",    2, (256, 256)),
        ("FWHT128+RMS 256 G=2 [L1+L2+L3]", 2, (256, 256, 256)),
    ]

    print(f"{'Configuracao FWHT+RMS+RVQ':34s} | {'VRAM (MB)':9s} | {'%Orig':6s} | {'SQNR(dB)':8s} | {'CosSim(Wx)':10s} | {'Tempo':8s} | {'vs cuBLAS':9s}")
    print("-" * 102)
    for label, g, t_sizes in configs:
        res = build_fwht_rvq_layers(bf16_layers, h128, g, t_sizes)
        ms, cos = bench_fwht_rvq(res, g, h128, x_bf16, y_ref_list, y_out)
        mb = res["comp_bytes"] / (1024 ** 2)
        pct = 100.0 * res["comp_bytes"] / res["orig_bytes"]
        print(f"{label:34s} | {mb:9.2f} | {pct:5.2f}% | {res['sqnr_db']:8.2f} | {cos:10.6f} | {ms:6.3f}ms | {ms_cublas/ms:6.2f}x")
        del res
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
