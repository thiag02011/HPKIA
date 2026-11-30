import os
import time

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".triton_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", _CACHE_DIR)
os.environ.setdefault("TRITON_HOME", _CACHE_DIR)

import torch
import triton
import triton.language as tl

from gpu_fused_bench import (
    MODEL_PATH,
    read_gguf_q4k_tensors,
    dequant_q4k_to_bf16_torch,
)


def gpu_kmeans(data: torch.Tensor, k: int, iters: int = 12, sample_n: int = 65536) -> torch.Tensor:
    """Fast GPU K-Means on (N, G) float32 tensor, returning (k, G) centroids."""
    n = data.shape[0]
    if n > sample_n:
        idx = torch.randint(0, n, (sample_n,), device=data.device)
        pts = data[idx]
    else:
        pts = data

    # Init centroids from random sample points
    perm = torch.randperm(pts.shape[0], device=data.device)[:k]
    centroids = pts[perm].clone()
    pts_sq = (pts * pts).sum(dim=1, keepdim=True)  # (S, 1)

    for _ in range(iters):
        c_sq = (centroids * centroids).sum(dim=1).unsqueeze(0)  # (1, K)
        dists = pts_sq + c_sq - 2.0 * (pts @ centroids.t())
        assign = dists.argmin(dim=1)  # (S,)

        new_c = torch.zeros_like(centroids)
        counts = torch.zeros(k, device=data.device, dtype=torch.float32)
        new_c.index_add_(0, assign, pts)
        counts.index_add_(0, assign, torch.ones(pts.shape[0], device=data.device, dtype=torch.float32))
        mask = counts > 0
        centroids[mask] = new_c[mask] / counts[mask].unsqueeze(1)
    return centroids


@torch.no_grad()
def encode_vq_chunked(residual: torch.Tensor, centroids: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    """Assigns each row of residual (N, G) to nearest centroid in (K, G)."""
    n = residual.shape[0]
    out = torch.empty(n, device=residual.device, dtype=torch.int32)
    c_sq = (centroids * centroids).sum(dim=1).unsqueeze(0)
    c_t = centroids.t()
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        x = residual[start:end]
        x_sq = (x * x).sum(dim=1, keepdim=True)
        dists = x_sq + c_sq - 2.0 * (x @ c_t)
        out[start:end] = dists.argmin(dim=1).to(torch.int32)
    return out


@torch.no_grad()
def build_rvq_layers(bf16_layers, group_g: int, table_sizes: tuple):
    """
    Builds additive RVQ (L1, L1+L2, L1+L2+L3) for all layers.
    table_sizes: tuple of 1, 2, or 3 ints, e.g. (256, 256, 256) or (4096, 256, 16).
    """
    encoded_layers = []
    total_orig_bytes = 0
    total_table_bytes = 0
    total_idx_bytes = 0
    total_sq_err = 0.0
    total_sq_ref = 0.0

    for name, rows, cols, w_bf16 in bf16_layers:
        w_f32 = w_bf16.to(torch.float32).view(-1, group_g)  # (N_vec, G)
        n_vec = w_f32.shape[0]
        total_orig_bytes += rows * cols * 2
        total_sq_ref += (w_f32 * w_f32).sum().item()

        residual = w_f32.clone()
        tables = []
        indices = []
        bits_per_vec = 0

        for k in table_sizes:
            c = gpu_kmeans(residual, k=k, iters=10)
            idx = encode_vq_chunked(residual, c)
            recon_stage = c[idx]
            residual -= recon_stage

            tables.append(c.to(torch.bfloat16).contiguous())
            total_table_bytes += k * group_g * 2
            if k <= 256:
                indices.append(idx.to(torch.uint8).contiguous())
                total_idx_bytes += n_vec * 1
                bits_per_vec += 8
            else:
                indices.append(idx.to(torch.uint16).contiguous())
                total_idx_bytes += n_vec * 2
                bits_per_vec += 16

        total_sq_err += (residual * residual).sum().item()
        encoded_layers.append((rows, cols, tables, indices))

    rmse = (total_sq_err / (total_orig_bytes / 2)) ** 0.5
    rel_l2 = (total_sq_err / total_sq_ref) ** 0.5
    sqnr_db = 10.0 * torch.log10(torch.tensor(total_sq_ref / max(total_sq_err, 1e-12))).item()
    return {
        "layers": encoded_layers,
        "orig_bytes": total_orig_bytes,
        "comp_bytes": total_table_bytes + total_idx_bytes,
        "table_bytes": total_table_bytes,
        "idx_bytes": total_idx_bytes,
        "rmse": rmse,
        "rel_l2": rel_l2,
        "sqnr_db": sqnr_db,
    }


@triton.jit
def rvq_fused_matvec_g4_kernel(
    Idx1_ptr, T1_ptr,
    Idx2_ptr, T2_ptr,
    Idx3_ptr, T3_ptr,
    x_ptr, y_ptr,
    rows, cols,
    STAGES: tl.constexpr,
    BLOCK_K: tl.constexpr,  # 256 weights = 64 vectors of G=4
):
    row = tl.program_id(0)
    if row >= rows:
        return

    acc = 0.0
    n_vecs_per_row = cols // 4
    row_vec_base = row * n_vecs_per_row
    v_offs = tl.arange(0, BLOCK_K // 4)  # 64
    lane4 = tl.arange(0, 4)

    for k in range(0, cols, BLOCK_K):
        v_base = row_vec_base + (k // 4) + v_offs
        x_base = k + v_offs[:, None] * 4 + lane4[None, :]
        x_tile = tl.load(x_ptr + x_base).to(tl.float32)

        i1 = tl.load(Idx1_ptr + v_base).to(tl.int32)
        w = tl.load(T1_ptr + i1[:, None] * 4 + lane4[None, :]).to(tl.float32)

        if STAGES >= 2:
            i2 = tl.load(Idx2_ptr + v_base).to(tl.int32)
            w += tl.load(T2_ptr + i2[:, None] * 4 + lane4[None, :]).to(tl.float32)

        if STAGES >= 3:
            i3 = tl.load(Idx3_ptr + v_base).to(tl.int32)
            w += tl.load(T3_ptr + i3[:, None] * 4 + lane4[None, :]).to(tl.float32)

        acc += tl.sum(w * x_tile)

    tl.store(y_ptr + row, acc)


@triton.jit
def rvq_fused_matvec_g2_kernel(
    Idx1_ptr, T1_ptr,
    Idx2_ptr, T2_ptr,
    Idx3_ptr, T3_ptr,
    x_ptr, y_ptr,
    rows, cols,
    STAGES: tl.constexpr,
    BLOCK_K: tl.constexpr,  # 256 weights = 128 vectors of G=2
):
    row = tl.program_id(0)
    if row >= rows:
        return

    acc = 0.0
    n_vecs_per_row = cols // 2
    row_vec_base = row * n_vecs_per_row
    v_offs = tl.arange(0, BLOCK_K // 2)  # 128
    lane2 = tl.arange(0, 2)

    for k in range(0, cols, BLOCK_K):
        v_base = row_vec_base + (k // 2) + v_offs
        x_base = k + v_offs[:, None] * 2 + lane2[None, :]
        x_tile = tl.load(x_ptr + x_base).to(tl.float32)

        i1 = tl.load(Idx1_ptr + v_base).to(tl.int32)
        w = tl.load(T1_ptr + i1[:, None] * 2 + lane2[None, :]).to(tl.float32)

        if STAGES >= 2:
            i2 = tl.load(Idx2_ptr + v_base).to(tl.int32)
            w += tl.load(T2_ptr + i2[:, None] * 2 + lane2[None, :]).to(tl.float32)

        if STAGES >= 3:
            i3 = tl.load(Idx3_ptr + v_base).to(tl.int32)
            w += tl.load(T3_ptr + i3[:, None] * 2 + lane2[None, :]).to(tl.float32)

        acc += tl.sum(w * x_tile)

    tl.store(y_ptr + row, acc)


def bench_rvq_speed(rvq_res, group_g: int, x_bf16: torch.Tensor, y_ref_list, y_out: torch.Tensor):
    stages = len(rvq_res["layers"][0][2])
    kernel = rvq_fused_matvec_g4_kernel if group_g == 4 else rvq_fused_matvec_g2_kernel

    # Cosine similarity of MatVec output y_rvq vs y_bf16_exact
    cos_sims = []
    for idx_l, (rows, cols, tables, indices) in enumerate(rvq_res["layers"]):
        t1 = tables[0]
        i1 = indices[0]
        t2 = tables[1] if stages >= 2 else t1
        i2 = indices[1] if stages >= 2 else i1
        t3 = tables[2] if stages >= 3 else t1
        i3 = indices[2] if stages >= 3 else i1
        kernel[(rows,)](i1, t1, i2, t2, i3, t3, x_bf16[:cols], y_out[:rows], rows, cols, STAGES=stages, BLOCK_K=256)
        cos = torch.nn.functional.cosine_similarity(y_out[:rows], y_ref_list[idx_l], dim=0).item()
        cos_sims.append(cos)
    torch.cuda.synchronize()

    ITERS = 40
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(ITERS):
        for rows, cols, tables, indices in rvq_res["layers"]:
            t1, i1 = tables[0], indices[0]
            t2 = tables[1] if stages >= 2 else t1
            i2 = indices[1] if stages >= 2 else i1
            t3 = tables[2] if stages >= 3 else t1
            i3 = indices[2] if stages >= 3 else i1
            kernel[(rows,)](i1, t1, i2, t2, i3, t3, x_bf16[:cols], y_out[:rows], rows, cols, STAGES=stages, BLOCK_K=256)
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / ITERS
    return ms, sum(cos_sims) / len(cos_sims)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {triton.__version__}")
    raw_tensors = read_gguf_q4k_tensors(MODEL_PATH, max_tensors=24)

    bf16_layers = []
    for name, rows, cols, raw in raw_tensors:
        w_bf16 = dequant_q4k_to_bf16_torch(raw, rows, cols)
        bf16_layers.append((name, rows, cols, w_bf16))

    max_cols = max(l[2] for l in bf16_layers)
    max_rows = max(l[1] for l in bf16_layers)
    x_bf16 = (((torch.arange(max_cols, device="cuda") % 17) - 8).float() * 0.05).to(torch.bfloat16)
    y_out = torch.empty(max_rows, device="cuda", dtype=torch.float32)

    # Exact BF16 MatVec reference + cuBLAS baseline
    y_ref_list = []
    for _, rows, cols, w_bf16 in bf16_layers:
        y_ref_list.append(torch.mv(w_bf16, x_bf16[:cols]).float())

    # cuBLAS baseline
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        for _, rows, cols, w_bf16 in bf16_layers:
            torch.mv(w_bf16, x_bf16[:cols])
    torch.cuda.synchronize()
    s.record()
    for _ in range(40):
        for _, rows, cols, w_bf16 in bf16_layers:
            torch.mv(w_bf16, x_bf16[:cols])
    e.record()
    torch.cuda.synchronize()
    ms_cublas = s.elapsed_time(e) / 40
    total_gb = sum(r * c * 2 for _, r, c, _ in bf16_layers) / (1024 ** 3)
    print(f"Baseline cuBLAS BF16: {total_gb*1024:.2f} MB | {ms_cublas:.3f} ms/pass | {total_gb/(ms_cublas/1000):.2f} GB/s\n")

    configs = [
        ("256 (16x16) G=4 [L1]",            4, (256,)),
        ("256 (16x16) G=4 [L1+L2]",         4, (256, 256)),
        ("256 (16x16) G=4 [L1+L2+L3]",      4, (256, 256, 256)),
        ("256 (16x16) G=2 [L1]",            2, (256,)),
        ("256 (16x16) G=2 [L1+L2]",         2, (256, 256)),
        ("256 (16x16) G=2 [L1+L2+L3]",      2, (256, 256, 256)),
        ("Assimetrico G=4 [L1=4096]",       4, (4096,)),
        ("Assimetrico G=4 [L1=4096+L2=256]",4, (4096, 256)),
        ("Assimetrico G=4 [4096+256+16]",   4, (4096, 256, 16)),
    ]

    print(f"{'Configuracao RVQ':34s} | {'VRAM (MB)':9s} | {'%Orig':6s} | {'SQNR(dB)':8s} | {'CosSim(Wx)':10s} | {'Tempo':8s} | {'vs cuBLAS':9s}")
    print("-" * 102)
    for label, g, t_sizes in configs:
        res = build_rvq_layers(bf16_layers, g, t_sizes)
        ms, cos = bench_rvq_speed(res, g, x_bf16, y_ref_list, y_out)
        mb = res["comp_bytes"] / (1024 ** 2)
        pct = 100.0 * res["comp_bytes"] / res["orig_bytes"]
        print(f"{label:34s} | {mb:9.2f} | {pct:5.2f}% | {res['sqnr_db']:8.2f} | {cos:10.6f} | {ms:6.3f}ms | {ms_cublas/ms:6.2f}x")
        del res
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
