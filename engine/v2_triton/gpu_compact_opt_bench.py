import os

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
    matvec_tiny_soa_fused_kernel,
)
from gpu_rvq_fwht_bench import make_hadamard_matrix
from gpu_cudagraph_fwht_bench import fwht128_bf16_kernel, bench_with_cudagraph
from gpu_local_scale_rvq_bench import build_local_scale_rvq
from gpu_local64v_bench import rvq_u64_sk_local128_bv64_kernel


@triton.jit
def rvq_u64_sk_local128_bv128_evict_kernel(
    Idx1_ptr, T1_u64_ptr,
    Idx2_ptr, T2_u64_ptr,
    Rblk_ptr,
    x_rot_u64_ptr, sk_u64_ptr, y_ptr,
    rows, cols,
    BLOCK_V: tl.constexpr,  # 128 vectors of G=4 = 512 weights = 4 Local128 blocks!
):
    row = tl.program_id(0)
    if row >= rows:
        return

    acc = 0.0
    n_vecs_per_row = cols // 4
    blks_per_row = cols // 128
    row_vec_base = row * n_vecs_per_row
    row_blk_base = row * blks_per_row
    v_offs = tl.arange(0, BLOCK_V)  # 0..127
    q_idx = v_offs >> 5  # 0, 1, 2, 3 (each 32 vectors = 128 weights)

    for v in range(0, n_vecs_per_row, BLOCK_V):
        gv = row_vec_base + v + v_offs
        mask = (v + v_offs) < n_vecs_per_row

        px = tl.load(x_rot_u64_ptr + v + v_offs, mask=mask, other=0).to(tl.uint64)
        ps = tl.load(sk_u64_ptr + v + v_offs, mask=mask, other=0).to(tl.uint64)

        x0 = (px & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (ps & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((px >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((px >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((px >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        i1 = tl.load(Idx1_ptr + gv, mask=mask, other=0).to(tl.int32)
        i2 = tl.load(Idx2_ptr + gv, mask=mask, other=0).to(tl.int32)

        p1 = tl.load(T1_u64_ptr + i1, eviction_policy="evict_last").to(tl.uint64)
        p2 = tl.load(T2_u64_ptr + i2, eviction_policy="evict_last").to(tl.uint64)

        w0 = (p1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + (p2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 = ((p1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 = ((p1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 = ((p1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) + ((p2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        b_base = row_blk_base + (v // 32)
        b_mask = (v // 32 + q_idx) < blks_per_row
        r_scale = tl.load(Rblk_ptr + b_base + q_idx, mask=b_mask, other=0.0).to(tl.float32)

        acc += tl.sum((w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3) * r_scale)

    tl.store(y_ptr + row, acc)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {triton.__version__}")
    raw_tensors = read_gguf_q4k_tensors(MODEL_PATH, max_tensors=24)
    bf16_layers = [(n, r, c, dequant_q4k_to_bf16_torch(raw, r, c)) for n, r, c, raw in raw_tensors]
    h128 = make_hadamard_matrix(128, device="cuda")

    res = build_local_scale_rvq(bf16_layers, h128, b_row=128, stages=2)

    max_cols = max(l["cols"] for l in res["layers"])
    max_rows = max(l["rows"] for l in res["layers"])
    x_bf16 = (((torch.arange(max_cols, device="cuda") % 17) - 8).float() * 0.05).to(torch.bfloat16)
    x_rot_buf = torch.empty(max_cols, device="cuda", dtype=torch.bfloat16)
    x_rot_u64 = x_rot_buf.view(torch.int64)
    y_out = torch.empty(max_rows, device="cuda", dtype=torch.float32)
    y_cublas = torch.empty(max_rows, device="cuda", dtype=torch.bfloat16)
    y_refs = [torch.mv(l["w_bf16"], x_bf16[:l["cols"]]).float() for l in res["layers"]]

    ms_cublas = bench_with_cudagraph(
        lambda: [torch.mv(l["w_bf16"], x_bf16[:l["cols"]], out=y_cublas[:l["rows"]]) for l in res["layers"]],
        iters=100,
    )
    print(f"Baseline cuBLAS BF16 (CUDAGraph): 328.50 MB | {ms_cublas:.3f} ms/pass\n")

    def run_variant(use_hybrid: bool, use_bv128: bool):
        last_rot_cols = -1
        for l in res["layers"]:
            r, c = l["rows"], l["cols"]
            if use_hybrid and l["is_attn"]:
                ts = l["tiny_soa"]
                matvec_tiny_soa_fused_kernel[(r,)](
                    ts["nibbles"], ts["escapes"], ts["lows"], ts["esc_offsets"], ts["lut"],
                    x_bf16[:c], y_out[:r], r, c, BLOCK_K=256
                )
            else:
                if ("attn_q" in l["name"] or "attn_k" in l["name"] or "attn_v" in l["name"]) and last_rot_cols == c:
                    pass
                elif ("ffn_gate" in l["name"] or "ffn_up" in l["name"]) and last_rot_cols == c:
                    pass
                else:
                    fwht128_bf16_kernel[(c // 128,)](x_bf16[:c], x_rot_buf[:c])
                    last_rot_cols = c

                if use_bv128:
                    rvq_u64_sk_local128_bv128_evict_kernel[(r,)](
                        l["idxs"][0], l["t_u64s"][0], l["idxs"][1], l["t_u64s"][1],
                        l["r_blk"], x_rot_u64[:c // 4], l["sk_u64"][:c // 4], y_out[:r],
                        r, c, BLOCK_V=128
                    )
                else:
                    rvq_u64_sk_local128_bv64_kernel[(r,)](
                        l["idxs"][0], l["t_u64s"][0], l["idxs"][1], l["t_u64s"][1],
                        l["idxs"][0], l["t_u64s"][0],
                        l["r_blk"], x_rot_u64[:c // 4], l["sk_u64"][:c // 4], y_out[:r],
                        r, c, STAGES=2, BLOCK_V=64
                    )

    for label, hyb, bv128 in [
        ("A. Local128 [L1+L2] (BV=64)",                 False, False),
        ("B. Local128 [L1+L2] (+evict_last + BV=128)",  False, True),
        ("C. Hibrido Compacto (BV=64)",                 True,  False),
        ("D. Hibrido Compacto (+evict_last + BV=128)",  True,  True),
    ]:
        cos_l = []
        vram_b = 0
        last_rot_cols = -1
        for idx_l, l in enumerate(res["layers"]):
            r, c = l["rows"], l["cols"]
            if hyb and l["is_attn"]:
                ts = l["tiny_soa"]
                vram_b += ts["lut"].numel() + ts["nibbles"].numel() + ts["escapes"].numel() + ts["lows"].numel() + ts["esc_offsets"].numel() * 4
                matvec_tiny_soa_fused_kernel[(r,)](
                    ts["nibbles"], ts["escapes"], ts["lows"], ts["esc_offsets"], ts["lut"],
                    x_bf16[:c], y_out[:r], r, c, BLOCK_K=256
                )
            else:
                vram_b += c * 2 + l["r_blk"].numel() * 2 + 2 * (256 * 4 * 2 + l["idxs"][0].numel())
                if ("attn_q" in l["name"] or "attn_k" in l["name"] or "attn_v" in l["name"]) and last_rot_cols == c:
                    pass
                elif ("ffn_gate" in l["name"] or "ffn_up" in l["name"]) and last_rot_cols == c:
                    pass
                else:
                    fwht128_bf16_kernel[(c // 128,)](x_bf16[:c], x_rot_buf[:c])
                    last_rot_cols = c
                if bv128:
                    rvq_u64_sk_local128_bv128_evict_kernel[(r,)](l["idxs"][0], l["t_u64s"][0], l["idxs"][1], l["t_u64s"][1], l["r_blk"], x_rot_u64[:c // 4], l["sk_u64"][:c // 4], y_out[:r], r, c, BLOCK_V=128)
                else:
                    rvq_u64_sk_local128_bv64_kernel[(r,)](l["idxs"][0], l["t_u64s"][0], l["idxs"][1], l["t_u64s"][1], l["idxs"][0], l["t_u64s"][0], l["r_blk"], x_rot_u64[:c // 4], l["sk_u64"][:c // 4], y_out[:r], r, c, STAGES=2, BLOCK_V=64)
            cos_l.append(torch.nn.functional.cosine_similarity(y_out[:r], y_refs[idx_l], dim=0).item())
        torch.cuda.synchronize()

        ms = bench_with_cudagraph(lambda: run_variant(hyb, bv128), iters=100)
        print(f"{label:45s} | {vram_b/(1024**2):6.2f} MB | CosSim {sum(cos_l)/len(cos_l):.6f} | {ms:5.3f} ms ({ms_cublas/ms:.2f}x)")


if __name__ == "__main__":
    main()
