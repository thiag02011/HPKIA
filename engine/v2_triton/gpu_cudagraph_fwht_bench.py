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
from gpu_hybrid_u64_bench import prepare_layer_data


@triton.jit
def _fwht_stage(x, outer: tl.constexpr, h: tl.constexpr):
    t = tl.reshape(x, (outer, 2, h))
    tp = tl.permute(t, (0, 2, 1))
    a, b = tl.split(tp)
    ab = tl.join(a + b, a - b)
    return tl.reshape(tl.permute(ab, (0, 2, 1)), (128,))


@triton.jit
def fwht128_bf16_kernel(x_ptr, out_ptr):
    """Fused 128-element FWHT in registers (7 butterfly stages) -> BF16."""
    blk = tl.program_id(0)
    offs = blk * 128 + tl.arange(0, 128)
    x = tl.load(x_ptr + offs).to(tl.float32)

    # 7 butterfly stages in registers (h = 1, 2, 4, 8, 16, 32, 64)
    x = _fwht_stage(x, 64, 1)
    x = _fwht_stage(x, 32, 2)
    x = _fwht_stage(x, 16, 4)
    x = _fwht_stage(x, 8, 8)
    x = _fwht_stage(x, 4, 16)
    x = _fwht_stage(x, 2, 32)
    x = _fwht_stage(x, 1, 64)

    x = x * 0.08838834764831845  # 1 / sqrt(128)
    tl.store(out_ptr + offs, x.to(tl.bfloat16))


@triton.jit
def rvq_u64_soa_sk_g4_kernel(
    Idx1_ptr, T1_u64_ptr,
    Idx2_ptr, T2_u64_ptr,
    Idx3_ptr, T3_u64_ptr,
    x_rot_u64_ptr, sk_u64_ptr, y_ptr,
    rows, cols,
    STAGES: tl.constexpr,
    BLOCK_V: tl.constexpr,  # 64 vectors of G=4 = 256 weights
):
    """Loads x_rot and s_k in uint64, multiplies in registers, decodes RVQ u64 tables."""
    row = tl.program_id(0)
    if row >= rows:
        return

    acc = 0.0
    n_vecs_per_row = cols // 4
    row_vec_base = row * n_vecs_per_row
    v_offs = tl.arange(0, BLOCK_V)

    for v in range(0, n_vecs_per_row, BLOCK_V):
        gv = row_vec_base + v + v_offs
        px = tl.load(x_rot_u64_ptr + v + v_offs).to(tl.uint64)
        ps = tl.load(sk_u64_ptr + v + v_offs).to(tl.uint64)

        x0 = (px & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (ps & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((px >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((px >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((px >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((ps >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        i1 = tl.load(Idx1_ptr + gv).to(tl.int32)
        p1 = tl.load(T1_u64_ptr + i1).to(tl.uint64)
        w0 = (p1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 = ((p1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 = ((p1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 = ((p1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 2:
            i2 = tl.load(Idx2_ptr + gv).to(tl.int32)
            p2 = tl.load(T2_u64_ptr + i2).to(tl.uint64)
            w0 += (p2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((p2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((p2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((p2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 3:
            i3 = tl.load(Idx3_ptr + gv).to(tl.int32)
            p3 = tl.load(T3_u64_ptr + i3).to(tl.uint64)
            w0 += (p3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((p3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((p3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((p3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        acc += tl.sum(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3)

    tl.store(y_ptr + row, acc)


def bench_with_cudagraph(fn, iters: int = 100):
    # Warmup before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            fn()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()

    # Warmup graph replay
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev_s.record()
    for _ in range(iters):
        g.replay()
    ev_e.record()
    torch.cuda.synchronize()
    return ev_s.elapsed_time(ev_e) / iters


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {triton.__version__}")
    raw_tensors = read_gguf_q4k_tensors(MODEL_PATH, max_tensors=24)
    bf16_layers = [(n, r, c, dequant_q4k_to_bf16_torch(raw, r, c)) for n, r, c, raw in raw_tensors]

    h128 = make_hadamard_matrix(128, device="cuda")
    layers = prepare_layer_data(bf16_layers, h128)
    for l in layers:
        l["sk_u64"] = l["s_k_bf16"].view(torch.int64)

    max_cols = max(l["cols"] for l in layers)
    max_rows = max(l["rows"] for l in layers)
    x_bf16 = (((torch.arange(max_cols, device="cuda") % 17) - 8).float() * 0.05).to(torch.bfloat16)
    x_rot_buf = torch.empty(max_cols, device="cuda", dtype=torch.bfloat16)
    x_rot_u64 = x_rot_buf.view(torch.int64)
    y_out = torch.empty(max_rows, device="cuda", dtype=torch.float32)
    y_cublas = torch.empty(max_rows, device="cuda", dtype=torch.bfloat16)

    # 1. Verify fused FWHT128 Triton kernel accuracy vs matrix multiply H128
    fwht128_bf16_kernel[(max_cols // 128,)](x_bf16, x_rot_buf)
    x_rot_ref = (x_bf16.float().view(-1, 128) @ h128).view(-1).to(torch.bfloat16)
    fwht_err = (x_rot_buf.float() - x_rot_ref.float()).abs().max().item()
    print(f"Verificacao FWHT128 Triton vs H128 ref (max_abs_diff): {fwht_err:.6f}")

    # Verify Cosine Similarity of full forward pass
    y_refs = [torch.mv(l["w_bf16"], x_bf16[:l["cols"]]).float() for l in layers]

    def run_pass(stages: int, use_hybrid: bool):
        last_rot_cols = -1
        for l in layers:
            r, c = l["rows"], l["cols"]
            if use_hybrid and l["is_attn"]:
                ts = l["tiny_soa"]
                matvec_tiny_soa_fused_kernel[(r,)](
                    ts["nibbles"], ts["escapes"], ts["lows"], ts["esc_offsets"], ts["lut"],
                    x_bf16[:c], y_out[:r], r, c, BLOCK_K=256
                )
            else:
                # Reuse x_rot across Q/K/V and across Gate/Up!
                if ("attn_q" in l["name"] or "attn_k" in l["name"] or "attn_v" in l["name"]) and last_rot_cols == c:
                    pass
                elif ("ffn_gate" in l["name"] or "ffn_up" in l["name"]) and last_rot_cols == c:
                    pass
                else:
                    fwht128_bf16_kernel[(c // 128,)](x_bf16[:c], x_rot_buf[:c])
                    last_rot_cols = c

                rvq_u64_soa_sk_g4_kernel[(r,)](
                    l["idxs"][0], l["t_u64s"][0],
                    l["idxs"][1], l["t_u64s"][1],
                    l["idxs"][2], l["t_u64s"][2],
                    x_rot_u64[:c // 4], l["sk_u64"][:c // 4], y_out[:r],
                    r, c, STAGES=stages, BLOCK_V=64
                )

    # Check CosSim on Hybrid 2a and 2b
    for label, st, hyb in [("RVQ [L1+L2+L3]", 3, False), ("Hibrido [L1+L2]", 2, True), ("Hibrido [L1+L2+L3]", 3, True)]:
        cos_l = []
        last_rot_cols = -1
        for idx_l, l in enumerate(layers):
            r, c = l["rows"], l["cols"]
            if hyb and l["is_attn"]:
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
                rvq_u64_soa_sk_g4_kernel[(r,)](
                    l["idxs"][0], l["t_u64s"][0],
                    l["idxs"][1], l["t_u64s"][1],
                    l["idxs"][2], l["t_u64s"][2],
                    x_rot_u64[:c // 4], l["sk_u64"][:c // 4], y_out[:r],
                    r, c, STAGES=st, BLOCK_V=64
                )
            cos_l.append(torch.nn.functional.cosine_similarity(y_out[:r], y_refs[idx_l], dim=0).item())
        print(f"CosSim {label:20s}: {sum(cos_l)/len(cos_l):.6f}")

    # Benchmark with and without CUDAGraph
    def cublas_pass():
        for l in layers:
            torch.mv(l["w_bf16"], x_bf16[:l["cols"]], out=y_cublas[:l["rows"]])

    ms_cublas_eager = 0.0
    for _ in range(5):
        cublas_pass()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(100):
        cublas_pass()
    e.record()
    torch.cuda.synchronize()
    ms_cublas_eager = s.elapsed_time(e) / 100
    ms_cublas_graph = bench_with_cudagraph(cublas_pass, iters=100)

    print(f"\n=== Benchmark CUDAGraph na RTX 5060 (100 iteracoes, FWHT128 fundida + x_rot reaproveitado) ===")
    print(f"{'Motor':38s} | {'Eager (ms)':10s} | {'CUDAGraph (ms)':14s} | {'vs cuBLAS Graph':15s}")
    print("-" * 86)
    print(f"{'0. cuBLAS BF16 Nativo':38s} | {ms_cublas_eager:10.3f} | {ms_cublas_graph:14.3f} | {'1.00x':15s}")

    for label, st, hyb in [
        ("1a. RVQ u64 [L1+L2] (FWHT fundida)",    2, False),
        ("1b. RVQ u64 [L1+L2+L3] (FWHT fundida)", 3, False),
        ("2a. Hibrido (Attn + MLP L1+L2)",        2, True),
        ("2b. Hibrido (Attn + MLP L1+L2+L3)",     3, True),
    ]:
        # Eager
        for _ in range(5):
            run_pass(st, hyb)
        torch.cuda.synchronize()
        s.record()
        for _ in range(100):
            run_pass(st, hyb)
        e.record()
        torch.cuda.synchronize()
        ms_eager = s.elapsed_time(e) / 100

        # CUDAGraph
        ms_graph = bench_with_cudagraph(lambda: run_pass(st, hyb), iters=100)
        print(f"{label:38s} | {ms_eager:10.3f} | {ms_graph:14.3f} | {ms_cublas_graph/ms_graph:14.2f}x")


if __name__ == "__main__":
    main()
