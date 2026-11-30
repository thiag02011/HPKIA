import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".triton_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", _CACHE_DIR)
os.environ.setdefault("TRITON_HOME", _CACHE_DIR)

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from bench_5_opts import rvq_g8_packed_v2_kernel

PEAK_GBS = 272.0


def bench_cuda(fn, warmup=15, iters=60):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    en = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters


@triton.jit
def rvq_g8_multirow_kernel(
    pk_ptr,
    tl0_ptr, th0_ptr, tl1_ptr, th1_ptr, tl2_ptr, th2_ptr, tl3_ptr, th3_ptr,
    rblk_ptr, xr_ptr, sk_ptr, out_ptr,
    N, K, STAGES: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_V8: tl.constexpr,
):
    pid_n = tl.program_id(0)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = rows < N
    num_v8 = K // 8
    v8_offs = tl.arange(0, BLOCK_V8)
    acc = tl.zeros((BLOCK_N, BLOCK_V8), dtype=tl.float32)

    for start in range(0, num_v8, BLOCK_V8):
        vo = start + v8_offs
        mask_k = vo < num_v8
        mask_2d = mask_n[:, None] & mask_k[None, :]
        pk = tl.load(pk_ptr + rows[:, None] * num_v8 + vo[None, :], mask=mask_2d, other=0, eviction_policy="evict_first").to(tl.uint32)
        i0 = pk & 0xFF
        wl0 = tl.load(tl0_ptr + i0, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
        wh0 = tl.load(th0_ptr + i0, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
        w0 = (wl0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w1 = ((wl0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w2 = ((wl0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w3 = ((wl0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w4 = (wh0 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w5 = ((wh0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w6 = ((wh0 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        w7 = ((wh0 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 2:
            i1 = (pk >> 8) & 0xFF
            wl1 = tl.load(tl1_ptr + i1, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            wh1 = tl.load(th1_ptr + i1, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (wl1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((wl1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((wl1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((wl1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (wh1 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((wh1 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((wh1 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((wh1 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 3:
            i2 = (pk >> 16) & 0xFF
            wl2 = tl.load(tl2_ptr + i2, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            wh2 = tl.load(th2_ptr + i2, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (wl2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((wl2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((wl2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((wl2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (wh2 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((wh2 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((wh2 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((wh2 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        if STAGES >= 4:
            i3 = (pk >> 24) & 0xFF
            wl3 = tl.load(tl3_ptr + i3, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            wh3 = tl.load(th3_ptr + i3, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)
            w0 += (wl3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w1 += ((wl3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w2 += ((wl3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w3 += ((wl3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w4 += (wh3 & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w5 += ((wh3 >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w6 += ((wh3 >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            w7 += ((wh3 >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        rb = tl.load(rblk_ptr + rows[:, None] * (K // 128) + (vo[None, :] // 16), mask=mask_2d, other=0.0).to(tl.float32)

        vo_lo = vo * 2
        vo_hi = vo * 2 + 1
        x_lo = tl.load(xr_ptr + vo_lo, mask=mask_k, other=0).to(tl.uint64)[None, :]
        x_hi = tl.load(xr_ptr + vo_hi, mask=mask_k, other=0).to(tl.uint64)[None, :]
        s_lo = tl.load(sk_ptr + vo_lo, mask=mask_k, other=0).to(tl.uint64)[None, :]
        s_hi = tl.load(sk_ptr + vo_hi, mask=mask_k, other=0).to(tl.uint64)[None, :]

        x0 = (x_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (s_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((x_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((x_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((x_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x4 = (x_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (s_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x5 = ((x_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x6 = ((x_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x7 = ((x_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        acc += (w0*x0 + w1*x1 + w2*x2 + w3*x3 + w4*x4 + w5*x5 + w6*x6 + w7*x7) * rb

    tl.store(out_ptr + rows, tl.sum(acc, axis=1), mask=mask_n)


@triton.jit
def rvq_g8_nested66_kernel(
    pk_u16_ptr, t66_u64_ptr, sc_t66,
    rblk_ptr, xr_ptr, sk_ptr, out_ptr,
    N, K, BLOCK_N: tl.constexpr, BLOCK_V8: tl.constexpr,
):
    """6+6 bit (4096 entries x 8 bytes = 32 KB in L1/SMEM): 1 single lookup for L1+L2!"""
    pid_n = tl.program_id(0)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = rows < N
    num_v8 = K // 8
    v8_offs = tl.arange(0, BLOCK_V8)
    acc = tl.zeros((BLOCK_N, BLOCK_V8), dtype=tl.float32)

    for start in range(0, num_v8, BLOCK_V8):
        vo = start + v8_offs
        mask_k = vo < num_v8
        mask_2d = mask_n[:, None] & mask_k[None, :]
        idx12 = (tl.load(pk_u16_ptr + rows[:, None] * num_v8 + vo[None, :], mask=mask_2d, other=0).to(tl.int32) & 0xFFF)
        p = tl.load(t66_u64_ptr + idx12, mask=mask_2d, other=0, eviction_policy="evict_last").to(tl.uint64)

        w0 = (p & 0xFF).to(tl.uint8).to(tl.int8).to(tl.float32) * sc_t66
        w1 = ((p >> 8) & 0xFF).to(tl.uint8).to(tl.int8).to(tl.float32) * sc_t66
        w2 = ((p >> 16) & 0xFF).to(tl.uint8).to(tl.int8).to(tl.float32) * sc_t66
        w3 = ((p >> 24) & 0xFF).to(tl.uint8).to(tl.int8).to(tl.float32) * sc_t66
        w4 = ((p >> 32) & 0xFF).to(tl.uint8).to(tl.int8).to(tl.float32) * sc_t66
        w5 = ((p >> 40) & 0xFF).to(tl.uint8).to(tl.int8).to(tl.float32) * sc_t66
        w6 = ((p >> 48) & 0xFF).to(tl.uint8).to(tl.int8).to(tl.float32) * sc_t66
        w7 = ((p >> 56) & 0xFF).to(tl.uint8).to(tl.int8).to(tl.float32) * sc_t66

        rb = tl.load(rblk_ptr + rows[:, None] * (K // 128) + (vo[None, :] // 16), mask=mask_2d, other=0.0).to(tl.float32)
        vo_lo = vo * 2
        vo_hi = vo * 2 + 1
        x_lo = tl.load(xr_ptr + vo_lo, mask=mask_k, other=0).to(tl.uint64)[None, :]
        x_hi = tl.load(xr_ptr + vo_hi, mask=mask_k, other=0).to(tl.uint64)[None, :]
        s_lo = tl.load(sk_ptr + vo_lo, mask=mask_k, other=0).to(tl.uint64)[None, :]
        s_hi = tl.load(sk_ptr + vo_hi, mask=mask_k, other=0).to(tl.uint64)[None, :]

        x0 = (x_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (s_lo & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x1 = ((x_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x2 = ((x_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x3 = ((x_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_lo >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x4 = (x_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * (s_hi & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x5 = ((x_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x6 = ((x_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 32) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        x7 = ((x_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * ((s_hi >> 48) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)

        acc += (w0*x0 + w1*x1 + w2*x2 + w3*x3 + w4*x4 + w5*x5 + w6*x6 + w7*x7) * rb

    tl.store(out_ptr + rows, tl.sum(acc, axis=1), mask=mask_n)


def main():
    N, K = 13824, 5120
    pk_u16 = torch.randint(0, 65535, (N, K // 8), dtype=torch.int32, device="cuda").to(torch.uint16)
    pk_u32 = torch.randint(0, 2**24, (N, K // 8), dtype=torch.int32, device="cuda")
    rblk = torch.rand((N, K // 128), dtype=torch.bfloat16, device="cuda") + 0.1
    xr = torch.randn(K, dtype=torch.bfloat16, device="cuda")
    sk = torch.ones(K, dtype=torch.bfloat16, device="cuda")
    out_t = torch.empty(N, dtype=torch.float32, device="cuda")

    cb0 = (torch.randn((256, 8), device="cuda") * 0.5).to(torch.bfloat16)
    cb1 = (torch.randn((256, 8), device="cuda") * 0.25).to(torch.bfloat16)
    cb2 = (torch.randn((256, 8), device="cuda") * 0.1).to(torch.bfloat16)
    tl = [c[:, 0:4].contiguous().view(torch.int64).squeeze(-1) for c in (cb0, cb1, cb2)]
    th = [c[:, 4:8].contiguous().view(torch.int64).squeeze(-1) for c in (cb0, cb1, cb2)]

    b_l2 = N * (K // 8) * 2 + N * (K // 128) * 2
    b_l3 = N * (K // 8) * 4 + N * (K // 128) * 2

    print("=== MULTI-ROW BLOCK_N SWEEP (13824 x 5120) ===")
    for bn, bv8 in [(4, 64), (8, 64), (16, 32), (16, 64), (32, 16)]:
        ms = bench_cuda(lambda: rvq_g8_multirow_kernel[(triton.cdiv(N, bn),)](pk_u16, tl[0], th[0], tl[1], th[1], tl[2], th[2], rblk, xr.view(torch.int64), sk.view(torch.int64), out_t, N, K, STAGES=2, BLOCK_N=bn, BLOCK_V8=bv8))
        gbs = (b_l2 / 1e9) / (ms / 1000.0)
        print(f"  G=8 L2* BN={bn:2d} BV8={bv8:2d} | {ms:6.3f} ms | {gbs:6.1f} GB/s ({100*gbs/PEAK_GBS:4.1f}% peak)")

    for bn, bv8 in [(8, 64), (16, 32)]:
        ms = bench_cuda(lambda: rvq_g8_multirow_kernel[(triton.cdiv(N, bn),)](pk_u32, tl[0], th[0], tl[1], th[1], tl[2], th[2], rblk, xr.view(torch.int64), sk.view(torch.int64), out_t, N, K, STAGES=3, BLOCK_N=bn, BLOCK_V8=bv8))
        gbs = (b_l3 / 1e9) / (ms / 1000.0)
        print(f"  G=8 L3  BN={bn:2d} BV8={bv8:2d} | {ms:6.3f} ms | {gbs:6.1f} GB/s ({100*gbs/PEAK_GBS:4.1f}% peak)")

    # Test 5: 6+6 bit nested 32 KB table
    t66_i8 = torch.randint(-127, 127, (4096, 8), dtype=torch.int8, device="cuda").contiguous().view(torch.int64).squeeze(-1)
    for bn, bv8 in [(8, 64), (16, 32)]:
        ms = bench_cuda(lambda: rvq_g8_nested66_kernel[(triton.cdiv(N, bn),)](pk_u16, t66_i8, 0.02, rblk, xr.view(torch.int64), sk.view(torch.int64), out_t, N, K, BLOCK_N=bn, BLOCK_V8=bv8))
        gbs = (b_l2 / 1e9) / (ms / 1000.0)
        print(f"  6+6-bit (32KB) BN={bn:2d} BV8={bv8:2d} | {ms:6.3f} ms | {gbs:6.1f} GB/s ({100*gbs/PEAK_GBS:4.1f}% peak)")


if __name__ == "__main__":
    main()
