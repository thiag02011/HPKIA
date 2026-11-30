import os
import struct
import time

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".triton_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("TRITON_CACHE_DIR", _CACHE_DIR)
os.environ.setdefault("TRITON_HOME", _CACHE_DIR)

import numpy as np
import torch
import triton
import triton.language as tl

MODEL_PATH = r"K:\Programas\Modelos\blobs\sha256-183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4"


def read_gguf_q4k_tensors(path: str, max_tensors: int = 24):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Invalid magic: {magic}"
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))

        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def skip_val(vtype):
            if vtype in (0, 1, 7):
                val = struct.unpack("<B", f.read(1))[0]
                return val, vtype == 0
            if vtype in (2, 3):
                val = struct.unpack("<H", f.read(2))[0]
                return val, vtype == 2
            if vtype in (4, 5, 6):
                val = struct.unpack("<I", f.read(4))[0]
                return val, vtype == 4
            if vtype in (10, 11, 12):
                val = struct.unpack("<Q", f.read(8))[0]
                return val, vtype == 10
            if vtype == 8:
                read_str()
                return 0, False
            if vtype == 9:
                etype, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    skip_val(etype)
                return 0, False
            raise ValueError(f"Unknown GGUF vtype {vtype}")

        alignment = 32
        for _ in range(kv_count):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            val, is_u = skip_val(vt)
            if k == "general.alignment" and is_u and val > 0:
                alignment = val

        tensors = []
        for _ in range(tensor_count):
            name = read_str()
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ttype, offset))

        pos = f.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment

        selected = []
        for name, dims, ttype, offset in tensors:
            if ttype != 12 or len(dims) != 2:  # 12 == Q4_K
                continue
            cols, rows = int(dims[0]), int(dims[1])
            if cols % 256 != 0:
                continue
            n_blk = (rows * cols) // 256
            f.seek(data_offset + offset)
            raw = np.frombuffer(f.read(n_blk * 144), dtype=np.uint8)
            selected.append((name, rows, cols, raw))
            if len(selected) >= max_tensors:
                break
        return selected


def dequant_q4k_to_bf16_torch(raw_u8: np.ndarray, rows: int, cols: int) -> torch.Tensor:
    # Vectorized Q4_K -> BF16 on GPU for fast setup
    n_blk = (rows * cols) // 256
    blk = torch.from_numpy(raw_u8.copy()).cuda().view(n_blk, 144)
    d = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)       # (n_blk, 1)
    dmin = blk[:, 2:4].contiguous().view(torch.float16).to(torch.float32)    # (n_blk, 1)
    sc = blk[:, 4:16].to(torch.int32)                                        # (n_blk, 12)
    qs = blk[:, 16:144]                                                      # (n_blk, 128)

    # Extract 8 scales and 8 mins per super-block
    scales = torch.empty((n_blk, 8), device="cuda", dtype=torch.float32)
    mins = torch.empty((n_blk, 8), device="cuda", dtype=torch.float32)
    for j in range(4):
        scales[:, j] = (sc[:, j] & 63).to(torch.float32)
        mins[:, j] = (sc[:, j + 4] & 63).to(torch.float32)
    for j in range(4, 8):
        scales[:, j] = ((sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4)).to(torch.float32)
        mins[:, j] = ((sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)).to(torch.float32)

    d_all = d * scales      # (n_blk, 8)
    m_all = dmin * mins     # (n_blk, 8)

    out = torch.empty((n_blk, 256), device="cuda", dtype=torch.bfloat16)
    for g in range(4):
        q_chunk = qs[:, g * 32:(g + 1) * 32]
        lo = (q_chunk & 0x0F).to(torch.float32)
        hi = (q_chunk >> 4).to(torch.float32)
        v0 = d_all[:, 2 * g:2 * g + 1] * lo - m_all[:, 2 * g:2 * g + 1]
        v1 = d_all[:, 2 * g + 1:2 * g + 2] * hi - m_all[:, 2 * g + 1:2 * g + 2]
        out[:, g * 64:g * 64 + 32] = v0.to(torch.bfloat16)
        out[:, g * 64 + 32:g * 64 + 64] = v1.to(torch.bfloat16)
    return out.view(rows, cols)


def compress_tiny_soa_bf16_gpu(w_bf16: torch.Tensor):
    """Packs BF16 weights into 256-weight micro-blocks for warp-parallel Triton fused MatVec."""
    rows, cols = w_bf16.shape
    u16 = w_bf16.view(torch.uint16).cpu().numpy()
    lo = (u16 & 0xFF).astype(np.uint8).reshape(-1)
    hi = (u16 >> 8).astype(np.uint8).reshape(-1)

    counts = np.bincount(hi, minlength=256)
    top15 = np.argsort(-counts)[:15].astype(np.uint8)
    rev = np.full(256, 15, dtype=np.uint8)
    for idx, val in enumerate(top15):
        rev[val] = idx

    codes = rev[hi]  # (N,) in 0..15
    is_esc = (codes == 15)
    escapes = hi[is_esc]

    # Pack 2 nibbles per byte (even/odd)
    c_even = codes[0::2]
    c_odd = codes[1::2]
    nibbles = (c_even | (c_odd << 4)).astype(np.uint8)

    # Per 256-weight block escape offset
    blk_esc_counts = is_esc.reshape(-1, 256).sum(axis=1, dtype=np.int32)
    blk_esc_offsets = np.zeros(len(blk_esc_counts), dtype=np.int32)
    if len(blk_esc_counts) > 1:
        blk_esc_offsets[1:] = np.cumsum(blk_esc_counts[:-1], dtype=np.int32)

    lut16 = np.zeros(16, dtype=np.uint8)
    lut16[:15] = top16 = top15

    return {
        "rows": rows,
        "cols": cols,
        "lut": torch.from_numpy(lut16).cuda(),
        "nibbles": torch.from_numpy(nibbles).cuda(),
        "escapes": torch.from_numpy(escapes).cuda(),
        "lows": torch.from_numpy(lo).cuda(),
        "esc_offsets": torch.from_numpy(blk_esc_offsets).cuda(),
    }


@triton.jit
def matvec_bf16_baseline_kernel(
    W_ptr, x_ptr, y_ptr,
    rows, cols,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        return
    acc = 0.0
    row_off = row * cols
    offs = tl.arange(0, BLOCK_K)
    for k in range(0, cols, BLOCK_K):
        w = tl.load(W_ptr + row_off + k + offs).to(tl.float32)
        x = tl.load(x_ptr + k + offs).to(tl.float32)
        acc += tl.sum(w * x, axis=0)
    tl.store(y_ptr + row, acc)


@triton.jit
def matvec_tiny_soa_fused_kernel(
    Nib_ptr, Esc_ptr, Low_ptr, Off_ptr, Lut_ptr,
    x_ptr, y_ptr,
    rows, cols,
    BLOCK_K: tl.constexpr,  # 256
):
    row = tl.program_id(0)
    if row >= rows:
        return

    acc = 0.0
    blks_per_row = cols // BLOCK_K
    row_blk_base = row * blks_per_row
    offs = tl.arange(0, BLOCK_K)
    pair_offs = offs // 2
    is_odd = (offs & 1) == 1

    for b in range(0, blks_per_row):
        gblk = row_blk_base + b
        elem_base = gblk * BLOCK_K
        esc_base = tl.load(Off_ptr + gblk)

        nib = tl.load(Nib_ptr + (elem_base // 2) + pair_offs).to(tl.int32)
        code = tl.where(is_odd, (nib >> 4) & 0xF, nib & 0xF)

        is_esc = (code == 15)
        esc_local = tl.cumsum(is_esc.to(tl.int32), axis=0) - 1
        esc_idx = tl.where(is_esc, esc_base + esc_local, 0)

        hi_lut = tl.load(Lut_ptr + tl.minimum(code, 14)).to(tl.uint16)
        hi_esc = tl.load(Esc_ptr + esc_idx, mask=is_esc, other=0).to(tl.uint16)
        hi = tl.where(is_esc, hi_esc, hi_lut)

        lo = tl.load(Low_ptr + elem_base + offs).to(tl.uint16)
        w_u16 = (hi << 8) | lo
        w_f32 = w_u16.to(tl.bfloat16, bitcast=True).to(tl.float32)

        x = tl.load(x_ptr + b * BLOCK_K + offs).to(tl.float32)
        acc += tl.sum(w_f32 * x, axis=0)

    tl.store(y_ptr + row, acc)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {triton.__version__}")
    raw_tensors = read_gguf_q4k_tensors(MODEL_PATH, max_tensors=24)

    layers = []
    total_bf16 = 0
    total_soa = 0
    for name, rows, cols, raw in raw_tensors:
        w_bf16 = dequant_q4k_to_bf16_torch(raw, rows, cols)
        soa = compress_tiny_soa_bf16_gpu(w_bf16)
        sz_bf16 = rows * cols * 2
        sz_soa = (
            soa["lut"].numel()
            + soa["nibbles"].numel()
            + soa["escapes"].numel()
            + soa["lows"].numel()
            + soa["esc_offsets"].numel() * 4
        )
        total_bf16 += sz_bf16
        total_soa += sz_soa
        layers.append((name, rows, cols, w_bf16, soa))

    print(f"Camadas reais (qwen2.5:1.5b): {len(layers)}")
    print(f"BF16 Original VRAM: {total_bf16 / (1024**2):.2f} MB")
    print(f"TinySoA-BF16 VRAM:  {total_soa / (1024**2):.2f} MB ({100*total_soa/total_bf16:.2f}% | -{100*(1-total_soa/total_bf16):.2f}% VRAM)")

    max_cols = max(l[2] for l in layers)
    max_rows = max(l[1] for l in layers)
    x_f32 = ((torch.arange(max_cols, device="cuda") % 17) - 8).float() * 0.05
    x_bf16 = x_f32.to(torch.bfloat16)
    y_cublas = torch.empty(max_rows, device="cuda", dtype=torch.bfloat16)
    y_triton = torch.empty(max_rows, device="cuda", dtype=torch.float32)
    y_fused = torch.empty(max_rows, device="cuda", dtype=torch.float32)

    # Verify lossless accuracy
    max_diff = 0.0
    for name, rows, cols, w_bf16, soa in layers:
        matvec_bf16_baseline_kernel[(rows,)](w_bf16, x_bf16[:cols], y_triton[:rows], rows, cols, BLOCK_K=256)
        matvec_tiny_soa_fused_kernel[(rows,)](
            soa["nibbles"], soa["escapes"], soa["lows"], soa["esc_offsets"], soa["lut"],
            x_bf16[:cols], y_fused[:rows], rows, cols, BLOCK_K=256
        )
        diff = (y_triton[:rows] - y_fused[:rows]).abs().max().item()
        if diff > max_diff:
            max_diff = diff
    torch.cuda.synchronize()
    print(f"Verificacao Lossless (max_abs_diff Triton Fused vs Triton BF16): {max_diff:.9f}\n")

    # Warmup
    for _ in range(5):
        for name, rows, cols, w_bf16, soa in layers:
            torch.mv(w_bf16, x_bf16[:cols], out=y_cublas[:rows])
            matvec_bf16_baseline_kernel[(rows,)](w_bf16, x_bf16[:cols], y_triton[:rows], rows, cols, BLOCK_K=256)
            matvec_tiny_soa_fused_kernel[(rows,)](
                soa["nibbles"], soa["escapes"], soa["lows"], soa["esc_offsets"], soa["lut"],
                x_bf16[:cols], y_fused[:rows], rows, cols, BLOCK_K=256
            )
    torch.cuda.synchronize()

    ITERS = 50

    def bench(fn):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(ITERS):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / ITERS

    ms_cublas = bench(lambda: [torch.mv(w, x_bf16[:c], out=y_cublas[:r]) for _, r, c, w, _ in layers])
    ms_triton = bench(lambda: [
        matvec_bf16_baseline_kernel[(r,)](w, x_bf16[:c], y_triton[:r], r, c, BLOCK_K=256)
        for _, r, c, w, _ in layers
    ])
    ms_fused = bench(lambda: [
        matvec_tiny_soa_fused_kernel[(r,)](
            s["nibbles"], s["escapes"], s["lows"], s["esc_offsets"], s["lut"],
            x_bf16[:c], y_fused[:r], r, c, BLOCK_K=256
        )
        for _, r, c, _, s in layers
    ])

    gb = total_bf16 / (1024**3)
    print(f"1. PyTorch cuBLAS BF16 Nativo:    {ms_cublas:6.3f} ms/pass | {gb / (ms_cublas/1000):6.2f} GB/s")
    print(f"2. Triton BF16 Baseline (puro):   {ms_triton:6.3f} ms/pass | {gb / (ms_triton/1000):6.2f} GB/s (1.00x)")
    print(f"3. Triton Fused TinySoA-BF16:     {ms_fused:6.3f} ms/pass | {gb / (ms_fused/1000):6.2f} GB/s ({ms_triton/ms_fused:.2f}x vs Triton BF16 | {ms_cublas/ms_fused:.2f}x vs cuBLAS)")


if __name__ == "__main__":
    main()
