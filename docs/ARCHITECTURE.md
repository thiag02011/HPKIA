# HPKIA Architecture (`v2.0` → `v3.2.2`)

Technical specification of the **`.hpkia`** binary format, the **asymmetric post-Hadamard compression math (`FWHT128` + `RVQ` + `V11 GPTQ-RVQ` + `V12 Codebook KD`)**, and the two inference runtimes (**Native Go/CUDA `v3.0–v3.2.2`** and **Python/Triton Reference `v2_triton`**).

---

## 1. Binary Container Spec (`.hpkia`)

The `.hpkia` format is **100% pure binary** (`mmap`-friendly, zero `pickle`, zero arbitrary code execution on load):

1. **Magic Bytes:** `HPKIA` header prefix identifying the format.
2. **Header Length (`uint64`):** exact byte length of the JSON metadata and tensor index block.
3. **JSON Metadata & Tensor Index:** model architecture (`general.architecture`, `dim`, `ffn_dim`, `block_count`, `n_heads`, `n_kv`, `head_dim`, `eps`, `rope_base`, `QK-Norm`, optional biases), BPE vocabulary/merges, compression profile metadata (`kd_steps`, quantization layout per tensor), and byte offsets/shapes for every tensor.
4. **Contiguous `mmap` Payload:** aligned raw weight buffers (`uint8` packed indices, `BF16` `rblk` block scales, `BF16` `s_k` channel scales, `256 × G` codebooks, and `FP8 E4M3` matrices).

---

## 2. Asymmetric Compression Math (`FWHT128` + `RVQ` + `GPTQ` + `KD`)

### 2.1. Why Asymmetric Bit Allocation?

On `8 GB` consumer GPUs under Windows WDDM (`~7,031 MB` usable VRAM after system/compositor overhead), uniform 4-bit formats (`GGUF Q4_K_M`, `~9.0 GB` on `14B`) spill over PCIe (`~9.07 tok/s`), while uniform `2.125 bpw` (`G=8 L2`) degrades code generation and multi-step reasoning.

HPKIA resolves this by applying an **orthogonal `FWHT128` rotation** (Fast Walsh-Hadamard Transform in `128`-channel blocks, plus per-channel `s_k` and per-block `r_blk` normalization) and allocating bits asymmetrically where numerical error has the largest spectral or cross-layer impact:

| Component | Dense (`14B p3c` / `p3d`) | Sparse MoE (`Qwen1.5-MoE-A2.7B`) | Mathematical Rationale |
| :--- | :--- | :--- | :--- |
| **KV-Cache** | `FP8` (`e4m3fn`, `8 bpw`) or `BF16` (`16 bpw`) | `FP8` (`e4m3fn`, `8 bpw`) | `FP8` halves context memory (`8K` on `14B` in `~655–805 MB`) while preserving `100%` `RULER 8K`. |
| **Attention (`Q, K, V, O`)** | `RVQ G=4 L3` (`6.125 bpw`) / `GPTQ G=8 L3` (`p3d`) / `FP8` (`p2`) | `FP8` (`e4m3fn`, `8 bpw`) | Preserves query/key geometry for long-range attention retrieval. |
| **`Shared Expert` & `Router`** | *(N/A)* | Shared: `FP8` (`8 bpw`) / Router: `BF16/FP32` | The shared expert anchors the residual stream on 100% of tokens; quantizing the small router corrupts `Top-K` routing. |
| **`blk.0` & `lm_head`** | `G=8 L4` (`4.125 bpw`, `p3c`) or `L3` (`p3d`) | `lm_head` in `FP8` (`8 bpw`) | Errors in `blk.0` amplify across all subsequent layers; errors in `lm_head` (`152k` rows) directly distort `softmax` logits. |
| **`ffn_down` (`blk.1..N-1`) / Hot Experts** | `G=8 L3` (`3.125 bpw`, `p3c`/`p3d_plus`) or `L2` (`p3d`) | `G=8 L3` on Top-20 Hot Experts | Post-SwiGLU ($\text{SiLU}(W_{\text{gate}}x) \odot W_{\text{up}}x$) produces high-variance asymmetric outliers; `L3` on `ffn_down` recovers `+40.0 p.p.` on `HumanEval`. |
| **`ffn_gate` / `ffn_up` / Cold Experts** | `G=8 L2` (`2.125 bpw`) | `G=8 L2` on 40 Cold Experts | Post-`FWHT128`, 8D weight vectors follow an isotropic Gaussian distribution; weighted K-Means compresses them to `~0.27 B/weight`. |

### 2.2. Calibration & Distillation (`V11 GPTQ-RVQ` + `V12 Codebook KD`)

- **`V11 GPTQ-RVQ` (Cholesky `128`):** Compensates intra-block quantization error across `G=8` groups using Hessian-weighted Cholesky updates, rescuing `G=8` on narrow models (`<= 3B`, `dim <= 2048`) and enabling `Qwen3-14B p3d` (`4.40 GB`, `8K KV BF16`, `~32 tok/s`).
- **`V12 Codebook KD` (`engine/v2_triton/distiller.py`):** Keeps the multi-gigabyte `uint8`/`uint16`/`uint32` index buffers frozen in VRAM and trains only the compact `256 × G` `FP32` centroids (`AdamW` + `CosineAnnealingLR`) against streaming `FP16` teacher logits from CPU RAM, using Triton prefix caching (`--train-from`) so `14B` models distill locally within `8 GB` VRAM.

---

## 3. Inference Runtimes

### 3.1. Native Runtime (`v3.0` → `v3.2.2`: Go + Native CUDA)

The production dense inference stack consists of **`hpkia.exe`** (Go Control Plane + SQLite + OpenAI `/v1/*` and Ollama `/api/*` HTTP gateway) and **`hpkia-worker-v3.exe`** (Go + CUDA Driver API via `nvcuda.dll` / `nvrtc64_120_0.dll` / `cublas64_12.dll` on Windows with zero CGO, and `libcuda.so.1` / `libnvrtc.so.12` / `libcublas.so.12` via `dlopen` on Linux):

- **Zero Python, Zero Triton, Zero MSVC/CMake at runtime:** single `~5 MB` worker binary with embedded CUDA kernels (`//go:embed`).
- **Native `24-bit` (`rvq_g8_l3`) & `16-bit` (`rvq_g8_l2`) packing:** eliminates `int32` padding from `v2.0`, saving `414–839 MB` of VRAM on `14B` models.
- **PTX FP8 (`SM >= 8.9`):** `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16` hardware conversion on Ada/Hopper/Blackwell GPUs with automatic software fallback on older architectures (`compute_70`–`compute_120`).
- **Kernel Fusions & `CUDAGraph` (`M=1`):** fused `AddResidual + RMSNorm + FWHT128` and `SiLU*Mul + FWHT128`, precomputed RoPE `cos`/`sin` LUT, vectorized `KV-Cache` (`uint2` BF16 / `uint32` FP8), and single-launch `cuGraphLaunch` per token (`129.97 tok/s` on `Qwen2.5-3B p2`, `65.83 tok/s` on `Qwen2.5-7B p2` on RTX 5060).
- **Adaptive `cuBLAS` `BF16` Prefill:** lazy `cublas64_12.dll` initialization with automatic slicing (`full` → `chunk2048` → `chunk1024` → `chunk512` → `token`) based on free VRAM.
- **Speculative Decoding (`v3.2.2` `smallGraphExec`):** fused small-batch kernels (`S = 2..8`) and batched `lm_head` + `argmax` inside a single CUDA Graph (`74.3–75.6 tok/s` on `Qwen2.5-7B p2` + `0.5B p2`; `44.1 tok/s` on `Qwen3-14B p3d` + `0.5B p2` on RTX 5060).

### 3.2. Reference & Toolchain Runtime (`v2_triton`: Python + PyTorch + Triton)

Maintained in [`engine/v2_triton/`](../engine/v2_triton/) for cartridge creation (`pack`), distillation (`distill`), JSON benchmarking (`bench`), and sparse MoE inference (`qwen2moe`):

- **Multi-Row Triton Kernels (`kernels.py`):** `BLOCK_N = 16` (`L2`) / `BLOCK_N = 8` (`L3/L4`) with `BLOCK_V8 = 64`, `uint64` line-sharing for `x_rot` and `s_k`, register `uint16 -> bfloat16` bitcast decoding, and explicit `evict_first` (indices) / `evict_last` (4 KB codebooks) cache policies — reaching `146.8–190.6 GB/s` (`54%–70%` of RTX 5060 GDDR7 peak).
- **Auto `Full` vs. `Chunk512` Prefill (`dense_runtime.py`):** runs `Full` dequant + `cuBLAS` when `CUDA free >= 400 MB` and switches to `Chunk512` (`13.5–17 MB` scratchpad, `CosSim = 0.99987–0.99990`) under tighter VRAM budgets.
- **MoE Runtime (`moe_runtime.py`):** pure-binary MoE execution with automatic `dyn0` enforcement whenever `kd_steps > 0` is present in the cartridge header.
