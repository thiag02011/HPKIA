[English](README.md) | [Português](README.pt-BR.md)

# HPKIA — Asymmetric LLM Compression & Inference (`.hpkia`, Apache 2.0)

**HPKIA** is an open, **100% pure binary** format (zero `pickle`, `mmap`-friendly) and asymmetric compression ecosystem (`FWHT128` + `RVQ` + `V11 GPTQ-RVQ` + `V12 Codebook KD`) built to run dense LLMs (`0.5B` to `32B+`) and MoE models with long context and high throughput on consumer GPUs — including running **`Qwen3-14B` (`4.40 GB`) at `~32 tok/s` (`44.1 tok/s` with `v3.2.2` speculative decoding) and `8K` context on an `8 GB` VRAM GPU**.

---

## Headline Benchmarks

Measured on consumer **RTX 5060 (8 GB VRAM, Windows 11 WDDM)** and **NVIDIA L4 (24 GB VRAM, Linux)** with raw JSON reports in [`benchmarks/`](benchmarks/):

| Model / Profile | GPU | Disk Size | GPU `bpw` | Decode Speed (`M=1`) | HumanEval-164 | GSM8K | RULER 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-14B p3d`** *(V11 GPTQ)* | RTX 5060 8GB | `4,401 MB` | `~2.38` | **`32.29 tok/s`** (`v2_triton`) / **`44.1 tok/s`** (`v3.2.2` spec) | `65.85%` | `71.00%` | **`100.0%`** |
| **`Qwen3-14B p3c`** *(zero-KD)* | RTX 5060 8GB | `5,839 MB` | `~3.30` | **`24.65 tok/s`** (`v2_triton`, `2K KV`) | **`78.05%`** | **`85.00%`** | — |
| **`Qwen2.5-7B p2`** | RTX 5060 8GB | `4,338 MB` | `~5.05` | **`65.83 tok/s`** (`v3.0`) / **`75.6 tok/s`** (`v3.2.2` spec) | `76.22%` | `87.00%` | **`100.0%`** |
| **`Qwen2.5-3B p2`** | RTX 5060 8GB | `1,863 MB` | `~5.05` | **`129.97 tok/s`** (`v3.0` CUDAGraph) | `59.76%` | `72.50%` | **`100.0%`** |
| **`Qwen3-32B p3d_plus`** *(V11 GPTQ)* | NVIDIA L4 24GB | `10,756 MB` | `~2.66` | **`9.91 tok/s`** (`8K KV BF16`) | **`75.61%`** | **`78.00%`** | **`100.0%`** |
| **`Mistral-Small-24B p3c`** *(zero-KD)* | NVIDIA L4 24GB | `8,559 MB` | `~3.30` | **`12.71 tok/s`** (`8K KV BF16`) | `64.63%` | `79.00%` | **`100.0%`** |

---

## Quickstart (Run in 2 Minutes)

### A) Native Go/CUDA Runtime (`v3.x` — Zero Python, Zero Triton)

Download `hpkia.exe` and `hpkia-worker-v3.exe` from the **Releases** tab (or build from `hpkia-v2.1-node/` and `hpkia-v3-native/native_driver/` with `go build`), pull a pre-compressed `.hpkia` cartridge, and launch the chat or OpenAI/Ollama-compatible server:

```powershell
# 1. Download a cartridge (e.g., Qwen3-14B p3d for 8 GB VRAM)
hf download Thi2011/HPKIA-Qwen3-14B-p3d qwen3_14b_p3d.hpkia --local-dir .\cartridges

# 2a. Interactive terminal chat directly (zero Python)
.\hpkia.exe run --model .\cartridges\qwen3_14b_p3d.hpkia --worker-bin ".\hpkia-worker-v3.exe"

# 2b. Or start the OpenAI (/v1/*) + Ollama (/api/*) server
.\hpkia.exe serve --addr 127.0.0.1:11435 --scan-dir ".\cartridges" --worker-bin ".\hpkia-worker-v3.exe"
```

### B) Python/Triton Toolchain (`v2_triton` — Pack, Distill, Bench & MoE)

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128 && pip install -U triton-windows && pip install -e ".[bench]" --no-deps
python -m engine.v2_triton pack model_q8_0.gguf --out qwen3_14b_p3c.hpkia --profile p3c
python -m engine.v2_triton chat qwen3_14b_p3c.hpkia --max-seq auto --temperature 0.0
```

---

## Pre-Compressed Models (Hugging Face Hub)

Ready-to-run **`.hpkia`** cartridges compatible with both the **`v3.x`** native engine and the **`v2_triton`** toolchain:

| Model / Profile | Size | Hugging Face Repository | Quick Download (`hf download`) |
| :--- | :---: | :--- | :--- |
| **`Qwen3-32B p3d_plus`** *(V11 GPTQ)* | `10,756 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen3-32B-p3d-plus | `hf download Thi2011/HPKIA-Qwen3-32B-p3d-plus qwen3_32b_p3d_plus.hpkia --local-dir .` |
| **`Mistral-Small-24B p3c`** | `8,559 MB` | https://huggingface.co/Thi2011/HPKIA-Mistral-Small-24B-p3c | `hf download Thi2011/HPKIA-Mistral-Small-24B-p3c mistral_small_24b_p3c.hpkia --local-dir .` |
| **`Qwen3-14B p3c`** | `5,839 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen3-14B-p3c | `hf download Thi2011/HPKIA-Qwen3-14B-p3c qwen3_14b_p3c.hpkia --local-dir .` |
| **`Qwen3-14B p3d`** *(V11 GPTQ)* | `4,401 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen3-14B-p3d | `hf download Thi2011/HPKIA-Qwen3-14B-p3d qwen3_14b_p3d.hpkia --local-dir .` |
| **`Qwen2.5-14B p3b`** | `5,419 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-14B-p3b | `hf download Thi2011/HPKIA-Qwen2.5-14B-p3b qwen25_14b_p3b.hpkia --local-dir .` |
| **`Qwen2.5-7B p2`** | `4,338 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-7B-p2 | `hf download Thi2011/HPKIA-Qwen2.5-7B-p2 qwen25_7b_p2.hpkia --local-dir .` |
| **`Qwen2.5-3B p2`** | `1,863 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-3B-p2 | `hf download Thi2011/HPKIA-Qwen2.5-3B-p2 qwen25_3b_p2.hpkia --local-dir .` |
| **`Hermes-3-Llama-3.2-3B p2`** | `2,140 MB` | https://huggingface.co/Thi2011/HPKIA-Hermes-3-Llama-3.2-3B-p2 | `hf download Thi2011/HPKIA-Hermes-3-Llama-3.2-3B-p2 hermes3_llama32_3b_p2.hpkia --local-dir .` |
| **`Qwen2.5-0.5B p2 + KD14B`** | `345 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-0.5B-p2-kd14b | `hf download Thi2011/HPKIA-Qwen2.5-0.5B-p2-kd14b qwen25_05b_p2_kd14b.hpkia --local-dir .` |

---

## Ecosystem Architecture (`v3.x` Native vs. `v2_triton`)

All modules share **the exact same `.hpkia` binary format**, split into two complementary layers:

| Layer | Binaries / Stack | Purpose |
| :--- | :--- | :--- |
| **Native Inference (`v3.0` → `v3.2.2`)** | **`hpkia.exe` + `hpkia-worker-v3.exe`** *(100% Go + native CUDA: `nvcuda.dll` + `nvrtc` + `cublas`)* | **End-user distribution & dense inference — zero Python, zero Triton.** Native `24-bit`, `CUDAGraph`, PTX FP8 `SM >= 8.9`, OpenAI/Ollama LAN Gateway, plus `v3.2.2` small-batch `smallGraphExec` speculative decoding (`129.97 tok/s` on `3B`, `65.83–75.6 tok/s` on `7B`, `44.1 tok/s` on `14B` on RTX 5060). |
| **Toolchain & Reference (`v2_triton`)** | **`engine.v2_triton`** *(Python + PyTorch + Triton — [details below](#toolchain-v2_triton-installation-cli--repo-layout))* | **Cartridge creation & validation:** conversion (`pack`), distillation (`V11 GPTQ` / `V12 Codebook KD`), JSON benchmark suite (`HumanEval`, `GSM8K`, `RULER-8K`), and inference fallback for **MoE (`qwen2moe`)**. |

> **Practical takeaway:**
> - **To distribute/run dense inference (end users):** ship only **`hpkia.exe` + `hpkia-worker-v3.exe`** (zero Python, zero Triton).
> - **To pack, distill, benchmark cartridges (local/Colab) or run MoE:** use the [`v2_triton` Toolchain](#toolchain-v2_triton-installation-cli--repo-layout) in this repository.

---

## Supported Architectures & Requirements

Model dimensions (`dim`, `ffn_dim`, `block_count`, `n_heads`, `n_kv`, `head_dim`, `eps`, `rope_base`, `QK-Norm`, and optional `biases`) are read dynamically from the GGUF / `.hpkia` header, enabling any compatible size across the families below:

| Architecture (`general.architecture`) | Validated / Compatible Examples | Chat Template / EOS |
| :--- | :--- | :--- |
| **`qwen2`** | Qwen2.5 & Qwen2.5-Coder (`0.5B`, `3B`, `7B`, `14B`, `32B`, `72B`), DeepSeek-R1-Distill-Qwen | ChatML (`<\|im_end\|>`, `<\|endoftext\|>`) |
| **`qwen3`** | Qwen3 (`0.6B`, `1.7B`, `4B`, `8B`, `14B`, `32B`, with `QK-Norm` and explicit `head_dim`) | ChatML + `/no_think` or `--thinking` |
| **`llama`** | Llama 3 / 3.1 / 3.2 / 3.3 (`3B`, `8B`, `70B` — Dense SwiGLU + GQA, incl. ChatML fine-tunes like Hermes-3) | Llama 3 (`<\|eot_id\|>`, `<\|end_of_text\|>`) or auto-ChatML |
| **`mistral`** | Mistral Dense (`Mistral-7B`, `Mistral-Nemo-12B`, `Mistral-Small-24B` — SwiGLU + GQA) | Mistral Instruct (`[INST] ... [/INST]`, `</s>`) or auto-ChatML |
| **`qwen2moe`** | Qwen1.5-MoE-A2.7B *(via `v2_triton` runtime while MoE is not yet ported to native `v3.x`)* | ChatML (`<\|im_end\|>`, `<\|endoftext\|>`) |

**Structural requirements checked automatically** (via `check` or before `pack` starts):
- Transformer block using **RMSNorm + RoPE + GQA + SwiGLU** (`gate`, `up`, `down`);
- `embedding_length` (`dim`), `feed_forward_length` (`ffn_dim`), and `n_heads * head_dim` divisible by **`128`** (for `FWHT128` and `RVQ` kernels);
- `n_heads` divisible by `n_kv`, and `head_dim` (read from `attention.key_length` or Q projection) in `{32, 64, 128, 256}`.

---

## Compression Profiles (`--profile`)

> **Golden input rule:** always convert from a **`Q8_0`**, **`BF16`**, or **`FP16`** GGUF. Compressing an already-quantized `Q4_K_M` GGUF propagates noise through the `FWHT128` rotation and causes double quantization loss.

| Name (CLI Flag) | Attention (`attn_*`) | FFN (`gate` / `up` / `down`) | `output.weight` | Calibration | GPU `bpw`* | When to use |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Standard (`p2`)** | `FP8` (E4M3) | `RVQ G=4, L=2` (`blk.0` at `L=3`) | `RVQ G=4, L=3` | ❌ | `~5.05` | **Default for `0.5B–7B/8B`** and small `Llama`/`Mistral`: max speed and fidelity without KD. |
| **Compat (`p1`)** | `RVQ G=4, L=3` | `RVQ G=4, L=2` (`blk.0` at `L=3`) | `RVQ G=4, L=3` | ❌ | `~4.65` | Pure `G=4` variant without `FP8` (useful on GPUs lacking native `FP8`, e.g., RDNA3). |
| **Fast-12G (`p3a`)** | `RVQ G=4, L=3` | `RVQ G=8, L=3` | `RVQ G=8, L=3` | ❌ | `~3.80` | Uniform 3-stage `G=8` for fast zero-calibration conversion on `12 GB+` GPUs. |
| **Legacy (`p3b`)** | `RVQ G=4, L=3` | `RVQ G=8, L=2` | `RVQ G=8, L=2` | RMS (32 prompts) | `~2.98` | High uniform compression on `7B–14B` (`100%` `RULER 8K` on `Qwen2.5-14B`). |
| **Legacy+ (`p3b_plus`)** | `RVQ G=4, L=3` | `blk.0` at `G=8, L=4`; others `G=8, L=2` | `RVQ G=8, L=4` | RMS (32 prompts) | `~3.05` | Same as `p3b`, reinforcing `blk.0` and `lm_head` for just `+85 MB`. |
| **Precision (`p3c`)** *(default)* | `RVQ G=4, L=3` | `blk.0` `G=8, L=4`; `ffn_down` `L=3`; `gate/up` `L=2` | `RVQ G=8, L=4` | RMS (32 prompts) | `~3.30` | **Highest *zero-KD* quality for `14B`** on 8 GB (`1K–2K KV`) or `32B` on 16 GB. |
| **Extended (`p3d`)** | `GPTQ G=8, L=3` | `blk.0` `G=8, L=3`; others `G=8, L=2` (Cholesky) | `RVQ G=8, L=3` | Hessian (`V11`) | **`~2.38`** | **Smallest footprint & highest context/speed on `14B`** (`4.40 GB`, **`32.2 tok/s`**, **`8K KV BF16`** on 8 GB). |
| **Compact (`p3d_plus`)** | `GPTQ G=8, L=3` | `blk.0` `L=3`; `ffn_down` `GPTQ L=3`; `gate/up` `L=2` | `RVQ G=8, L=3` | Hessian (`V11`) | `~2.66` | **Balance between `Extended` and `Precision`:** Cholesky compensation + `L=3` protection on `ffn_down` (`~4.88 GB` on `14B`, `8K KV FP8`). |
| **Small-GPTQ (`v11_gptq`)** | `FP8` (E4M3) | `GPTQ-RVQ G=8, L=3` (Cholesky 128) | `FP8` | Hessian (`V11`) | `~4.10` | **Required for `G=8` on `<= 3B` (`dim <= 2048`)**, ideal base for `V12 KD`. |
| **MoE (`moe_asym`)** | `FP8` (E4M3) | `shexp` in `FP8`; *hot experts* `G=8, L=3`; *cold* `G=8, L=2` | `FP8` | Routing | `~2.65` | Exclusive to sparse `qwen2moe` models (`Qwen1.5-MoE-A2.7B`). |

- **`G=4` vs. `G=8` (`*GPU bpw` excludes `token_embd`, kept in CPU pinned RAM):** each stage uses a `256`-centroid codebook (`8 bits` per index) + `rblk` (`BF16` per `128`-element block = `0.125 bpw`). Under `G=4` (`4` weights/index), each stage costs **`2 bpw`** (`L=2 ≈ 4.13 bpw`, `L=3 ≈ 6.13 bpw`); under `G=8` (`8` weights/index), each stage costs **`1 bpw`** (`L=2 ≈ 2.13 bpw`, `L=3 ≈ 3.13 bpw`, `L=4 ≈ 4.13 bpw`).

---

## Full Benchmark Suite & Practical Tests

### RTX 5060 (8 GB VRAM / Windows 11 WDDM)

Raw auditable JSON reports are available in [`benchmarks/`](benchmarks/):

| Model / Profile | Disk | Prefill (`512t`) | Decode (`M=1`, `v2_triton`) | Validated Quality (`HumanEval` / `GSM8K` / `RULER`) |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen3-14B p3c`** *(zero-KD)* | `5,839 MB` | **`0.82s`** (`623.1 tok/s`) | **`24.65 tok/s`** (`2K KV FP8`) | **`78.05%`** `HumanEval-164 (Full)`, **`85.00%`** `GSM8K-100` |
| **`Qwen3-14B p3d_plus`** *(V11, zero-KD)* | `4,815 MB` | **`0.56s`** (**`917.5 tok/s`**) | **`29.03 tok/s`** (`8K KV FP8`) | **`65.24%`** `HumanEval-164 (Full)`, **`77.00%`** `GSM8K-100`, **`100%`** `RULER 8K` |
| **`Qwen3-14B p3d`** *(V11, zero-KD)* | **`4,401 MB`** | **`0.54s`** (**`943.5 tok/s`**) | **`31.71–32.29 tok/s`** (**`8K KV BF16`**) | **`65.85%`** `HumanEval-164 (Full)`, **`71.00%`** `GSM8K-100`, **`100%`** `RULER 8K` |
| **`Qwen2.5-14B p3b`** *(zero-KD)* | `5,419 MB` | `1.26s` (`405 tok/s`, `Chunk512`) | **`23.59 tok/s`** (`1K`) / `7.72` (`8K`) | **`100.0%` (`12/12`)** on **`RULER 8K`** (`KV FP8`) |
| **`Qwen2.5-7B p2`** *(HPKIA)* | `4,338 MB` | **`0.77s`** (`664.1 tok/s`) | **`31.50 tok/s`** *(**`65.83 tok/s`** on `v3.0`, **`75.6 tok/s`** on `v3.2.2`)* | **`76.22%`** `HumanEval-164 (Full)`, **`87.00%`** `GSM8K-100`, **`100%`** `RULER 8K` |
| **`Qwen2.5-7B` (`Q4_K_M` Ollama)** *(baseline)* | `~4.7 GB` | — | `~60.66 tok/s` *(llama.cpp)* | **`82.32%`** `HumanEval-164 (Full)`, **`92.00%`** `GSM8K-100`, **`100%`** `RULER 8K` |
| **`Qwen2.5-3B p2`** *(HPKIA)* | `1,863 MB` | **`0.37s`** (**`1,382 tok/s`**) | **`65.18 tok/s`** *(**`129.97 tok/s`** on `v3.0`)* | **`59.76%`** `HumanEval-164 (Full)`, **`72.50%`** `GSM8K-200`, **`100%`** `RULER 8K & 16K` (`75%` at `32K`) |
| **`Qwen2.5-3B` (`Q4_K_M` Ollama)** *(baseline)* | `~1.9 GB` | — | `~109.58 tok/s` *(llama.cpp)* | **`65.24%`** `HumanEval-164 (Full)`, **`77.50%`** `GSM8K-200`, `83.33%` `RULER 8K` |
| **`Qwen1.5-MoE-A2.7B KD50`** (`dyn0`) | `5,590 MB` | — | **`71.73 tok/s`** (`76.91` `dyn04`) | **`46.67%`** `GSM8K-30`, **`35.00%`** `HumanEval-40` |
| **`Qwen2.5-3B v11_kd`** | `1,557 MB` | **`0.21s`** (`2,451 tok/s`) | **`61.67–77.53 tok/s`** (`BF16`) | **`88.10%`** `Top-1`, **`43.33%`** `GSM8K-30` |

### Larger Models (`24B` / `32B`) on NVIDIA L4 (24 GB VRAM / Linux)

Raw reports in [`benchmarks/qwen3_32b_p3d_plus_l4.json`](benchmarks/qwen3_32b_p3d_plus_l4.json) and [`benchmarks/mistral_small_24b_p3c_l4.json`](benchmarks/mistral_small_24b_p3c_l4.json):

| Model / Profile | Disk | Prefill (`512t`) | Decode (`M=1`, `v2_triton`) | Validated Quality (`HumanEval` / `GSM8K` / `RULER`) |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen3-32B p3d_plus`** *(V11, zero-KD)* | `10,756 MB` | **`1.18s`** (`435.3 tok/s`, `Full`) | **`9.91 tok/s`** (`8K KV BF16`) | **`75.61%`** `HumanEval-164 (Full)`, **`78.00%`** `GSM8K-100`, **`100.0%` (`12/12`)** `RULER 8K` |
| **`Mistral-Small-24B p3c`** *(zero-KD)* | `8,559 MB` | **`1.06s`** (`484.0 tok/s`, `Full`) | **`12.71 tok/s`** (`8K KV BF16`) | **`64.63%`** `HumanEval-164 (Full)`, **`79.00%`** `GSM8K-100`, **`100.0%` (`12/12`)** `RULER 8K` |

### Practical Long-Generation Test: Snake Game (HTML + CSS + JS)

Tested with automatic context (`max_seq=auto`, `repetition_penalty=1.1`, RTX 5060 8 GB WDDM) requesting a complete single-file HTML Snake game (`<canvas>` + CSS + JS):

| Cartridge / Profile | `max_seq` / `KV` | Decode (`tok/s`) | Generated Tokens | Result |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen2.5-7B p2`** | `8192` / `BF16` | **`29.92`** | `1,036` | ✅ **Complete** (`<canvas>` + `<style>` + `<script>` + `</html>`) |
| **`Qwen3-14B p3d`** | `8192` / `BF16` | **`20.02`** | `672` | ✅ **Complete** (`<canvas>` + `<style>` + `<script>` + `</html>`) |
| **`Qwen2.5-3B p2`** | `8192` / `BF16` | **`55.68`** | `1,177` | ⚠️ **Partial** (`<script>` + `</html>`, no `<canvas>` — used CSS grid) |
| **`Qwen3-14B p3d_plus`** | `256` / `FP8` | — | — | ❌ **Did not fit in `auto` context** (`max_seq=256`, only `176` tokens left for HTML+CSS+JS) |
| **`Qwen3-14B p3c`** | `256` / `FP8` | — | — | ❌ **Did not fit in `auto` context** (`max_seq=256`, only `176` tokens left for HTML+CSS+JS) |
| **`Qwen2.5-14B p3b`** | `256` / `FP8` | — | — | ❌ **Did not fit in `auto` context** (`max_seq=256`, only `184` tokens left for HTML+CSS+JS) |

> **Note on `--max-seq auto` under Windows WDDM:** `negotiate_max_seq` in `dense_runtime.py` steps down context (`8192 → 4096 → 2048 → 1024 → 512 → 256`) while preserving a `350 MB` safety margin for the WDDM driver. On a clean GPU in the main benchmarks, `p3d_plus` negotiated `8192 / FP8` and `p3c` negotiated `2048 / FP8`; during the Snake Game run, Windows desktop/UI apps occupied extra VRAM, causing the headroom after loading 14B weights (`4,815–5,839 MB`) to drop to `256 / FP8`.

### Qualitative CLI Chat Tests (6-Prompt Battery)

| Cartridge / Profile | Config (`max_seq` / `KV`) | Decode (`tok/s`) | 1. Code | 2. Math | 3. Sanity | 4. JSON no `"a"` | 5. Needle | 6. Thinking |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B p2`** | `8192` / `BF16` | **`46.0 – 59.2`** | ✅ Exact | ✅ `10` & `8` | ✅ `zero` | ⚠️ Used `"Terra"`/`"Marte"` | ⚠️ `14mm` / `NBR 35x52` | — |
| **`Hermes-3-Llama-3.2-3B p2`** *(from `Q8_0`)* | `8192` / `BF16` | **`57.7 – 58.7`** | ✅ Exact | ❌ Wrong equation | ✅ No hallucination | ⚠️ Order / `"Terra"` | ⚠️ `14mm` / `NBR 35x52` | — |
| **`Hermes-3-Llama-3.2-3B p3c`** *(from `Q4_K_M`)* | `8192` / `BF16` | `76.2 – 78.9` | ❌ Double loss | ❌ Double loss | ❌ Drifted | ❌ Broken | ❌ Mixed lines | — |
| **`Qwen2.5-7B p2`** | `8192` / `BF16` | **`29.5 – 30.1`** | ⚠️ `defaultdict` | ✅ `10` & `8` | ✅ `zero` | ⚠️ Used `"Marte"` | ✅ `14mm` & `412` | — |
| **`Qwen2.5-14B p3b`** | `256` (`auto`) / `FP8` | `16.7 – 26.2` | ⚠️ Cut at `256`t | ⚠️ Cut at `256`t | ✅ `zero` | ❌ `"terraia"` | ⚠️ `14mm` / `NBR` | — |
| **`Qwen3-14B p3d`** *(zero-KD)* | `8192` / `BF16` | **`29.2 – 31.1`** | ⚠️ Returned `dict` | ✅ `10` & `8` | ✅ `zero` | ⚠️ 1 item (`Mercúrio`) | ✅ `14 mm` & `412` | ❌ English loop |
| **`Qwen3-14B p3c`** *(zero-KD)* | `1024` / `FP8` | **`22.9 – 24.1`** | ✅ Exact | ✅ `10` & `8` | ✅ `zero` | ⚠️ Used `"Terra"`/`"Marte"` | ✅ `14 mm` & `412` | ✅ OFF: `quarta` / ⚠️ ON: `1024`t |

---

## Toolchain (`v2_triton`) Installation, CLI & Repo Layout

Although native **`v3.x`** dense inference (`hpkia-worker-v3.exe`) already runs **100% in Go + native CUDA (no Python, no Triton)**, the **`engine.v2_triton`** toolchain remains maintained in this repository for:
1. **Conversion (`pack`) and Distillation (`distill` — `V11 GPTQ` / `V12 Codebook KD`):** cartridge creation and calibration locally or on cloud GPUs.
2. **Benchmark Suite (`bench`):** standardized evaluation (`speed`, `prefill`, `HumanEval`, `GSM8K`, `RULER-8K`) with schema-validated JSON output.
3. **MoE Fallback (`qwen2moe`):** sparse model inference while MoE support is being ported to the native `v3.x` engine.

### Hardware & OS Support Matrix (`v2_triton`)

| Platform / Arch | GPU / Backend | `v2_triton` Status | Notes |
| :--- | :--- | :---: | :--- |
| **Windows (`x86_64`)** | **NVIDIA CUDA** | ✅ **Supported** | Requires **`triton-windows`**. Auto-tunes `Full` vs. `Chunk512` to WDDM cap (`~7.03 GB` on 8 GB cards). |
| **Linux (`x86_64`)** | **NVIDIA CUDA** | ✅ **Supported** | Maximum VRAM headroom (`+600–750 MB` vs. WDDM) in *headless/compute* mode. |
| **Linux (`x86_64`)** | **AMD ROCm** | ⚠️ **Experimental** | Use `--kv-dtype bf16` and non-`FP8` profiles (`p1`/`p3b`/`p3c`) on RDNA3 without native FP8. |
| **Windows (`x86_64`)** | **AMD GPU** | ❌ **Blocked in `v2_triton`** | Blocked at boot (`Triton/ROCm` lacks Windows parity). |
| **`ARM` (`arm64` / `aarch64`)** | Apple Silicon / Snapdragon / ARM64 | ❌ **Out of `v2_triton`** | Blocked by default since it requires `x86_64` + CUDA/ROCm. |

### Installation & Dependencies (`v2_triton`)

> **Important:** Install **GPU-enabled PyTorch** first (plain PyPI `pip install torch` may install CPU-only) and, on Windows, install **`triton-windows`** instead of `triton`.

#### 1. Windows (`x86_64` + NVIDIA CUDA)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# PyTorch CUDA (adjust cu128/cu126 to match your driver: https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Triton for Windows: https://github.com/woct0rdho/triton-windows
pip install -U triton-windows

# Remaining dependencies (+ optional [bench] for HumanEval/GSM8K via datasets)
pip install numpy>=1.26 huggingface_hub>=0.24
pip install -e ".[bench]" --no-deps
```

#### 2. Linux (`x86_64` + NVIDIA CUDA)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -U "triton>=3.0"
pip install -e ".[bench]"
```

#### 3. Linux (`x86_64` + AMD ROCm — Experimental)
```bash
# ROCm prerequisite: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/rocm6.3
pip install -U "triton>=3.0"
pip install -e ".[bench]"
```

### CLI Usage (`v2_triton`)

```powershell
# 0. Check system (CPU, RAM, GPU, CUDA/ROCm policy & deps) and model compatibility
python -m engine.v2_triton doctor
python -m engine.v2_triton check model_q8_0.gguf

# 1. Convert GGUF (or hf://org/repo/model.gguf or ollama://qwen2.5:14b) to .hpkia
#    Use --profile p3c (highest zero-KD quality) or --profile p3d / p3d_plus (max context/speed on 8 GB)
python -m engine.v2_triton pack model_q8_0.gguf --out qwen3_14b_p3c.hpkia --profile p3c

# 2. (Optional) Distill codebooks in-GPU (V12 KD with automatic --train-from & streaming FP16 teacher)
python -m engine.v2_triton distill qwen3_14b_p3c.hpkia --teacher model_q8_0.gguf --out qwen3_14b_p3c_kd50.hpkia --steps 50

# 3. Generate official benchmark JSON report (speed,prefill,humaneval,gsm8k,ruler8k,all)
python -m engine.v2_triton bench qwen3_14b_p3c.hpkia --tests speed,prefill,humaneval,gsm8k --out benchmarks/report.json

# 4. Stream chat in terminal (reference / MoE fallback; pass --keep-history for multi-turn)
python -m engine.v2_triton chat qwen3_14b_p3c.hpkia --max-seq auto --temperature 0.0

# 5. Inspect binary header (CPU-only) or migrate legacy pickle MoE -> pure binary
python -m engine.v2_triton inspect qwen3_14b_p3c.hpkia
python -m engine.v2_triton repack-moe legacy_moe.hpkia --out moe_bin.hpkia --gguf model_moe.gguf
```

### Repository Layout

```text
HPKIA/
├── engine/
│   └── v2_triton/
│       ├── __init__.py
│       ├── __main__.py        # CLI: doctor | check | pack | distill | chat | bench | inspect | repack-moe
│       ├── env_check.py       # CPU/RAM/GPU/OS probe, deps, and Windows+AMD / ARM guard
│       ├── contracts.py       # Dataclasses, JSON Schema Draft-2020-12 validator & internal ABCs
│       ├── format.py          # HPKIA binary container (mmap, zero pickle), GGUF & BPE
│       ├── kernels.py         # Self-contained Triton kernels (Dense + MoE)
│       ├── converter.py       # check validator + local / hf:// / ollama:// converter (p1..p3c, moe_asym)
│       ├── distiller.py       # p3d/p3d_plus/v11_gptq (Cholesky) & V12 Codebook KD (--train-from auto)
│       ├── dense_runtime.py   # DenseRuntime (Qwen2.5 / Qwen3 / Llama / Mistral, Full/Chunk512)
│       ├── moe_runtime.py     # MoERuntime (pure binary, automatic post-KD dyn0)
│       ├── chat_cli.py        # Streaming ChatML/Llama/Mistral interactive REPL
│       └── bench_json.py      # speed/prefill/humaneval/gsm8k/ruler8k suite -> validated JSON
├── hpkia-v2.1-node/           # Go Control Plane (hpkia.exe: SQLite catalog, OpenAI/Ollama LAN gateway, CLI)
├── hpkia-v3-native/           # Native Go + CUDA Driver API worker (hpkia-worker-v3.exe: v3.0 -> v3.2.2)
│   ├── include/hpkia/         #   compat_gpu.cuh & C++ headers
│   ├── src/kernels/           #   CUDA kernels (.cu) embedded via //go:embed
│   └── native_driver/         #   Go zero-CGO Windows / dlopen Linux driver + TDD suite
├── benchmarks/                # Public JSON reports validated against schema v2.0
├── specs/                     # Official JSON Schemas (hpkia_v2_format & hpkia_v2_bench)
├── tests/                     # 55 TDD tests and synthetic mocks (mock_gguf, mock_cuda, mock_runtime)
└── docs/
    ├── ARCHITECTURE.md        # .hpkia binary spec, FWHT128 + RVQ/GPTQ math, kernels & v3.x native engine
    └── SCALING_GUIDE.md       # Operational rules, VRAM sizing (8/12/16/24 GB), profiles & ablation lessons
```

### TDD Tests

Suite with **55 unit and integration tests** covering the binary format, JSON schemas, dequantizers, converter, distiller, runtimes, Chat CLI, benchmarks, and edge-case QA:

```powershell
python -m unittest discover -s tests -t . -v
```

---

## Technical Docs, Version Log, Contact & License

1. **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — `.hpkia` binary container specification, `FWHT128` + `RVQ` + `V11 GPTQ-RVQ` + `V12 Codebook KD` math, Triton `Multi-row` kernels (`v2_triton`), and the native Go/CUDA runtime (`v3.0` → `v3.2.2`).
2. **[`docs/SCALING_GUIDE.md`](docs/SCALING_GUIDE.md)** — Operational golden rules, VRAM sizing formulas, hardware tier recommendations (`8/12/16/24 GB`), and experimental ablation summary.
3. **Version Log (`v2.0` → `v2.1` → `v3.0` → `v3.2.2`):**
   - **`v2.0`:** Pure-binary `.hpkia` container (zero `pickle`), `engine.v2_triton` CLI (`doctor`, `check`, `pack`, `distill`, `bench`, `chat`, `inspect`, `repack-moe`), `V11 GPTQ-RVQ`, and `V12 Codebook KD`.
   - **`v2.1`:** Go Control Plane (`hpkia.exe`) with SQLite catalog and OpenAI (`/v1/*`) + Ollama (`/api/*`) LAN gateway.
   - **`v3.0`:** Native Go + CUDA Driver API worker (`hpkia-worker-v3.exe`: zero Python, zero Triton, zero CGO on Windows; `dlopen` on Linux), native `24-bit` packing, `CUDAGraph` (`M=1`), PTX FP8 (`SM >= 8.9`), and adaptive `cuBLAS` `BF16` prefill (`129.97 tok/s` on `Qwen2.5-3B p2`, `65.83 tok/s` on `Qwen2.5-7B p2`).
   - **`v3.2.2` *(Current)*:** Fused small-batch kernels (`S = 2..8`), `smallGraphExec` CUDA Graph for speculative verification, and batched `lm_head` + `argmax` (`74.3–75.6 tok/s` on `Qwen2.5-7B p2`, `44.1 tok/s` on `Qwen3-14B p3d` on RTX 5060).

### Contact

- **E-mail:** [contato.hyperpack@gmail.com](mailto:contato.hyperpack@gmail.com)

### License

Distributed under the **Apache 2.0** license. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
