# HPKIA Scaling & Operations Guide

Practical operational rules, VRAM sizing formulas, hardware tier recommendations (`8 GB` to `24 GB`), and experimental ablation lessons for **HPKIA**.

---

## 1. Operational Rules

1. **Always convert from `Q8_0`, `BF16`, or `FP16` GGUF — never `Q4_K_M`:**
   - The `FWHT128` Hadamard rotation spreads existing `Q4_K` block noise across all channels before `RVQ`, causing double quantization loss.
   - *Verified evidence:* `Hermes-3-Llama-3.2-3B` packed from `Q8_0` (`p2`) preserved code and sanity (`58.7 tok/s`), whereas packing from `Q4_K_M` (`p3c`) broke logic, JSON formatting, and needle retrieval.
2. **Account for Windows 11 WDDM vs. Linux VRAM ceilings:**
   - On an `8,151 MiB` GPU (e.g., RTX 5060), Windows 11 WDDM reserves `~750–1,000 MB` for the desktop compositor and driver, leaving **`~7,031 MB`** usable before silent PCIe paging (which drops `14B` decode from `17–32 tok/s` to `< 9 tok/s`).
   - On **Linux Headless**, the same `8 GB` card exposes **`~7,650–7,800 MB`** (`+600–750 MB` extra for KV-Cache or `L3` stages).
3. **Keep `token_embd.weight` in CPU Pinned RAM:**
   - For large vocabularies (`151,936` in Qwen, `128,256` in Llama 3), keeping embeddings in pinned CPU RAM saves **`~0.6–1.1 GB` of VRAM** at the cost of a single `1×dim` (`< 10 KB`) lookup per generated token.
4. **Choose `KV FP8` when VRAM headroom is `< 1.2 GB`, and `KV BF16` when headroom is abundant:**
   - `KV FP8 (E4M3)` halves context memory (`2K` on `Qwen3-14B`: `327 MB → 163 MB`; `8K`: `1,310 MB → 655 MB`) while maintaining **`100%` (`12/12`) on `RULER 8K`**.
   - On ultra-compact profiles (`Qwen3-14B p3d` at `4.40 GB`, or `3B/7B p2`), **`8K KV BF16`** fits comfortably without FP8 conversion overhead.
5. **Respect `dim <= 2048` limits for `G=8 L2`:**
   - Narrow models (`<= 3B`, `dim <= 2048`) lack sufficient redundancy for `2.125 bpw` on `gate`/`up`. Use `G=4` (`p2`/`p1`) or `v11_gptq` (`G=8 L3` with Cholesky).
6. **Output token budgets on `Qwen3` & `GSM8K`:**
   - Reasoning models are verbose; allow `--gsm-max-tokens 512` for accurate evaluation and enable `--thinking` only when `max_seq >= 4096`.
7. **Never use `dyn04` pruning on distilled MoE cartridges (`kd_steps > 0`):**
   - `V12 KD` calibrates centroids assuming the full `Top-K` sum (`dyn0`). `MoERuntime` automatically enforces `dyn0` when `kd_steps > 0`.

---

## 2. VRAM Sizing Formulas

Before downloading or packing a model, you can estimate VRAM usage and decode speed within `< 8%` error:

1. **Resident GPU Weights (`VRAM_weights`):**
   $$\text{VRAM}_{\text{weights}} \approx \frac{(P_{\text{total}} - V \cdot d) \times \text{bpw}_{\text{profile}}}{8}$$
   where $P_{\text{total}}$ is total parameters, $V \cdot d$ is `token_embd.weight` (stored in CPU RAM; note that with tied embeddings `output.weight` remains on GPU), and $\text{bpw}_{\text{profile}}$ is from the profile table (`p3d ≈ 2.38`, `p3d_plus ≈ 2.66`, `p3c ≈ 3.30`, `p2 ≈ 5.05`, `moe_asym ≈ 2.65`).

2. **KV-Cache Memory (`VRAM_KV`):**
   $$\text{VRAM}_{\text{KV}} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times S_{\max} \times B_{\text{dtype}}$$
   where $B_{\text{dtype}} = 1$ byte for `KV FP8` and $2$ bytes for `KV BF16`.

3. **Decode Throughput (`M=1` Effective Roofline):**
   $$\text{TPS}_{\text{decode}} \approx \frac{\eta \times \text{BW}_{\text{GPU}}}{\text{Bytes}_{\text{active per token}}}$$
   where end-to-end efficiency $\eta \approx 0.48\text{–}0.55$ in `v2_triton` (`132–150 GB/s` sustained on a `272 GB/s` RTX 5060), and higher in the native `v3.x` CUDA runtime (`CUDAGraph` + speculative `smallGraphExec`). For **MoE**, $\text{Bytes}_{\text{active per token}}$ counts only Attention + Shared Expert + `Top-K` routed experts.

---

## 3. Hardware Tiers (`8 GB` / `12 GB` / `16 GB` / `24 GB`)

| VRAM Tier | Usable Budget (WDDM / Linux) | Recommended Models & Profiles | Safe KV-Cache | Expected Outcome |
| :--- | :---: | :--- | :---: | :--- |
| **`8 GB`** *(RTX 4060 / 5060)* | `~7.03 GB` / `~7.7 GB` | **`Qwen3-14B p3d`** (`4.40 GB`)<br>**`Qwen3-14B p3d_plus`** (`4.82 GB`)<br>**`Qwen3-14B p3c`** (`5.84 GB`)<br>**`Qwen2.5-7B p2`** (`4.34 GB`) | `8K BF16` (`p3d`, `7B p2`)<br>`8K FP8` (`p3d_plus`)<br>`2K FP8` (`p3c`) | `14B` fits 100% in VRAM at `24–32 tok/s` (`44.1 tok/s` `p3d` spec on `v3.2.2`); `7B p2` hits `65.8–75.6 tok/s` on `v3.x`. *(Dense `24B`/`32B` do not fit in `8 GB` WDDM.)* |
| **`12 GB`** *(RTX 3060 12GB / 4070 / 5070)* | `~10.6 GB` / `~11.5 GB` | **`Mistral-Small-24B`** (`p3d` `~7.4 GB` / `p3d_plus` `~8.1 GB`)<br>**`Qwen3-14B p3c`** (`5.84 GB`) | `8K FP8` (`24B`)<br>`16K+ BF16` (`14B`) | Runs modern `24B` dense models 100% resident in VRAM (`28–42 tok/s` on `4070/5070`). |
| **`16 GB`** *(RTX 4060 Ti / 5060 Ti 16GB / RX 7800 XT)* | `~14.5 GB` / `~15.4 GB` | **`Qwen3-32B`** (`p3d_plus` `10.76 GB` / `p3c` `~12.8 GB`)<br>**`Qwen2.5-Coder-32B`** (`p3d_plus`) | `8K–16K FP8` | Eliminates PCIe offload of `~19.8 GB` `Q4_K_M` `32B` models (`17–24 tok/s` resident vs. `3–6 tok/s` offloaded). |
| **`24 GB`** *(RTX 3090 / 4090 / NVIDIA L4)* | `~22.2 GB` / `~23.5 GB` | **`Qwen3-32B p3d_plus`** (`10.76 GB`)<br>**`Mistral-Small-24B p3c`** (`8.56 GB`)<br>**`Llama-3.3-70B p3d`** (`~20.4 GB`) | `8K BF16` (`24B`/`32B`)<br>`4K–8K FP8` (`70B`) | `32B` and `24B` validated on L4 (`9.91` and `12.71 tok/s`, `100%` `RULER 8K`); fits `70B` dense on a single `24 GB` GPU. |

---

## 4. What Didn't Work (Ablation Summary)

Summary of approaches tested on the RTX 5060 (`272 GB/s` GDDR7) and **discarded** in favor of the current architecture:

| Discarded Approach | Measured Result | Engineering Reason |
| :--- | :--- | :--- |
| **Lossless compression (`V3K-SoA` / Huffman) on `Q4_K` / `Q8_0`** | Only `3%–6%` size reduction | Lower weight bits already have near-maximal entropy (`~7.9 bits/byte`). |
| **Text-style `dynCache3` / `Phrase4` on RVQ indices** | `1.8%` hit rate (`0%` net gain) | Post-`FWHT128`, spatially adjacent weights are statistically independent. |
| **`T-MAC` lookup tables (`640 KB` partial-product LUT/layer)** | `0.28×` (`3.5×` slower than `RVQ`, `1.127 ms`) | Exceeds the `128 KB` L1/Shared memory per SM, causing severe cache thrashing. |
| **`INT8` (scaled) or `FP8` codebooks** | `INT8`: `0.63×` (`0.505 ms`); `FP8`: `+7%` speed with precision loss | Native `uint16 → bf16` bitcast (`4× BF16` in `uint64`) beats ALU conversion in both speed and accuracy. |
| **`Split-K=4` with `tl.atomic_add` at `M=1`** | `0.47×–0.71×` | L2 atomic contention and output zeroing cost more than sequential reduction. |
| **Python eager CPU→GPU LRU cache for Cold MoE Experts** | Dropped decode from `71.7` to `10.3 tok/s` | Breaking `CUDAGraph` for CPU cache checks destroys `M=1` throughput. |
