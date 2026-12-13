[English](README.md) | [Português](README.pt-BR.md)

# HPKIA — Compressão Assimétrica e Inferência de LLMs (`.hpkia`, Apache 2.0)

**HPKIA** é um formato binário aberto (**100% binário puro, zero `pickle`, `mmap`-friendly**) e um ecossistema de compressão assimétrica (`FWHT128` + `RVQ` + `V11 GPTQ-RVQ` + `V12 Codebook KD`) projetado para rodar LLMs densos (`0.5B` a `32B+`) e MoE com alto contexto e velocidade em GPUs de consumo — incluindo rodar **`Qwen3-14B` (`4,40 GB`) a `~32 tok/s` (`44,1 tok/s` com speculative decoding na `v3.2.2`) e contexto `8K` em uma GPU de `8 GB` VRAM**.

---

## Benchmarks em Destaque

Medidos em **RTX 5060 (8 GB VRAM, Windows 11 WDDM)** e **NVIDIA L4 (24 GB VRAM, Linux)** com relatórios JSON brutos em [`benchmarks/`](benchmarks/):

| Modelo / Perfil | GPU | Tamanho em Disco | `bpw` GPU | Velocidade de Decode (`M=1`) | HumanEval-164 | GSM8K | RULER 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-14B p3d`** *(V11 GPTQ)* | RTX 5060 8GB | `4.401 MB` | `~2,38` | **`32,29 tok/s`** (`v2_triton`) / **`44,1 tok/s`** (`v3.2.2` spec) | `65,85%` | `71,00%` | **`100,0%`** |
| **`Qwen3-14B p3c`** *(sem KD)* | RTX 5060 8GB | `5.839 MB` | `~3,30` | **`24,65 tok/s`** (`v2_triton`, `2K KV`) | **`78,05%`** | **`85,00%`** | — |
| **`Qwen2.5-7B p2`** | RTX 5060 8GB | `4.338 MB` | `~5,05` | **`65,83 tok/s`** (`v3.0`) / **`75,6 tok/s`** (`v3.2.2` spec) | `76,22%` | `87,00%` | **`100,0%`** |
| **`Qwen2.5-3B p2`** | RTX 5060 8GB | `1.863 MB` | `~5,05` | **`129,97 tok/s`** (`v3.0` CUDAGraph) | `59,76%` | `72,50%` | **`100,0%`** |
| **`Qwen3-32B p3d_plus`** *(V11 GPTQ)* | NVIDIA L4 24GB | `10.756 MB` | `~2,66` | **`9,91 tok/s`** (`8K KV BF16`) | **`75,61%`** | **`78,00%`** | **`100,0%`** |
| **`Mistral-Small-24B p3c`** *(sem KD)* | NVIDIA L4 24GB | `8.559 MB` | `~3,30` | **`12,71 tok/s`** (`8K KV BF16`) | `64,63%` | `79,00%` | **`100,0%`** |

---

## Quickstart (Rodar em 2 Minutos)

### A) Runtime Nativo Go/CUDA (`v3.x` — Zero Python, Zero Triton)

Baixe `hpkia.exe` e `hpkia-worker-v3.exe` na aba **Releases** (ou compile a partir de `hpkia-v2.1-node/` e `hpkia-v3-native/native_driver/` com `go build`), faça o download de um cartucho `.hpkia` pré-comprimido e inicie o chat ou o servidor compatível com OpenAI/Ollama:

```powershell
# 1. Baixar um cartucho (ex.: Qwen3-14B p3d para 8 GB VRAM)
hf download Thi2011/HPKIA-Qwen3-14B-p3d qwen3_14b_p3d.hpkia --local-dir .\cartridges

# 2a. Chat interativo direto no terminal (zero Python)
.\hpkia.exe run --model .\cartridges\qwen3_14b_p3d.hpkia --worker-bin ".\hpkia-worker-v3.exe"

# 2b. Ou iniciar o servidor OpenAI (/v1/*) + Ollama (/api/*)
.\hpkia.exe serve --addr 127.0.0.1:11435 --scan-dir ".\cartridges" --worker-bin ".\hpkia-worker-v3.exe"
```

### B) Toolchain Python/Triton (`v2_triton` — Pack, Distill, Bench & MoE)

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128 && pip install -U triton-windows && pip install -e ".[bench]" --no-deps
python -m engine.v2_triton pack modelo_q8_0.gguf --out qwen3_14b_p3c.hpkia --profile p3c
python -m engine.v2_triton chat qwen3_14b_p3c.hpkia --max-seq auto --temperature 0.0
```

---

## Modelos Pré-Comprimidos (Hugging Face Hub)

Cartuchos **`.hpkia`** prontos para download e execução direta tanto no motor nativo **`v3.x`** quanto na toolchain **`v2_triton`**:

| Modelo / Perfil | Tamanho | Repositório Hugging Face | Comando rápido (`hf download`) |
| :--- | :---: | :--- | :--- |
| **`Qwen3-32B p3d_plus`** *(V11 GPTQ)* | `10.756 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen3-32B-p3d-plus | `hf download Thi2011/HPKIA-Qwen3-32B-p3d-plus qwen3_32b_p3d_plus.hpkia --local-dir .` |
| **`Mistral-Small-24B p3c`** | `8.559 MB` | https://huggingface.co/Thi2011/HPKIA-Mistral-Small-24B-p3c | `hf download Thi2011/HPKIA-Mistral-Small-24B-p3c mistral_small_24b_p3c.hpkia --local-dir .` |
| **`Qwen3-14B p3c`** | `5.839 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen3-14B-p3c | `hf download Thi2011/HPKIA-Qwen3-14B-p3c qwen3_14b_p3c.hpkia --local-dir .` |
| **`Qwen3-14B p3d`** *(V11 GPTQ)* | `4.401 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen3-14B-p3d | `hf download Thi2011/HPKIA-Qwen3-14B-p3d qwen3_14b_p3d.hpkia --local-dir .` |
| **`Qwen2.5-14B p3b`** | `5.419 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-14B-p3b | `hf download Thi2011/HPKIA-Qwen2.5-14B-p3b qwen25_14b_p3b.hpkia --local-dir .` |
| **`Qwen2.5-7B p2`** | `4.338 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-7B-p2 | `hf download Thi2011/HPKIA-Qwen2.5-7B-p2 qwen25_7b_p2.hpkia --local-dir .` |
| **`Qwen2.5-3B p2`** | `1.863 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-3B-p2 | `hf download Thi2011/HPKIA-Qwen2.5-3B-p2 qwen25_3b_p2.hpkia --local-dir .` |
| **`Hermes-3-Llama-3.2-3B p2`** | `2.140 MB` | https://huggingface.co/Thi2011/HPKIA-Hermes-3-Llama-3.2-3B-p2 | `hf download Thi2011/HPKIA-Hermes-3-Llama-3.2-3B-p2 hermes3_llama32_3b_p2.hpkia --local-dir .` |
| **`Qwen2.5-0.5B p2 + KD14B`** | `345 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-0.5B-p2-kd14b | `hf download Thi2011/HPKIA-Qwen2.5-0.5B-p2-kd14b qwen25_05b_p2_kd14b.hpkia --local-dir .` |

---

## Arquitetura do Ecossistema (`v3.x` Nativo vs. `v2_triton`)

Todos os módulos compartilham **exatamente o mesmo formato binário `.hpkia`**, separados em duas camadas complementares:

| Camada | Binários / Stack | Para que serve |
| :--- | :--- | :--- |
| **Inferência Nativa (`v3.0` → `v3.2.2`)** | **`hpkia.exe` + `hpkia-worker-v3.exe`** *(100% Go + CUDA nativo: `nvcuda.dll` + `nvrtc` + `cublas`)* | **Distribuição e uso final em inferência densa — zero Python e zero Triton.** `24-bit` nativo, `CUDAGraph`, PTX FP8 `SM >= 8.9`, Gateway OpenAI/Ollama LAN e speculative decoding via `smallGraphExec` na `v3.2.2` (`129,97 tok/s` no `3B`, `65,83–75,6 tok/s` no `7B` e `44,1 tok/s` no `14B` na RTX 5060). |
| **Toolchain & Referência (`v2_triton`)** | **`engine.v2_triton`** *(Python + PyTorch + Triton — [detalhes abaixo](#toolchain-v2_triton-instalação-cli--estrutura))* | **Criação e validação de cartuchos `.hpkia`:** conversão (`pack`), destilação (`V11 GPTQ` / `V12 Codebook KD`), suíte de benchmark JSON (`HumanEval`, `GSM8K`, `RULER-8K`) e fallback de inferência para **MoE (`qwen2moe`)**. |

> **Resumo prático:**
> - **Para distribuir/rodar inferência densa (usuário final):** entregue apenas **`hpkia.exe` + `hpkia-worker-v3.exe`** (zero Python, zero Triton).
> - **Para gerar, destilar, validar cartuchos (local/Colab) ou rodar MoE:** use a [Toolchain `v2_triton`](#toolchain-v2_triton-instalação-cli--estrutura) deste repositório.

---

## Arquiteturas Suportadas e Requisitos

As dimensões (`dim`, `ffn_dim`, `block_count`, `n_heads`, `n_kv`, `head_dim`, `eps`, `rope_base`, `QK-Norm` e `biases` opcionais) são lidas dinamicamente do GGUF/cabeçalho `.hpkia`, permitindo converter e executar qualquer tamanho compatível das famílias abaixo:

| Arquitetura (`general.architecture`) | Exemplos Validados / Compatíveis | Template de Chat / EOS |
| :--- | :--- | :--- |
| **`qwen2`** | Qwen2.5 & Qwen2.5-Coder (`0.5B`, `3B`, `7B`, `14B`, `32B`, `72B`), DeepSeek-R1-Distill-Qwen | ChatML (`<\|im_end\|>`, `<\|endoftext\|>`) |
| **`qwen3`** | Qwen3 (`0.6B`, `1.7B`, `4B`, `8B`, `14B`, `32B`, com `QK-Norm` e `head_dim` explícito) | ChatML + `/no_think` ou `--thinking` |
| **`llama`** | Llama 3 / 3.1 / 3.2 / 3.3 (`3B`, `8B`, `70B` — Dense SwiGLU + GQA, incl. fine-tunes ChatML como Hermes-3) | Llama 3 (`<\|eot_id\|>`, `<\|end_of_text\|>`) ou auto-ChatML |
| **`mistral`** | Mistral Dense (`Mistral-7B`, `Mistral-Nemo-12B`, `Mistral-Small-24B` — SwiGLU + GQA) | Mistral Instruct (`[INST] ... [/INST]`, `</s>`) ou auto-ChatML |
| **`qwen2moe`** | Qwen1.5-MoE-A2.7B *(via runtime `v2_triton` enquanto MoE não é portado para o `v3.x` nativo)* | ChatML (`<\|im_end\|>`, `<\|endoftext\|>`) |

**Requisitos estruturais verificados automaticamente** (via `check` ou antes de iniciar o `pack`):
- Bloco Transformer **RMSNorm + RoPE + GQA + SwiGLU** (`gate`, `up`, `down`);
- `embedding_length` (`dim`), `feed_forward_length` (`ffn_dim`) e `n_heads * head_dim` múltiplos de **`128`** (para os kernels `FWHT128` e `RVQ`);
- `n_heads` divisível por `n_kv` e `head_dim` (lido de `attention.key_length` ou da projeção Q) em `{32, 64, 128, 256}`.

---

## Perfis de Compressão (`--profile`)

> **Regra de ouro de entrada:** converta sempre a partir de um GGUF **`Q8_0`**, **`BF16`** ou **`FP16`**. Comprimir um GGUF já quantizado em `Q4_K_M` propaga ruído na rotação `FWHT128` e causa dupla perda de quantização.

| Nome (Flag CLI) | Atenção (`attn_*`) | FFN (`gate` / `up` / `down`) | `output.weight` | Calibração | `bpw` GPU* | Quando usar |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Standard (`p2`)** | `FP8` (E4M3) | `RVQ G=4, L=2` (`blk.0` em `L=3`) | `RVQ G=4, L=3` | ❌ | `~5,05` | **Padrão para `0.5B–7B/8B`** e `Llama`/`Mistral` pequenos: máxima velocidade e fidelidade sem KD. |
| **Compat (`p1`)** | `RVQ G=4, L=3` | `RVQ G=4, L=2` (`blk.0` em `L=3`) | `RVQ G=4, L=3` | ❌ | `~4,65` | Variante `G=4` pura sem `FP8` (útil em GPUs sem `FP8` nativo, ex.: RDNA3). |
| **Fast-12G (`p3a`)** | `RVQ G=4, L=3` | `RVQ G=8, L=3` | `RVQ G=8, L=3` | ❌ | `~3,80` | `G=8` uniforme em 3 estágios para conversão rápida sem calibração em `12 GB+`. |
| **Legacy (`p3b`)** | `RVQ G=4, L=3` | `RVQ G=8, L=2` | `RVQ G=8, L=2` | RMS (32 prompts) | `~2,98` | Alta compressão uniforme em `7B–14B` (`100%` `RULER 8K` no `Qwen2.5-14B`). |
| **Legacy+ (`p3b_plus`)** | `RVQ G=4, L=3` | `blk.0` em `G=8, L=4`; demais `G=8, L=2` | `RVQ G=8, L=4` | RMS (32 prompts) | `~3,05` | Igual ao `p3b`, reforçando `blk.0` e `lm_head` por apenas `+85 MB`. |
| **Precision (`p3c`)** *(padrão)* | `RVQ G=4, L=3` | `blk.0` `G=8, L=4`; `ffn_down` `L=3`; `gate/up` `L=2` | `RVQ G=8, L=4` | RMS (32 prompts) | `~3,30` | **Maior qualidade *zero-KD* para `14B`** em 8 GB (`1K–2K KV`) ou `32B` em 16 GB. |
| **Extended (`p3d`)** | `GPTQ G=8, L=3` | `blk.0` `G=8, L=3`; demais `G=8, L=2` (Cholesky) | `RVQ G=8, L=3` | Hessiana (`V11`) | **`~2,38`** | **Menor tamanho e maior contexto/velocidade em `14B`** (`4,40 GB`, **`32,2 tok/s`**, **`8K KV BF16`** em 8 GB). |
| **Compact (`p3d_plus`)** | `GPTQ G=8, L=3` | `blk.0` `L=3`; `ffn_down` `GPTQ L=3`; `gate/up` `L=2` | `RVQ G=8, L=3` | Hessiana (`V11`) | `~2,66` | **Equilíbrio entre `Extended` e `Precision`:** compensação Cholesky + proteção `L=3` na `ffn_down` (`~4,88 GB` em `14B`, `8K KV FP8`). |
| **Small-GPTQ (`v11_gptq`)** | `FP8` (E4M3) | `GPTQ-RVQ G=8, L=3` (Cholesky 128) | `FP8` | Hessiana (`V11`) | `~4,10` | **Obrigatório para `G=8` em modelos `<= 3B` (`dim <= 2048`)**, base ideal para `V12 KD`. |
| **MoE (`moe_asym`)** | `FP8` (E4M3) | `shexp` em `FP8`; *hot experts* `G=8, L=3`; *cold* `G=8, L=2` | `FP8` | Roteamento | `~2,65` | Exclusivo para modelos esparsos `qwen2moe` (`Qwen1.5-MoE-A2.7B`). |

- **`G=4` vs. `G=8` (`*bpw GPU` exclui `token_embd`, mantido em CPU pinned RAM):** cada estágio usa codebook de `256` centróides (`8 bits` por índice) + `rblk` (`BF16` por bloco de `128` = `0,125 bpw`). No `G=4` (`4` pesos/índice) cada estágio custa **`2 bpw`** (`L=2 ≈ 4,13 bpw`, `L=3 ≈ 6,13 bpw`); no `G=8` (`8` pesos/índice) cada estágio custa **`1 bpw`** (`L=2 ≈ 2,13 bpw`, `L=3 ≈ 3,13 bpw`, `L=4 ≈ 4,13 bpw`).

---

## Suíte Completa de Benchmarks & Testes Práticos

### RTX 5060 (8 GB VRAM / Windows 11 WDDM)

Relatórios brutos auditáveis disponíveis na pasta [`benchmarks/`](benchmarks/):

| Modelo / Perfil | Disco | Prefill (`512t`) | Decode (`M=1`, `v2_triton`) | Qualidade Validada (`HumanEval` / `GSM8K` / `RULER`) |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen3-14B p3c`** *(sem KD)* | `5.839 MB` | **`0,82s`** (`623,1 tok/s`) | **`24,65 tok/s`** (`2K KV FP8`) | **`78,05%`** `HumanEval-164 (Full)`, **`85,00%`** `GSM8K-100` |
| **`Qwen3-14B p3d_plus`** *(V11, sem KD)* | `4.815 MB` | **`0,56s`** (**`917,5 tok/s`**) | **`29,03 tok/s`** (`8K KV FP8`) | **`65,24%`** `HumanEval-164 (Full)`, **`77,00%`** `GSM8K-100`, **`100%`** `RULER 8K` |
| **`Qwen3-14B p3d`** *(V11, sem KD)* | **`4.401 MB`** | **`0,54s`** (**`943,5 tok/s`**) | **`31,71–32,29 tok/s`** *(**`44,1 tok/s`** na `v3.2.2` spec, `8K KV BF16`)* | **`65,85%`** `HumanEval-164 (Full)`, **`71,00%`** `GSM8K-100`, **`100%`** `RULER 8K` |
| **`Qwen2.5-14B p3b`** *(sem KD)* | `5.419 MB` | `1,26s` (`405 tok/s`, `Chunk512`) | **`23,59 tok/s`** (`1K`) / `7,72` (`8K`) | **`100,0%` (`12/12`)** no **`RULER 8K`** (`KV FP8`) |
| **`Qwen2.5-7B p2`** *(HPKIA)* | `4.338 MB` | **`0,77s`** (`664,1 tok/s`) | **`31,50 tok/s`** *(**`65,83 tok/s`** na `v3.0`, **`75,6 tok/s`** na `v3.2.2`)* | **`76,22%`** `HumanEval-164 (Full)`, **`87,00%`** `GSM8K-100`, **`100%`** `RULER 8K` |
| **`Qwen2.5-7B` (`Q4_K_M` Ollama)** *(baseline)* | `~4,7 GB` | — | `~60,66 tok/s` *(llama.cpp)* | **`82,32%`** `HumanEval-164 (Full)`, **`92,00%`** `GSM8K-100`, **`100%`** `RULER 8K` |
| **`Qwen2.5-3B p2`** *(HPKIA)* | `1.863 MB` | **`0,37s`** (**`1.382 tok/s`**) | **`65,18 tok/s`** *(**`129,97 tok/s`** na `v3.0`)* | **`59,76%`** `HumanEval-164 (Full)`, **`72,50%`** `GSM8K-200`, **`100%`** `RULER 8K & 16K` (`75%` em `32K`) |
| **`Qwen2.5-3B` (`Q4_K_M` Ollama)** *(baseline)* | `~1,9 GB` | — | `~109,58 tok/s` *(llama.cpp)* | **`65,24%`** `HumanEval-164 (Full)`, **`77,50%`** `GSM8K-200`, `83,33%` `RULER 8K` |
| **`Qwen1.5-MoE-A2.7B KD50`** (`dyn0`) | `5.590 MB` | — | **`71,73 tok/s`** (`76,91` `dyn04`) | **`46,67%`** `GSM8K-30`, **`35,00%`** `HumanEval-40` |
| **`Qwen2.5-3B v11_kd`** | `1.557 MB` | **`0,21s`** (`2.451 tok/s`) | **`61,67–77,53 tok/s`** (`BF16`) | **`88,10%`** `Top-1`, **`43,33%`** `GSM8K-30` |

### Modelos Maiores (`24B` / `32B`) Validados na NVIDIA L4 (24 GB VRAM / Linux)

Relatórios brutos em [`benchmarks/qwen3_32b_p3d_plus_l4.json`](benchmarks/qwen3_32b_p3d_plus_l4.json) e [`benchmarks/mistral_small_24b_p3c_l4.json`](benchmarks/mistral_small_24b_p3c_l4.json):

| Modelo / Perfil | Disco | Prefill (`512t`) | Decode (`M=1`, `v2_triton`) | Qualidade Validada (`HumanEval` / `GSM8K` / `RULER`) |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen3-32B p3d_plus`** *(V11, sem KD)* | `10.756 MB` | **`1,18s`** (`435,3 tok/s`, `Full`) | **`9,91 tok/s`** (`8K KV BF16`) | **`75,61%`** `HumanEval-164 (Full)`, **`78,00%`** `GSM8K-100`, **`100,0%` (`12/12`)** `RULER 8K` |
| **`Mistral-Small-24B p3c`** *(sem KD)* | `8.559 MB` | **`1,06s`** (`484,0 tok/s`, `Full`) | **`12,71 tok/s`** (`8K KV BF16`) | **`64,63%`** `HumanEval-164 (Full)`, **`79,00%`** `GSM8K-100`, **`100,0%` (`12/12`)** `RULER 8K` |

### Teste Prático de Geração Longa: Jogo da Cobrinha (HTML + CSS + JS)

Teste em contexto automático (`max_seq=auto`, `repetition_penalty=1.1`, RTX 5060 8 GB WDDM) solicitando um jogo Snake completo em único arquivo HTML (`<canvas>` + CSS + JS):

| Cartucho / Perfil | `max_seq` / `KV` | Decode (`tok/s`) | Tokens Gerados | Resultado |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen2.5-7B p2`** | `8192` / `BF16` | **`29,92`** | `1.036` | ✅ **Completo** (`<canvas>` + `<style>` + `<script>` + `</html>`) |
| **`Qwen3-14B p3d`** | `8192` / `BF16` | **`20,02`** | `672` | ✅ **Completo** (`<canvas>` + `<style>` + `<script>` + `</html>`) |
| **`Qwen2.5-3B p2`** | `8192` / `BF16` | **`55,68`** | `1.177` | ⚠️ **Parcial** (`<script>` + `</html>`, sem `<canvas>` — usou grid CSS) |
| **`Qwen3-14B p3d_plus`** | `256` / `FP8` | — | — | ❌ **Não coube no contexto `auto`** (`max_seq=256`, sobram só `176` tokens para gerar HTML+CSS+JS) |
| **`Qwen3-14B p3c`** | `256` / `FP8` | — | — | ❌ **Não coube no contexto `auto`** (`max_seq=256`, sobram só `176` tokens para gerar HTML+CSS+JS) |
| **`Qwen2.5-14B p3b`** | `256` / `FP8` | — | — | ❌ **Não coube no contexto `auto`** (`max_seq=256`, sobram só `184` tokens para gerar HTML+CSS+JS) |

> **Nota sobre `--max-seq auto` no Windows WDDM:** A função `negotiate_max_seq` em `dense_runtime.py` reduz o contexto em degraus (`8192 → 4096 → 2048 → 1024 → 512 → 256`) mantendo margem de segurança de `350 MB` para o driver WDDM. Nos benchmarks principais (GPU limpa), `p3d_plus` negociou `8192 / FP8` e `p3c` negociou `2048 / FP8`; já na bateria do Jogo da Cobrinha, aplicativos de interface/desktop no Windows ocupavam VRAM adicional, fazendo com que a folga após carregar os pesos de 14B (`4.815–5.839 MB`) descesse até `256 / FP8`.

### Testes Qualitativos via Chat CLI (Bateria de 6 Prompts)

| Cartucho / Perfil | Config (`max_seq` / `KV`) | Decode (`tok/s`) | 1. Código | 2. Matemática | 3. Sanidade | 4. JSON sem `"a"` | 5. Agulha | 6. Thinking |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B p2`** | `8192` / `BF16` | **`46,0 – 59,2`** | ✅ Exato | ✅ `10` e `8` | ✅ `zero` | ⚠️ Usou `"Terra"`/`"Marte"` | ⚠️ `14mm` / `NBR 35x52` | — |
| **`Hermes-3-Llama-3.2-3B p2`** *(de `Q8_0`)* | `8192` / `BF16` | **`57,7 – 58,7`** | ✅ Exato | ❌ Equação errada | ✅ Sem alucinar | ⚠️ Ordem / `"Terra"` | ⚠️ `14mm` / `NBR 35x52` | — |
| **`Hermes-3-Llama-3.2-3B p3c`** *(de `Q4_K_M`)* | `8192` / `BF16` | `76,2 – 78,9` | ❌ Dupla perda | ❌ Dupla perda | ❌ Desviou | ❌ Quebrado | ❌ Misturou linhas | — |
| **`Qwen2.5-7B p2`** | `8192` / `BF16` | **`29,5 – 30,1`** | ⚠️ `defaultdict` | ✅ `10` e `8` | ✅ `zero` | ⚠️ Usou `"Marte"` | ✅ `14mm` e `412` | — |
| **`Qwen2.5-14B p3b`** | `256` (`auto`) / `FP8` | `16,7 – 26,2` | ⚠️ Cortou `256`t | ⚠️ Cortou `256`t | ✅ `zero` | ❌ `"terraia"` | ⚠️ `14mm` / `NBR` | — |
| **`Qwen3-14B p3d`** *(sem KD)* | `8192` / `BF16` | **`29,2 – 31,1`** | ⚠️ Retornou `dict` | ✅ `10` e `8` | ✅ `zero` | ⚠️ 1 item (`Mercúrio`) | ✅ `14 mm` e `412` | ❌ Loop em inglês |
| **`Qwen3-14B p3c`** *(sem KD)* | `1024` / `FP8` | **`22,9 – 24,1`** | ✅ Exato | ✅ `10` e `8` | ✅ `zero` | ⚠️ Usou `"Terra"`/`"Marte"` | ✅ `14 mm` e `412` | ✅ OFF: `quarta` / ⚠️ ON: `1024`t |

---

## Toolchain (`v2_triton`): Instalação, CLI & Estrutura

Embora a inferência densa **`v3.x`** (`hpkia-worker-v3.exe`) já opere **100% em Go + CUDA nativo (sem Python e sem Triton)**, a toolchain **`engine.v2_triton`** continua sendo mantida neste repositório por ser responsável por:
1. **Conversão (`pack`) e Destilação (`distill` — `V11 GPTQ` / `V12 Codebook KD`):** pipeline de criação e calibração dos cartuchos `.hpkia` (localmente ou em GPU na nuvem).
2. **Suíte de Benchmark (`bench`):** avaliação padronizada (`speed`, `prefill`, `HumanEval`, `GSM8K`, `RULER-8K`) com saída JSON validada por schema.
3. **Fallback para MoE (`qwen2moe`):** execução de modelos esparsos enquanto o suporte MoE não é portado para o motor nativo `v3.x`.

### Matriz de Suporte de Hardware & SO (`v2_triton`)

| Plataforma / Arquitetura | GPU / Backend | Status na `v2_triton` | Observação |
| :--- | :--- | :---: | :--- |
| **Windows (`x86_64`)** | **NVIDIA CUDA** | ✅ **Suportado** | Requer **`triton-windows`**. Auto-ajusta `Full` vs. `Chunk512` ao teto WDDM (`~7,03 GB` em placas de 8 GB). |
| **Linux (`x86_64`)** | **NVIDIA CUDA** | ✅ **Suportado** | Máxima folga de VRAM (`+600–750 MB` vs. WDDM) em modo *headless/compute*. |
| **Linux (`x86_64`)** | **AMD ROCm** | ⚠️ **Experimental** | Use `--kv-dtype bf16` e perfis sem `FP8` (`p1`/`p3b`/`p3c`) em RDNA3 sem FP8 nativo. |
| **Windows (`x86_64`)** | **AMD GPU** | ❌ **Bloqueado na `v2_triton`** | Bloqueado no boot (`Triton/ROCm` sem paridade no Windows). |
| **`ARM` (`arm64` / `aarch64`)** | Apple Silicon / Snapdragon / ARM64 | ❌ **Fora da `v2_triton`** | Bloqueado por padrão por exigir stack `x86_64` + CUDA/ROCm. |

### Instalação e Dependências (`v2_triton`)

> **Importante:** Instale primeiro o **PyTorch com suporte a GPU** (o `pip install torch` padrão do PyPI pode instalar versão somente CPU) e, no Windows, instale **`triton-windows`** em vez de `triton`.

#### 1. Windows (`x86_64` + NVIDIA CUDA)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# PyTorch CUDA (ajuste cu128/cu126 conforme seu driver: https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Triton para Windows: https://github.com/woct0rdho/triton-windows
pip install -U triton-windows

# Demais dependências (+ [bench] opcional se quiser rodar HumanEval/GSM8K via datasets)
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
# Pré-requisito ROCm: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/rocm6.3
pip install -U "triton>=3.0"
pip install -e ".[bench]"
```

### Uso Rápido (`v2_triton`)

```powershell
# 0. Verificar sistema (CPU, RAM, GPU, política CUDA/ROCm e dependências) e compatibilidade do modelo
python -m engine.v2_triton doctor
python -m engine.v2_triton check modelo_q8_0.gguf

# 1. Converter GGUF (ou hf://org/repo/model.gguf ou ollama://qwen2.5:14b) para .hpkia
#    Use --profile p3c (máxima qualidade zero-KD) ou --profile p3d / p3d_plus (máximo contexto/velocidade em 8 GB)
python -m engine.v2_triton pack modelo_q8_0.gguf --out qwen3_14b_p3c.hpkia --profile p3c

# 2. (Opcional) Destilar codebooks in-GPU (V12 KD com --train-from automático e professor FP16 em streaming)
python -m engine.v2_triton distill qwen3_14b_p3c.hpkia --teacher modelo_q8_0.gguf --out qwen3_14b_p3c_kd50.hpkia --steps 50

# 3. Gerar relatório JSON oficial de benchmark (speed,prefill,humaneval,gsm8k,ruler8k,all)
python -m engine.v2_triton bench qwen3_14b_p3c.hpkia --tests speed,prefill,humaneval,gsm8k --out benchmarks/report.json

# 4. Conversar em streaming no terminal (referência / fallback MoE; passe --keep-history para multi-turno)
python -m engine.v2_triton chat qwen3_14b_p3c.hpkia --max-seq auto --temperature 0.0

# 5. Inspecionar cabeçalho binário (CPU-only) ou migrar MoE legado pickle -> binário puro
python -m engine.v2_triton inspect qwen3_14b_p3c.hpkia
python -m engine.v2_triton repack-moe legado_moe.hpkia --out moe_bin.hpkia --gguf modelo_moe.gguf
```

### Estrutura do Repositório

```text
HPKIA/
├── engine/
│   └── v2_triton/
│       ├── __init__.py
│       ├── __main__.py        # CLI: doctor | check | pack | distill | chat | bench | inspect | repack-moe
│       ├── env_check.py       # Probe CPU/RAM/GPU/SO, deps e bloqueio Windows+AMD / ARM
│       ├── contracts.py       # Dataclasses, validador JSON Schema Draft-2020-12 e ABCs internas
│       ├── format.py          # Container binário HPKIA (mmap, zero pickle), GGUF e BPE
│       ├── kernels.py         # Kernels Triton autocontidos (Dense + MoE)
│       ├── converter.py       # Validador check + conversor local / hf:// / ollama:// (p1..p3c, moe_asym)
│       ├── distiller.py       # Perfis p3d/p3d_plus/v11_gptq (Cholesky) e V12 Codebook KD (--train-from auto)
│       ├── dense_runtime.py   # DenseRuntime (Qwen2.5 / Qwen3 / Llama / Mistral, Full/Chunk512)
│       ├── moe_runtime.py     # MoERuntime (binário puro, dyn0 pós-KD automático)
│       ├── chat_cli.py        # REPL interativo ChatML/Llama/Mistral em streaming
│       └── bench_json.py      # Suíte speed/prefill/humaneval/gsm8k/ruler8k -> JSON validado
├── hpkia-v2.1-node/           # Control Plane Go (hpkia.exe: catálogo SQLite, gateway LAN OpenAI/Ollama, CLI)
├── hpkia-v3-native/           # Worker nativo Go + CUDA Driver API (hpkia-worker-v3.exe: v3.0 -> v3.2.2)
│   ├── include/hpkia/         #   compat_gpu.cuh e headers
│   ├── src/kernels/           #   Kernels CUDA (.cu) embutidos via //go:embed
│   └── native_driver/         #   Driver Go zero-CGO Windows / dlopen Linux + suíte TDD
├── benchmarks/                # Relatórios JSON públicos validados contra o schema v2.0
├── specs/                     # Schemas JSON oficiais (hpkia_v2_format & hpkia_v2_bench)
├── tests/                     # 55 testes TDD e mocks sintéticos (mock_gguf, mock_cuda, mock_runtime)
└── docs/
    ├── ARCHITECTURE.md        # Especificação .hpkia, matemática FWHT128 + RVQ/GPTQ, kernels e motor nativo v3.x
    └── SCALING_GUIDE.md       # Regras operacionais, dimensionamento de VRAM (8/12/16/24 GB), perfis e ablações
```

### Testes TDD

Suíte com **55 testes unitários e de integração** cobrindo formato binário, schemas JSON, dequantizadores, conversor, destilador, runtimes, Chat CLI, benchmarks e QA de borda:

```powershell
python -m unittest discover -s tests -t . -v
```

---

## Documentação Técnica, Histórico de Versões, Contato & Licença

1. **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Especificação do container binário `.hpkia`, matemática `FWHT128` + `RVQ` + `V11 GPTQ-RVQ` + `V12 Codebook KD`, kernels Triton `Multi-row` (`v2_triton`) e runtime nativo Go/CUDA (`v3.0` → `v3.2.2`).
2. **[`docs/SCALING_GUIDE.md`](docs/SCALING_GUIDE.md)** — Regras de ouro operacionais, fórmulas de dimensionamento de VRAM, recomendações por faixa de hardware (`8/12/16/24 GB`) e resumo de ablações descartadas.
3. **Histórico de Versões (`v2.0` → `v2.1` → `v3.0` → `v3.2.2`):**
   - **`v2.0`:** Container `.hpkia` binário puro (zero `pickle`), CLI `engine.v2_triton` (`doctor`, `check`, `pack`, `distill`, `bench`, `chat`, `inspect`, `repack-moe`), `V11 GPTQ-RVQ` e `V12 Codebook KD`.
   - **`v2.1`:** Control Plane Go (`hpkia.exe`) com catálogo SQLite e gateway LAN OpenAI (`/v1/*`) + Ollama (`/api/*`).
   - **`v3.0`:** Worker nativo em Go + CUDA Driver API (`hpkia-worker-v3.exe`: zero Python, zero Triton, zero CGO no Windows; `dlopen` no Linux), empacotamento `24-bit` nativo, `CUDAGraph` (`M=1`), PTX FP8 (`SM >= 8.9`) e prefill adaptativo `cuBLAS` `BF16` (`129,97 tok/s` no `Qwen2.5-3B p2`, `65,83 tok/s` no `Qwen2.5-7B p2`).
   - **`v3.2.2` *(Atual)*:** Kernels *small-batch* fundidos (`S = 2..8`), `smallGraphExec` CUDA Graph para verificação especulativa e `lm_head` + `argmax` em lote (`74,3–75,6 tok/s` no `Qwen2.5-7B p2`, `44,1 tok/s` no `Qwen3-14B p3d` na RTX 5060).

### Contato

- **E-mail:** [contato.hyperpack@gmail.com](mailto:contato.hyperpack@gmail.com)

### Licença

Distribuído sob licença **Apache 2.0**. Veja [`LICENSE`](LICENSE) e [`NOTICE`](NOTICE).
