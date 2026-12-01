# HPKIA v2.0 — Núcleo Aberto Enxuto (Python / Triton, Apache 2.0)

Versão oficial **`v2.0`** do motor **`.hpkia`**: conversor assimétrico (`FWHT128` + `RVQ`), destilador in-GPU (`V11 GPTQ-RVQ` + `V12 Codebook KD`), runtime *hardware-aware* (`KV BF16/FP8` automático, `Full` vs. `Chunk512` e `dyn0` pós-KD no MoE), diagnóstico de ambiente (`doctor`), Chat CLI interativo em streaming e suíte de benchmark com saída JSON validada por schema.

---

## Matriz de Suporte de Hardware & SO

| Plataforma / Arquitetura | GPU / Backend | Status na `v2.0` | Observação |
| :--- | :--- | :---: | :--- |
| **Windows (`x86_64`)** | **NVIDIA CUDA** | ✅ **Suportado** | Requer **`triton-windows`**. Auto-ajusta `Full` vs. `Chunk512` ao teto WDDM. |
| **Linux (`x86_64`)** | **NVIDIA CUDA** | ✅ **Suportado** | Máxima folga de VRAM em modo *headless/compute*. |
| **Linux (`x86_64`)** | **AMD ROCm** | ⚠️ **Experimental** | Use `--kv-dtype bf16` e perfis densos (`p3b`/`p3c`) em RDNA3 sem FP8 nativo. |
| **Windows (`x86_64`)** | **AMD GPU** | ❌ **Bloqueado** | Bloqueado no boot (`Triton/ROCm` não possui paridade no Windows). |
| **`ARM` (`arm64` / `aarch64`)** | Apple Silicon / Snapdragon / ARM64 | ❌ **Fora da `v2.0`** | Bloqueado por padrão por exigir stack `x86_64` + CUDA/ROCm. |

---

## Modelos e Arquiteturas Suportadas (Validação Automática)

O conversor e o runtime lêem dimensões (`dim`, `ffn_dim`, `block_count`, `n_heads`, `n_kv`, `head_dim`, `eps`, `rope_base`, `QK-Norm` e `biases` opcionais) dinamicamente do GGUF/cabeçalho `.hpkia`, permitindo converter qualquer tamanho compatível das famílias abaixo:

| Arquitetura (`general.architecture`) | Exemplos | Template de Chat / EOS |
| :--- | :--- | :--- |
| **`qwen2`** | Qwen2.5 (`0.5B`, `3B`, `7B`, `14B`, `32B`...) | ChatML (`<\|im_end\|>`, `<\|endoftext\|>`) |
| **`qwen3`** | Qwen3 (`0.6B`, `1.7B`, `4B`, `8B`, `14B`, `32B`..., com `QK-Norm` e `head_dim` explícito) | ChatML + `/no_think` ou `--thinking` |
| **`llama`** | Llama 3 / 3.1 / 3.2 (Dense SwiGLU + GQA) | Llama 3 (`<\|eot_id\|>`, `<\|end_of_text\|>`) |
| **`mistral`** | Mistral Dense (SwiGLU + GQA) | Mistral Instruct (`[INST] ... [/INST]`, `</s>`) |
| **`qwen2moe`** | Qwen1.5-MoE-A2.7B *(única família MoE na `v2.0`; `mixtral`/`qwen3moe` no próximo ciclo)* | ChatML (`<\|im_end\|>`, `<\|endoftext\|>`) |

**Requisitos estruturais verificados automaticamente** (via `check` ou antes de iniciar o `pack`):
- Bloco Transformer **RMSNorm + RoPE + GQA + SwiGLU** (`gate`, `up`, `down`);
- `embedding_length` (`dim`), `feed_forward_length` (`ffn_dim`) e `n_heads * head_dim` múltiplos de **`128`** (para os kernels `FWHT128` e `RVQ`);
- `n_heads` divisível por `n_kv` e `head_dim` (lido de `attention.key_length` ou da projeção Q) em `{32, 64, 128, 256}`.

Antes de converter qualquer variação nova, você pode testar a compatibilidade sem comprimir:
```powershell
python -m engine.v2_triton check modelo.gguf
```

---

## Perfis de Compressão (`--profile`)

> **Regra prática de entrada:** converta sempre a partir de um GGUF **`Q8_0`**, **`BF16`** ou **`FP16`**. Comprimir um GGUF já `Q4_K_M` gera dupla perda de quantização.

| Perfil | Atenção (`attn_*`) | FFN (`gate` / `up` / `down`) | `output.weight` | Calibração RMS | Quando usar |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`p2`** | `FP8` (E4M3) | `RVQ G=4, L=2` (`blk.0` em `L=3`) | `RVQ G=4, L=3` | ❌ | Modelos `0.5B–3B` e `Llama`: máxima velocidade e estabilidade sem calibração/KD. |
| **`p1`** | `RVQ G=4, L=3` | `RVQ G=4, L=2` (`blk.0` em `L=3`) | `RVQ G=4, L=3` | ❌ | Variante `G=4` pura (sem `FP8` nos pesos de atenção). |
| **`p3a`** | `RVQ G=4, L=3` | `RVQ G=8, L=3` | `RVQ G=8, L=3` | ❌ | `G=8` uniforme em 3 estágios sem etapa de calibração. |
| **`p3b`** | `RVQ G=4, L=3` | `RVQ G=8, L=2` | `RVQ G=8, L=2` | ✅ (32 prompts) | Máxima compressão em `7B–14B` (menor tamanho em disco/VRAM). |
| **`p3b_plus`** | `RVQ G=4, L=3` | `blk.0` em `G=8, L=4`; demais `G=8, L=2` | `RVQ G=8, L=4` | ✅ (32 prompts) | Igual ao `p3b`, reforçando camada 0 e `lm_head`. |
| **`p3c`** *(padrão)* | `RVQ G=4, L=3` | `blk.0` `G=8, L=4`; `ffn_down` `L=3`; `gate/up` `L=2` | `RVQ G=8, L=4` | ✅ (32 prompts) | Melhor equilíbrio qualidade/VRAM para `14B` em 8 GB (`Qwen3-14B`). |
| **`p3d`** | `GPTQ G=8, L=3` | `blk.0` `G=8, L=3`; demais `G=8, L=2` (Cholesky) | `RVQ G=8, L=3` | Hessiana | Compactação máxima em `14B` (`~4,40 GB`), liberando `8K KV BF16` em 8 GB WDDM (`32,3 tok/s`). |
| **`v11_gptq`** | `FP8` / GPTQ-RVQ | `GPTQ-RVQ G=8, L=3` (Cholesky 128) | `RVQ` | Hessiana | Compensação GPTQ para modelos pequenos (`<= 3B`), base para `V12 KD`. |
| **`moe_asym`** | `FP8` | `shexp` em `FP8`; *hot experts* `G=8, L=3`; *cold* `G=8, L=2` | `FP8` | ❌ | Exclusivo para `qwen2moe` (`Qwen1.5-MoE-A2.7B`). |

- **`G=4` vs. `G=8`:** cada estágio usa codebook de 256 centróides (8 bits por índice) + `rblk` (BF16 por bloco de 128). No `G=4` (4 pesos por índice) cada estágio custa **`2 bpw`** (`L=2` ≈ **`4,25 bpw`**, `L=3` ≈ **`6,125 bpw`**); no `G=8` (8 pesos por índice) cada estágio custa **`1 bpw`** (`L=2` ≈ **`2,125 bpw`**, `L=3` ≈ **`3,125 bpw`**), alcançando maior taxa de compressão.

---

## Instalação e Dependências

> **Importante:** Instale primeiro o **PyTorch com suporte a GPU** (o `pip install torch` padrão do PyPI pode instalar versão somente CPU) e, no Windows, instale **`triton-windows`** em vez de `triton`.

### 1. Windows (`x86_64` + NVIDIA CUDA)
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

### 2. Linux (`x86_64` + NVIDIA CUDA)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -U "triton>=3.0"
pip install -e ".[bench]"
```

### 3. Linux (`x86_64` + AMD ROCm — Experimental)
```bash
# Pré-requisito ROCm: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/rocm6.3
pip install -U "triton>=3.0"
pip install -e ".[bench]"
```

**Links úteis das dependências:**
- PyTorch (seletor oficial CUDA/ROCm): https://pytorch.org/get-started/locally/
- Triton Windows: https://github.com/woct0rdho/triton-windows
- Triton Linux (oficial): https://github.com/triton-lang/triton
- AMD ROCm Linux: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/

---

## Estrutura

```text
main v2/
├── engine/
│   └── v2_triton/
│       ├── __init__.py
│       ├── __main__.py        # CLI: doctor | check | pack | distill | chat | bench | inspect | repack-moe
│       ├── env_check.py       # Probe CPU/RAM/GPU/SO, deps e bloqueio Windows+AMD / ARM
│       ├── contracts.py       # Dataclasses, validador JSON Schema e ABCs internas
│       ├── format.py          # Container binário HPKIA (mmap, zero pickle), GGUF e BPE
│       ├── kernels.py         # Kernels Triton autocontidos (Dense + MoE)
│       ├── converter.py       # Validador check + conversor local / hf:// / ollama:// (p1..p3c, moe_asym)
│       ├── distiller.py       # V11 GPTQ-RVQ e V12 Codebook KD (--train-from automático)
│       ├── dense_runtime.py   # DenseRuntime (Qwen2.5 / Qwen3 / Llama / Mistral, Full/Chunk512)
│       ├── moe_runtime.py     # MoERuntime (binário puro, dyn0 pós-KD automático)
│       ├── chat_cli.py        # REPL interativo ChatML em streaming
│       └── bench_json.py      # Suíte speed/prefill/humaneval/gsm8k/ruler8k -> JSON
├── benchmarks/                # Relatórios JSON gerados
├── specs/                     # Schemas JSON oficiais (format & bench)
├── tests/                     # Suíte TDD e mocks (mock_gguf, mock_cuda, mock_runtime)
└── docs/                      # Documentação técnica e arquitetura
```

---

## Uso Rápido

```powershell
# 0. Verificar sistema (CPU, RAM, GPU, política CUDA/ROCm e dependências) e compatibilidade do modelo
python -m engine.v2_triton doctor
python -m engine.v2_triton check modelo.gguf

# 1. Converter GGUF (ou hf://org/repo/model.gguf ou ollama://qwen2.5:14b) para .hpkia v2.0
python -m engine.v2_triton pack modelo.gguf --out qwen3_14b_p3c.hpkia --profile p3c

# 2. (Opcional) Destilar codebooks in-GPU (V12 KD com --train-from automático)
python -m engine.v2_triton distill qwen3_14b_p3c.hpkia --teacher modelo.gguf --out qwen3_14b_p3c_kd50.hpkia --steps 50

# 3. Conversar em streaming no terminal (interação única com "Cache limpo." e --repetition-penalty 1.1 por padrão; passe --keep-history para multi-turno)
python -m engine.v2_triton chat qwen3_14b_p3c.hpkia --max-seq auto --temperature 0.0

# 4. Gerar relatório JSON oficial de benchmark (ou --tests speed,prefill,ruler8k)
python -m engine.v2_triton bench qwen3_14b_p3c.hpkia --tests speed,prefill,humaneval,gsm8k --out benchmarks/report.json

# 5. Inspecionar cabeçalho binário (CPU-only) ou migrar MoE legado pickle -> binário puro
python -m engine.v2_triton inspect qwen3_14b_p3c.hpkia
python -m engine.v2_triton repack-moe legado_moe.hpkia --out moe_bin.hpkia --gguf modelo_moe.gguf
```

---

## Resultados Validados na RTX 5060 (8 GB VRAM / Windows WDDM)

| Modelo / Perfil | Disco | Prefill (`512t`) | Decode (`M=1`) | Qualidade Validada |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen3-14B p3c`** *(sem KD)* | `5.839 MB` | **`0,82s–1,18s`** (`433–623 tok/s`) | **`17,28–24,05 tok/s`** (`1K–2K KV`) | **`87,50%`** `HumanEval-40`, **`76,67%`** `GSM8K-30` |
| **`Qwen3-14B p3d`** *(sem KD)* | **`4.401 MB`** | **`0,55s`** (`930,7 tok/s`) | **`32,29 tok/s`** (`2K KV BF16`) | **`85,00%`** `HumanEval-20`, **`53,33%`** `GSM8K-15` |
| **`Qwen2.5-14B p3b`** | `5.419 MB` | `1,26s` (`405 tok/s`, `Chunk512`) | **`23,59 tok/s`** (`Solo`) | **`100,0%` (`12/12`)** no **`RULER 8K`** |
| **`Qwen1.5-MoE-A2.7B KD50`** (`dyn0`) | `5.590 MB` | — | **`71,73 tok/s`** (`76,91` `dyn04`) | **`46,67%`** `GSM8K-30`, **`35,00%`** `HumanEval-40` |
| **`Qwen2.5-3B v11_kd`** | `1.557 MB` | **`0,21s`** (`2.451 tok/s`) | **`61,67–77,53 tok/s`** (`BF16`) | **`88,10%`** `Top-1`, **`43,33%`** `GSM8K-30` |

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

> Mais detalhes técnicos em [`RELATORIO_FASES_HPKIA_V2.md`](RELATORIO_FASES_HPKIA_V2.md), [`docs/HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md`](docs/HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md) e [`docs/ESTRUTURA_ENGENHARIA_HPKIA_V2.md`](docs/ESTRUTURA_ENGENHARIA_HPKIA_V2.md).

---

## Testes TDD

```powershell
python -m unittest discover -s tests -t . -v
```

---

## Modelos Pré-Comprimidos de Referência (Hugging Face Hub)

Cartuchos **`.hpkia v2.0`** prontos para download e execução direta:

| Modelo / Perfil | Tamanho | Repositório Hugging Face | Comando rápido (`hf download`) |
| :--- | :---: | :--- | :--- |
| **`Qwen3-14B p3c`** | `5.839 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen3-14B-p3c | `hf download Thi2011/HPKIA-Qwen3-14B-p3c qwen3_14b_p3c.hpkia --local-dir .` |
| **`Qwen3-14B p3d`** *(V11 GPTQ)* | `4.401 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen3-14B-p3d | `hf download Thi2011/HPKIA-Qwen3-14B-p3d qwen3_14b_p3d.hpkia --local-dir .` |
| **`Qwen2.5-14B p3b`** | `5.419 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-14B-p3b | `hf download Thi2011/HPKIA-Qwen2.5-14B-p3b qwen25_14b_p3b.hpkia --local-dir .` |
| **`Qwen2.5-7B p2`** | `4.338 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-7B-p2 | `hf download Thi2011/HPKIA-Qwen2.5-7B-p2 qwen25_7b_p2.hpkia --local-dir .` |
| **`Qwen2.5-3B p2`** | `1.863 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-3B-p2 | `hf download Thi2011/HPKIA-Qwen2.5-3B-p2 qwen25_3b_p2.hpkia --local-dir .` |
| **`Hermes-3-Llama-3.2-3B p2`** | `2.140 MB` | https://huggingface.co/Thi2011/HPKIA-Hermes-3-Llama-3.2-3B-p2 | `hf download Thi2011/HPKIA-Hermes-3-Llama-3.2-3B-p2 hermes3_llama32_3b_p2.hpkia --local-dir .` |
| **`Qwen2.5-0.5B p2 + KD14B`** | `345 MB` | https://huggingface.co/Thi2011/HPKIA-Qwen2.5-0.5B-p2-kd14b | `hf download Thi2011/HPKIA-Qwen2.5-0.5B-p2-kd14b qwen25_05b_p2_kd14b.hpkia --local-dir .` |

---

## Licença

Distribuído sob licença **Apache 2.0**. Veja [`LICENSE`](LICENSE) e [`NOTICE`](NOTICE).
