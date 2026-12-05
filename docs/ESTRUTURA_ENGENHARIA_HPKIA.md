# Estrutura de Engenharia — HPKIA (`.hpkia`)

Este documento consolida a engenharia oficial do ecossistema **HPKIA** sob licença **Apache 2.0**: o padrão binário aberto **`.hpkia`**, a separação entre **Inferência Nativa (`v3.0`)** e **Toolchain de Referência (`v2_triton`)**, os requisitos mensuráveis, contratos internos, schemas JSON e fluxos principais.

---

## 1. História Inicial (*User Story*)

> **Como** desenvolvedor, pesquisador ou usuário final com GPU de **8 GB a 24 GB VRAM** (ex.: NVIDIA RTX 5060 sob Windows WDDM ou NVIDIA L4 / RTX 4090 sob Linux),  
> **quero** converter modelos GGUF (`Q8_0`, `BF16`, `FP16`) para o formato binário aberto `.hpkia`, opcionalmente refiná-los com `V11 GPTQ-RVQ` e `V12 Codebook KD`, validá-los com benchmarks determinísticos em JSON e executá-los 100% residentes em VRAM sem *offload* lento pela PCIe,  
> **para** rodar modelos de **`0.5B` a `32B`** (`Qwen2.5`, `Qwen3`, `Llama`, `Mistral`, `Qwen1.5-MoE`) em alta velocidade com inferência densa nativa sem dependências Python/Triton no cliente final (`hpkia.exe` + `hpkia-worker-v3.exe`) e compatibilidade total de cartuchos.

---

## 2. Arquitetura em Duas Camadas (Contrato Binário Único)

Todo o ecossistema lê e grava **exatamente o mesmo container `.hpkia`** (magic `b"HPKIA"` + `header_len` `uint64` LE + JSON `{"meta", "index"}` + payload binário contínuo `mmap`-friendly, **zero `pickle`**):

| Camada | Stack / Binários | Responsabilidade |
| :--- | :--- | :--- |
| **Inferência Nativa (`v3.0`)** *(repositório/distribuição de runtime)* | **`hpkia.exe` + `hpkia-worker-v3.exe`** (`Go` + `CUDA` nativo: `nvcuda.dll` + `nvrtc` + `cublas`) | Execução de modelos densos no usuário final (**zero Python, zero Triton**), `24-bit` nativo, `CUDAGraph`, PTX FP8 `SM >= 8.9`, catálogo SQLite WAL e Gateway OpenAI/Ollama LAN. |
| **Toolchain & Referência (`v2_triton`)** *(este repositório)* | **`engine.v2_triton`** (`Python 3.12+` + `PyTorch` + `Triton`) | Validação (`check`, `doctor`, `inspect`), conversão (`pack`), destilação (`distill`: `V11 GPTQ` + `V12 KD`), suíte de benchmark (`bench`) e runtime de fallback para **MoE (`qwen2moe`)**. |

---

## 3. Requisitos Funcionais e Não Funcionais

### 3.1. Requisitos Funcionais (RF)

| Código | Descrição | Módulo / Comando |
| :--- | :--- | :--- |
| **RF-01** | **Validação e Diagnóstico:** Verificar SO, arquitetura, GPU, VRAM, política CUDA/ROCm e compatibilidade estrutural de GGUFs (`dim`, `ffn_dim`, `n_heads * head_dim` múltiplos de `128`). | `env_check.py`, `converter.py` (`doctor`, `check`) |
| **RF-02** | **Conversão Assimétrica (`pack`):** Converter `.gguf` local, `hf://` ou `ollama://` para `.hpkia` puro nos perfis `p1`, `p2`, `p3a`, `p3b`, `p3b_plus`, `p3c`, `p3d`, `p3d_plus`, `v11_gptq` e `moe_asym`, suportando `qwen2`, `qwen3` (`QK-Norm`), `llama`, `mistral` e `qwen2moe`. | `converter.py`, `distiller.py`, `format.py` |
| **RF-03** | **Destilação In-GPU (`distill`):** Refinar cartuchos com `V11 GPTQ-RVQ` (Cholesky em blocos de `128`) e `V12 Codebook KD` (`KL-Div` nos centróides com `--train-from auto` e cache de referência do professor em `FP16`). | `distiller.py` |
| **RF-04** | **Runtime *Hardware-Aware* (`chat`):** Medir `CUDA free` pós-pesos + KV-Cache, negociar `max_seq` / `kv_dtype` (`BF16`/`FP8`), selecionar **`Full` (`>= 400 MB`)** ou **`Chunk512` (`< 400 MB`)** e aplicar **`dyn0`** pós-KD em MoE. | `dense_runtime.py`, `moe_runtime.py`, `chat_cli.py` |
| **RF-05** | **Benchmark Auditável (`bench`):** Executar `speed`, `prefill`, `humaneval`, `gsm8k` e `ruler8k`, emitindo JSON determinístico validado contra schema oficial. | `bench_json.py`, `contracts.py` |
| **RF-06** | **Migração e Inspeção (`inspect`, `repack-moe`):** Validar cabeçalhos `.hpkia` em CPU-only e migrar cartuchos MoE legados para formato binário puro (zero `pickle`). | `format.py`, `converter.py` |

### 3.2. Requisitos Não Funcionais (RNF)

- **RNF-01 (Zero Pickle & `mmap`-friendly):** 100% dos cartuchos (Dense e MoE) usam layout binário puro validado contra [`specs/hpkia_v2_format.schema.json`](../specs/hpkia_v2_format.schema.json).
- **RNF-02 (Equivalência Numérica):** Prefill `Chunk512` mantém `CosSim >= 0,9998` frente ao `Full`; kernel `Multi-row` `M=1` mantém `CosSim = 1,000000`.
- **RNF-03 (Residência em 8 GB WDDM):** Respeitar margem de segurança WDDM (`~350 MB` sobre teto útil de `~7.031 MB` em placas de 8 GB), acomodando `14B p3d` em `8K KV BF16` (`4,40 GB`) e `14B p3c` em `2K KV FP8` (`5,84 GB`).
- **RNF-04 (Portabilidade & Segurança):** Política explícita em `env_check.py` (NVIDIA CUDA Windows/Linux; AMD ROCm experimental no Linux; bloqueio de `Windows + AMD` e `ARM64` na stack Triton); execução isolada de código HumanEval em diretório temporário.

---

## 4. Critérios de Aceite

1. **`pack` + Schema:** `python -m engine.v2_triton pack ...` gera `.hpkia` válido segundo [`specs/hpkia_v2_format.schema.json`](../specs/hpkia_v2_format.schema.json).
2. **`bench` + Schema:** `python -m engine.v2_triton bench ... --out report.json` produz JSON válido segundo [`specs/hpkia_v2_bench.schema.json`](../specs/hpkia_v2_bench.schema.json).
3. **Política de Prefill:** Com `CUDA free >= 400 MB`, seleciona `Full`; com `< 400 MB`, seleciona `Chunk512` sem OOM e com `CosSim >= 0,9998`.
4. **Suíte TDD:** `python -m unittest discover -s tests -t . -v` aprova os **55 testes** cobrindo formato, schemas, kernels, conversão, destilação, runtimes, CLI e casos de borda.

---

## 5. Estrutura de Diretórios (`HPKIA/`)

```text
HPKIA/
├── engine/
│   └── v2_triton/
│       ├── __init__.py
│       ├── __main__.py        # CLI: pack | distill | chat | bench | inspect | repack-moe | doctor | check
│       ├── env_check.py       # Sondagem CPU/RAM/GPU/SO e política CUDA/ROCm
│       ├── contracts.py       # Dataclasses, validador JSON Schema Draft-2020-12 e ABCs
│       ├── format.py          # Leitor/escritor binário HPKIA (mmap, zero pickle), parser GGUF e BPE
│       ├── kernels.py         # Kernels Triton autocontidos (FWHT128, RVQ G4/G8, FP8, MoE)
│       ├── converter.py       # Validador check + conversor local / hf:// / ollama:// + repack-moe
│       ├── distiller.py       # V11 GPTQ-RVQ (Cholesky) e V12 Codebook KD (--train-from auto)
│       ├── dense_runtime.py   # DenseRuntime (Qwen2 / Qwen3 / Llama / Mistral, Full/Chunk512, CUDAGraph)
│       ├── moe_runtime.py     # MoERuntime (binário puro, dyn0 pós-KD automático)
│       ├── chat_cli.py        # REPL streaming (ChatML / Llama 3 / Mistral)
│       └── bench_json.py      # Suíte speed/prefill/humaneval/gsm8k/ruler8k -> JSON validado
├── benchmarks/                # Relatórios JSON públicos validados contra o schema v2.0
├── docs/                      # Documentação essencial de engenharia, arquitetura e escala
├── notebooks/                 # Notebooks Colab (ex.: V12 Codebook KD em L4 24 GB)
├── specs/                     # Schemas JSON oficiais (hpkia_v2_format & hpkia_v2_bench)
└── tests/                     # 55 testes unitários/integração e mocks (mock_cuda, mock_gguf, mock_runtime)
```

---

## 6. Persistência, Schemas e Contratos Internos

### 6.1. Persistência (Sem Banco de Dados na Toolchain)
A toolchain `v2_triton` é *stateless* e persiste apenas arquivos:
1. **Cartuchos `.hpkia`:** Magic `b"HPKIA"` (5B) + `header_len` (`uint64` LE, 8B) + JSON `{"meta", "index"}` + payload binário contínuo.
2. **Relatórios `benchmarks/*.json`:** Métricas estruturadas em `hardware`, `cartridge`, `prefill`, `decode`, `quality`, `schema_version` e `timestamp_utc`.

*(A camada de catálogo persistente SQLite WAL + Gateway LAN HTTP vive no módulo Go separado `v2.1`/`v3.0`, consumindo os mesmos arquivos `.hpkia`.)*

### 6.2. Contratos Internos (`engine/v2_triton/contracts.py`)
- **`BaseCartridgeRuntime`:** `load(hpkia_path, max_seq, kv_fp8, prefill_mode)`, `generate_stream(prompt, max_tokens, temperature, top_p, stop_strs) -> Iterator[str]`, `stats() -> dict`, `close()`.
- **`OptimizerStage`:** `run(src_path, out_path, **kwargs) -> dict` (implementado por `converter` e `distiller`).
- **`BenchmarkSuite`:** `run(runtime, tests) -> dict` (validado via `validate_against_schema`).

---

## 7. Fluxo Principal (`Check -> Pack -> Distill -> Bench -> Inferência`)

1. **Verificar (`check`):** `converter.py` valida arquitetura, tensores e alinhamento `128` do GGUF (`Q8_0`/`BF16`/`FP16`).
2. **Converter (`pack`):** Aplica calibração RMS / Hessiana `V11`, rotação `FWHT128`, quantização assimétrica (`RVQ G=4/G=8` / `FP8`) e grava o container `.hpkia`.
3. **Destilar (`distill`, opcional):** `distiller.py` refina os codebooks via `V12 KD` (`KL-Div`) mantendo `token_embd` e professor em streaming sem estourar VRAM.
4. **Homologar (`bench`):** `bench_json.py` mede prefill, decode e acurácia (`HumanEval`, `GSM8K`, `RULER-8K`), gravando JSON validado em `benchmarks/`.
5. **Executar em Produção:**
   - **Modelos Densos:** carregados diretamente pelo runtime nativo **`v3.0`** (`hpkia.exe` + `hpkia-worker-v3.exe`, sem Python/Triton).
   - **Modelos MoE (`qwen2moe`) / Debug:** executados via `python -m engine.v2_triton chat <arquivo.hpkia>`.
