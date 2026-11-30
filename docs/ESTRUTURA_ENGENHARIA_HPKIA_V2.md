# Estrutura de Engenharia — `.hpkia v2.0` (Núcleo Aberto Enxuto)

Este documento especifica a engenharia da **versão `v2.0` (Referência Aberta sob Apache 2.0)**, deliberadamente enxuta para entrega rápida: **Conversor / Destilador + Chat CLI simples + Benchmark JSON**, sem banco de dados relacional nem servidor HTTP LAN (que entram na [`v2.1`](ESTRUTURA_ENGENHARIA_HPKIA_V2_1.md)).

---

## 1. História Inicial (*User Story*)

> **Como** desenvolvedor ou pesquisador com uma GPU de **8 GB a 16 GB** (NVIDIA CUDA ou AMD ROCm),  
> **quero** converter um modelo `GGUF` (ou ID do Hugging Face) para `.hpkia`, opcionalmente refiná-lo com `V11`/`V12 KD`, conversar com ele diretamente no terminal via um **Chat CLI simples** com ajuste automático de VRAM (`Full` vs. `Chunk512`) e gerar um **relatório JSON padronizado de benchmark**,  
> **para** validar qualidade (`HumanEval`, `GSM8K`, `RULER`) e velocidade (`tok/s`, `TTFT`, `VRAM free`) de forma reproduzível e portável antes da camada de rede `v2.1`.

---

## 2. Requisitos Funcionais e Não Funcionais (`v2.0`)

### 2.1. Requisitos Funcionais
- **RF-01 (Conversor):** Converter `.gguf` local ou `hf://` para `.hpkia` nos perfis `p1`, `p2`, `p3b`, `p3b_plus`, `p3c` e `moe_asym`, suportando `qwen2`, `qwen3` (`QK-Norm`) e `qwen2moe`.
- **RF-02 (Destilador Modular):** Permitir `V11 GPTQ` e `V12 Codebook KD` opcionais com `--train-from` automático conforme VRAM livre.
- **RF-03 (Runtime *Hardware-Aware*):** Medir `CUDA free` pós-alocação de pesos + KV-Cache e aplicar automaticamente **`Full` (`>= 400 MB`)** ou **`Chunk512` (`< 400 MB`)**, além de `dyn0` pós-KD no MoE.
- **RF-04 (Chat CLI Simples):** Disponibilizar sessão interativa no terminal (`hpkia-v2 chat <arquivo.hpkia>`) com streaming de tokens, histórico de conversa em ChatML, comandos `/clear`, `/stats` (`tok/s`, `VRAM free`) e flags (`--max-seq`, `--temperature`, `--top-p`, `--thinking`).
- **RF-05 (Benchmark JSON):** Executar suíte padronizada (`speed`, `prefill`, `humaneval`, `gsm8k`, `ruler8k`) gravando JSON determinístico com hardware, VRAM, `CosSim` e métricas.

### 2.2. Requisitos Não Funcionais
- **RNF-01:** Zero dependências de banco de dados ou daemons externos (apenas Python 3.12 + PyTorch + Triton 3.9+ + `huggingface_hub`).
- **RNF-02:** Residência 100% em 8 GB WDDM (`Qwen3-14B p3c` em `5,84 GB` com `>= 330 MB` livres em `2K KV`; `17,28 tok/s` decode; `623 tok/s` prefill).
- **RNF-03:** Equivalência `Chunk512` vs `Full` com `CosSim >= 0,9998`.
- **RNF-04:** Formato binário puro `HPKIA` (`mmap`-friendly, sem `pickle`, inclusive no MoE) compatível com o leitor Go `pkg/hpkiaformat` (`v2.1`) e futura engine C++ (`v3.0`).

---

## 3. Critérios de Aceite (`v2.0`)
1. `python -m engine.v2_triton pack ...` gera `.hpkia` válido legível pelo `hpkia inspect` em Go (`pkg/hpkiaformat/reader.go`).
2. `python -m engine.v2_triton chat qwen3_14b_p3c.hpkia` abre prompt interativo no terminal, negocia `Full` ou `Chunk512` automaticamente e imprime tokens em streaming com `tok/s` e `CUDA free`.
3. `python -m engine.v2_triton bench ... --out report.json` produz JSON válido contendo `Qwen3-14B p3c` com `HumanEval-40 >= 85%`, `GSM8K-30 >= 75%` (`512t`) e `prefill_512 >= 450 tok/s`.

---

## 4. Linguagens (`v2.0`)
- **Python `3.12` + Triton `3.9+` + PyTorch:** núcleo completo de conversão, KD e runtime portátil NVIDIA CUDA / AMD ROCm sob **Apache 2.0**.
- **Go (`pkg/hpkiaformat` apenas como ferramenta auxiliar de inspeção opcional):** o leitor de cabeçalho em `main v2/pkg/hpkiaformat/reader.go` já valida a compatibilidade binária desde a `v2.0`.

---

## 5. Serviços / Módulos Internos (`v2.0`)
1. **`converter`:** Parse de GGUF, calibração RMS (32 prompts), rotação `FWHT128` e escrita binária `HPKIA`.
2. **`distiller`:** `V11 GPTQ-RVQ` e `V12 Codebook KD` (professor em streaming `FP16`).
3. **`runtime`:** `DenseRuntime` (`Qwen2.5` / `Qwen3`) + `MoERuntime`, política `Full`/`Chunk512` e `CUDAGraph` `M=1`.
4. **`chat_cli`:** Loop REPL de terminal com template ChatML, streaming token-a-token e comandos `/stats` / `/exit`.
5. **`bench_runner`:** Coleta de métricas de VRAM, `TTFT`, `tok/s` e acurácia, emitindo JSON padronizado.

---

## 6. Estrutura (`v2.0` dentro de `main v2/`)

```text
main v2/
├── engine/
│   └── v2_triton/
│       ├── __init__.py
│       ├── __main__.py        # CLI simples: pack | distill | chat | bench
│       ├── converter.py       # Origem: hpkia_v2_engine.py + moe_hpkia.py (repack binário)
│       ├── distiller.py       # Origem: run_14b_v12_kd.py + run_moe_v12_kd.py + V11 GPTQ
│       ├── dense_runtime.py   # Origem: HPKIAV2Runtime (Full/Chunk512 + QK-Norm)
│       ├── moe_runtime.py     # Origem: QwenMoERuntime (dyn0 pós-KD)
│       ├── chat_cli.py        # REPL simples no terminal para testar o modelo
│       └── bench_json.py      # Gera JSON oficial de validação
├── benchmarks/                # Relatórios JSON gerados
├── specs/                     # Schema JSON do cabeçalho e relatório
└── pkg/hpkiaformat/           # Validador binário Go (ponte para v2.1)
```

---

## 7. Banco de Dados (`v2.0`)
- **Sem banco de dados na `v2.0`.** Persistência baseada apenas em arquivos:
  1. Artefatos binários `.hpkia` (com metadados e índice embutidos no header JSON).
  2. Relatórios de validação em arquivos `.json` dentro de `benchmarks/`.
  *(O banco SQLite/PostgreSQL entra apenas na `v2.1` para catálogo multi-modelo e histórico de servidor LAN.)*

---

## 8. Struct dos Dados (`v2.0` — Schemas JSON/Dataclasses e Espelho Go)
Mesmo sem o servidor Go na `v2.0`, os schemas JSON de cabeçalho e benchmark espelham diretamente `pkg/hpkiaformat/reader.go` e `internal/domain/types.go`:
- **Header `.hpkia`:** `meta` (`arch`, `profile`, `block_count`, `dim`, `ffn_dim`, `n_heads`, `n_kv`, `eps`, `rope_base`, `kd_steps`, `tokens`, `merges`) + `index` (`name`, `kind`, `rows`, `cols`, `off`, `len`).
- **Relatório `bench_json`:** `hardware` (`gpu_name`, `vram_total_mb`, `cuda_free_mb`), `cartridge` (`file`, `size_mb`, `profile`), `prefill` (`mode`, `ttft_512_s`, `tps`), `decode` (`max_seq`, `tps`), `quality` (`humaneval_pass1`, `gsm8k_em`, `ruler8k_score`).

---

## 9. Contratos das Interfaces (`v2.0`)
Contratos mínimos internos em Python (espelhados em `internal/application/ports/ports.go` para a `v2.1`):
- `BaseCartridgeRuntime`: `load(path, max_seq, kv_fp8, prefill_mode)`, `generate_stream(prompt, max_tokens, temp, top_p, stop_strs) -> Iterator[str]`, `stats() -> dict`.
- `OptimizerStage`: `run(src_gguf, out_hpkia, profile, steps) -> dict`.
- `BenchmarkSuite`: `run(runtime, tests) -> BenchmarkReportJSON`.

---

## 10. Criação de Persistência (`v2.0`)
- Substituída na `v2.0` pela **criação determinística do arquivo `.hpkia` e do diretório `benchmarks/`**; as migrations SQL (`migrations/001_initial_schema.up.sql`) já ficam versionadas para ativação na `v2.1`.

---

## 11. Caso de Uso Principal (`v2.0`: `Pack -> Chat CLI -> Bench JSON`)

1. **Converter:** `converter.py` lê o GGUF (ex.: `Qwen3-14B-Q4_K_M.gguf`), calibra `act_rms`, aplica `FWHT128` + `RVQ` assimétrico e grava `qwen3_14b_p3c.hpkia`.
2. **Testar no Terminal (`chat_cli.py`):**
   - Instancia `DenseRuntime` ou `MoERuntime` lendo apenas o header `meta["arch"]`;
   - Negocia `max_seq` + `Full` (`>= 400 MB`) ou `Chunk512` (`< 400 MB`);
   - Mantém histórico de turnos no formato ChatML (com suporte a `/no_think` ou `<think>` no Qwen3) e imprime cada token gerado em tempo real + resumo `[17.3 tok/s | free=483 MB]`.
3. **Homologar (`bench_json.py`):** executa `prefill 512`, `decode M=1` e suíte de qualidade, salvando `benchmarks/qwen3_14b_p3c_rtx5060.json`.
