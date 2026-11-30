# Relatório de Fases — Refatoração HPKIA v2.0 (Núcleo Aberto Enxuto)

Registro incremental da engenharia, refatoração modular e validação TDD da versão final **HPKIA `v2.0`** dentro de `main v2/`, seguindo `ESTRUTURA_ENGENHARIA_HPKIA_V2.md`, `HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md` e `MIGRACAO_VERSAO_OFICIAL_HPKIA.md`.

---

## Fase 1 — Schemas JSON, Contratos, Formato Binário Puro e Mocks TDD

**Objetivo:** Estabelecer a especificação formal do container `.hpkia v2.0` (binário puro `mmap`-friendly, zero `pickle`, tanto para Dense quanto MoE), contratos das interfaces internas (`BaseCartridgeRuntime`, `OptimizerStage`, `BenchmarkSuite`), parser/dequantizador GGUF autocontido, tokenizador BPE e infraestrutura de mocks TDD.

**Entregas realizadas:**
- `specs/hpkia_v2_format.schema.json` e `specs/hpkia_v2_bench.schema.json`: schemas oficiais do cabeçalho `.hpkia` e do relatório determinístico `bench_json`.
- `engine/v2_triton/contracts.py`: dataclasses (`HPKIAMeta`, `TensorIndexEntry`, `HPKIAHeader`, `BenchmarkReportJSON`), validador JSON Schema sem dependências externas (RNF-01) e ABCs `BaseCartridgeRuntime`, `OptimizerStage` e `BenchmarkSuite`.
- `engine/v2_triton/format.py`: `HPKIAWriter` / `HPKIAReader` (`mmap` + magic `b"HPKIA"` + `uint64 LE` + JSON + payload binário), parser GGUF streaming (`parse_gguf_header_only`, `load_tensor_any`, `load_3d_experts_bf16`), dequantizadores vetorizados (`Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`, `F16`, `F32`), matemática (`make_hadamard_matrix`, `apply_fwht_blocks`, `rms_norm`, `apply_rope`) e `GGUFBPE` com tokens ChatML/Qwen3 (`<think>`, `</think>`).
- `tests/mocks/`: gerador de arquivos `.gguf` sintéticos reais (`mock_gguf.py` para `qwen2`, `qwen3` com `QK-Norm` e `qwen2moe` 3D), mock de orçamento de VRAM (`mock_cuda.py`) e `MockCartridgeRuntime` (`mock_runtime.py`).
- `tests/test_format_and_specs.py`: 8 testes TDD cobrindo schemas, roundtrip binário `mmap` zero-pickle, GGUF Dense/Qwen3/MoE, Q8_0, ortogonalidade FWHT128, BPE e mocks.

**Validação:** `python -m unittest tests/test_format_and_specs.py -v` → **8/8 OK**.

---
## Fase 2 — Kernels Triton Autocontidos, Conversor (`converter.py`) e Destilador (`distiller.py`)

**Objetivo:** Consolidar todos os kernels Triton de produção sem dependências dos scripts protótipos e implementar o conversor assimétrico (`p1`..`p3c` + `moe_asym` binário puro sem `pickle`) e o destilador modular (`V11 GPTQ-RVQ` + `V12 Codebook KD` com `--train-from` automático).

**Entregas realizadas:**
- `engine/v2_triton/kernels.py`: 17 kernels Triton autocontidos (`fwht128_bf16_kernel`, `fused_rmsnorm_fwht128_kernel`, `fp8_attn_matvec_kernel`, `fp8_attn_m4_kernel`, `rvq_u64_sk_local128_bv128_evict_kernel`, `rvq_u64_sk_local128_l3_bv128_kernel`, `rvq_fused_gate_up_silu_l2_kernel`, `rvq_fused_gate_up_silu_l3_kernel`, `rvq_g8_multirow_kernel`, `rvq_g8_dequant_bf16_any_kernel`, `rvq_g8_packed_v2_kernel`, `rvq_g8_m4_kernel`, `rvq_g8_moe_gate_up_silu_split_kernel`, `rvq_g8_moe_down_weighted_split_kernel`, `apply_rope_mha_kernel`, `kv_write_mha_fp8_kernel`, `mha_sdpa_fp8_kernel` com `SCALE` parametrizado).
- `engine/v2_triton/converter.py`: resolução de fontes (`local`, `hf://`, `ollama://`), calibração RMS em streaming compatível com `qwen2` e `qwen3` (`QK-Norm` sem bias), conversão assimétrica Dense (`p1`, `p2`, `p3a`, `p3b`, `p3b_plus`, `p3c`), conversão MoE (`moe_asym`) 100% binária `HPKIA` (zero `pickle`) e `repack_legacy_moe_pickle_to_binary`.
- `engine/v2_triton/distiller.py`: política automática `select_auto_train_from` por VRAM livre, `V11 GPTQ-RVQ` Cholesky (`collect_hessians_rot`, `compress_gptq_rvq_g8`, `run_v11_gptq_pack`) e `V12 Codebook KD` Dense (Qwen2/Qwen3) e MoE binário com atualização automática de `kd_steps` no header JSON.
- Testes TDD: `tests/test_kernels.py` (GPU real RTX 5060), `tests/test_converter.py` e `tests/test_distiller.py`.

**Validação:** `test_kernels.py` (**3/3 OK**, `CosSim > 0.9999` em GPU real) + `test_converter.py` (**4/4 OK**) + `test_distiller.py` (**4/4 OK**) → **11/11 OK**.

---
## Fase 3 — Runtimes *Hardware-Aware* (`dense_runtime.py` e `moe_runtime.py`)

**Objetivo:** Implementar os runtimes de inferência GPU seguindo o contrato `BaseCartridgeRuntime`, com negociação automática de `max_seq` e `Full`/`Chunk512` (`>= 400 MB` vs `< 400 MB`), suporte completo a `Qwen2.5` e `Qwen3` (`QK-Norm`), leitura 100% binária `HPKIA` (zero `pickle`) no MoE, ativação automática de `dyn0` pós-KD e streaming token-a-token.

**Entregas realizadas:**
- `engine/v2_triton/dense_runtime.py`: `DenseRuntime` (alias `HPKIAV2Runtime`), políticas `negotiate_max_seq` e `negotiate_prefill_mode`, amostragem `sample_next_token` (`temp`, `top_p`, `top_k`), `CUDAGraph` `M=1`, prefill acelerado `Full`/`Chunk512`, verificação `verify_chunk512_equivalence` e `generate_stream`.
- `engine/v2_triton/moe_runtime.py`: `MoERuntime` (alias `QwenMoERuntime`) 100% binário via `HPKIAReader` (`mmap`), tokenizador embutido no header (sem precisar do `.gguf` original), política `resolve_moe_dyn_thresh` (`dyn0` automático quando `kd_steps > 0`), `CUDAGraph` `solo`/`draft`/`m4`, prefill chunked e `generate_stream`.
- Testes TDD: `tests/test_dense_runtime.py` e `tests/test_moe_runtime.py` (políticas com mock de VRAM + execução real GPU/Triton/CUDAGraph).

**Validação:** `test_dense_runtime.py` (**4/4 OK**, incluindo `CosSim >= 0,9998` entre `Full` e `Chunk512` em GPU real e comutação automática `< 400 MB` → `Chunk512`) + `test_moe_runtime.py` (**2/2 OK**, incluindo `dyn0` automático pós-KD) → **6/6 OK**.

---
## Fase 4 — Chat CLI (`chat_cli.py`), Benchmark JSON (`bench_json.py`) e CLI Unificada (`__main__.py`)

**Objetivo:** Entregar a interface de usuário final (`pack`, `distill`, `chat`, `bench`, `inspect`, `repack-moe`), o REPL interativo ChatML em streaming e o gerador determinístico de relatórios JSON validados por schema.

**Entregas realizadas:**
- `engine/v2_triton/chat_cli.py`: `load_runtime` (despacho automático por `meta.arch`), `format_chatml_prompt` (suporte a `Qwen2.5`, `Qwen3` com `/no_think` vs `<think>` e `MoE`), `ChatSession` (streaming token-a-token, histórico ChatML, `/clear`, `/stats`, `/thinking`, `/help`, `/exit`) e `run_chat_cli`.
- `engine/v2_triton/bench_json.py`: `BenchmarkRunner` implementando `BenchmarkSuite` (`speed`, `prefill` com `CosSim` Full vs Chunk512, `humaneval`, `gsm8k`, `ruler8k`) com correção de regex em `extract_num` (detectada via TDD para evitar ponto final em `"42."`) e validação estrita contra `specs/hpkia_v2_bench.schema.json`.
- `engine/v2_triton/__main__.py`, `engine/v2_triton/__init__.py`, `pyproject.toml` (entry point `hpkia-v2`) e `README.md`.
- Testes TDD: `tests/test_chat_cli.py`, `tests/test_bench_json.py` e `tests/test_cli_integration.py` (incluindo fluxo completo `pack -> inspect -> distill -> bench` em GPU real).

**Validação:** `test_chat_cli.py` (**2/2 OK**) + `test_bench_json.py` (**2/2 OK**) + `test_cli_integration.py` (**2/2 OK**) → **6/6 OK**.

---
## Fase 5 — Limpeza Final dos Protótipos, Validação End-to-End e Encerramento

**Objetivo:** Remover os 25 scripts protótipos obsoletos de `engine/v2_triton/`, comprovar autocontenção total do pacote `engine.v2_triton` e rodar a suíte TDD completa de ponta a ponta.

**Entregas realizadas:**
- Remoção dos 25 scripts experimentais antigos de `main v2/engine/v2_triton/` (mantendo apenas os 11 módulos oficiais `v2.0`).
- Execução limpa da CLI (`python -m engine.v2_triton --help`) e descoberta completa de testes (`python -m unittest discover -s tests -t . -v`).

**Validação final:** **31/31 testes OK** em `36,31s` (GPU RTX 5060 + mocks CPU, zero warnings, zero erros).

### Matriz de Conformidade (`ESTRUTURA_ENGENHARIA_HPKIA_V2.md`)

| Requisito | Status | Evidência / Módulo |
| :--- | :---: | :--- |
| **RF-01 (Conversor)** | ✅ | `converter.py` (`local`, `hf://`, `ollama://`, `p1`..`p3c`, `moe_asym`, `qwen2`/`qwen3`/`qwen2moe`) |
| **RF-02 (Destilador)** | ✅ | `distiller.py` (`V11 GPTQ-RVQ` Cholesky + `V12 Codebook KD` Dense/MoE + `--train-from` automático) |
| **RF-03 (Runtime Hardware-Aware)** | ✅ | `dense_runtime.py` (`Full >= 400 MB` vs `Chunk512 < 400 MB`, `max_seq` auto) + `moe_runtime.py` (`dyn0` pós-KD) |
| **RF-04 (Chat CLI)** | ✅ | `chat_cli.py` + `__main__.py` (ChatML, streaming, `/clear`, `/stats`, `/thinking`, `/help`, `/exit`) |
| **RF-05 (Benchmark JSON)** | ✅ | `bench_json.py` (`speed`, `prefill`, `humaneval`, `gsm8k`, `ruler8k`) validado por `specs/hpkia_v2_bench.schema.json` |
| **RNF-01 (Zero DB / Daemons)** | ✅ | Apenas Python 3.12 + PyTorch + Triton + NumPy + `huggingface_hub` (validador JSON Schema nativo) |
| **RNF-03 (Equivalência `Chunk512`)** | ✅ | Validado em GPU real (`verify_chunk512_equivalence`: `CosSim >= 0,9998`) |
| **RNF-04 (Binário Puro Zero Pickle)** | ✅ | `format.py` (`HPKIAWriter`/`HPKIAReader` `mmap`, inclusive MoE + `repack-moe`) |

---

## Fase 6 — Hardening de QA e Testes TDD de Regressão (`test_qa_edgecases.py`)

**Objetivo:** Cobrir edge cases de memória/VRAM, integridade binária, estabilidade numérica, janelas de chat longas e isolamento de execução.

**Correções aplicadas:**
- **Integridade Binária & BPE (`format.py`):** validação de truncamento de header/payload em `read_hpkia_header` (`ValueError` claro em arquivos corrompidos) e limite `max_cache_size=65536` no cache do `GGUFBPE`.
- **Ciclo de Vida de VRAM (`contracts.py`, `dense_runtime.py`, `moe_runtime.py`):** adição de `close()` + context manager (`with ... as rt:`) liberando `CUDAGraph`, KV-Cache e `torch.cuda.empty_cache()`; captura *lazy* de `graph_solo` no `MoERuntime` (evitando capturar `graph_draft` e `graph_m4` sem necessidade); guarda anti-OOM em `verify_chunk512_equivalence`.
- **Estabilidade Numérica & Alinhamento (`dense_runtime.py`, `converter.py`, `distiller.py`):** sanitização `nan_to_num` em `sample_next_token`, validação explícita `% 128 == 0` no MoE/Dense e salvamento atômico com staging em `save_kd_hpkia_dense`/`save_kd_hpkia_moe` para suportar `src == out` no Windows sem `PermissionError`.
- **Chat CLI & Benchmark (`chat_cli.py`, `bench_json.py`):** janela deslizante por turnos preservando sempre `system_prompt` e execução isolada de `run_humaneval_code` em `tempfile.gettempdir()`.
- **Suíte TDD:** `tests/test_qa_edgecases.py` (**9 testes de regressão QA**).

**Validação final:** `python -m unittest discover -s tests -t . -v` → **46/46 OK** (`53,17s`).
