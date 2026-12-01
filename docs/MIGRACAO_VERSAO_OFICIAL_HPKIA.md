# Guia de Migração Oficial — Escada `v2.0` → `v2.1` → `v3.0`

Este documento define a arquitetura evolutiva oficial do projeto **HPKIA**, dividida em **três degraus independentes, desacoplados e sem retrabalho**:

1. **`v2.0` — Núcleo Aberto Enxuto (`main v2/`, Python/Triton, Apache 2.0 — CONCLUÍDO):**
   - **Conversor assimétrico** (`pack`: `p1`, `p2`, `p3a`, `p3b`, `p3b_plus`, `p3c`, `p3d`, `p3d_plus`, `v11_gptq`, `moe_asym`), **Destilador in-GPU** (`distill`: `V11` + `V12 KD`), **Diagnóstico/Validador** (`doctor`, `check`, `inspect`), **Chat CLI em streaming** (`chat`) e **Suíte de Benchmark JSON** (`bench`). **100% binário puro (zero `pickle`) tanto em Dense quanto em MoE.**
2. **`v2.1` — Nó de Rede LAN & Catálogo em Módulo Separado (`hpkia-v2.1-node/`, Go + Motor `v2.0`):**
   - Implementado em **pasta/repositório separado** para manter `main v2/` enxuto: adiciona o **Control Plane em Go** (`cmd/hpkia`, SQLite WAL puro Go, downloader paralelo HF e Gateway **OpenAI + Ollama LAN**) conversando via IPC (`NDJSON`) com um adaptador fino (`bridge/pyworker_v2.py`) sobre o pacote `engine.v2_triton` da `v2.0`.
3. **`v3.0` — Motor Nativo C++20/CUDA/HIP (`hpkia-v3-native/`, Mesma Base Go da `v2.1`):**
   - Substitui apenas o binário do processo worker GPU (`pyworker_v2.py` → `hpkia-worker-v3`) mantendo **100% do Control Plane Go da `v2.1`** e **100% dos cartuchos `.hpkia` já convertidos na `v2.0`**.

> **Mapa Completo da Documentação em `main v2/docs/`:**
> - Guia Prático de Perfis, Escala de Modelos (`8B–70B`) e Módulo `v2.1`: [`GUIA_PRATICO_ESCALA_E_ROADMAP_HPKIA.md`](GUIA_PRATICO_ESCALA_E_ROADMAP_HPKIA.md)
> - Engenharia interna da **`v2.0` (Enxuta)**: [`ESTRUTURA_ENGENHARIA_HPKIA_V2.md`](ESTRUTURA_ENGENHARIA_HPKIA_V2.md)
> - Arquitetura, *Roofline* e Benchmarks reais da **`v2.0`**: [`HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md`](HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md)
> - Engenharia do Control Plane **`v2.1` (Go LAN + SQLite)**: [`ESTRUTURA_ENGENHARIA_HPKIA_V2_1.md`](ESTRUTURA_ENGENHARIA_HPKIA_V2_1.md)
> - Especificação do Motor Nativo **`v3.0` (C++20/CUDA/HIP)**: [`ARQUITETURA_HPKIA_V3_NATIVA.md`](ARQUITETURA_HPKIA_V3_NATIVA.md)

---

## Visão da Evolução Modular (`v2.0 → v2.1 → v3.0`)

```text
v2.0 (Entregue): [ main v2/ : Pack + Distill + Doctor/Check + Chat CLI + Bench JSON ] (Python/Triton, Apache 2.0)
                                              │
                                              ▼  (mesmo formato binário .hpkia zero-pickle + pip install -e)
v2.1 (Módulo Go): [ hpkia-v2.1-node/ : CLI + SQLite + LAN OpenAI/Ollama ] ──IPC NDJSON──▶ [ pyworker_v2 -> engine.v2_triton ]
                                              │
                                              ▼  (ZERO mudança no Go e ZERO mudança nos arquivos .hpkia)
v3.0 (Nativo):    [ hpkia-v2.1-node/ : MESMA BASE Go da v2.1            ] ──IPC NDJSON──▶ [ hpkia-worker-v3 (C++20/CUDA/HIP) ]
```

---

## 1. Pilar 1 — O Fluxo Ponta a Ponta (Modular)

1. **Ingestão e Validação Prévia (`check`):** Aceita `.gguf` local, URI `hf://org/repo/arquivo.gguf` ou manifesto `ollama://<modelo>`. Suporta nativamente as famílias densas **`qwen2`**, **`qwen3`** (`QK-Norm` e `head_dim` explícito), **`llama`** e **`mistral`**, além da família esparsa **`qwen2moe`** (`60` experts + *Shared Expert*), sempre exigindo fonte `Q8_0`, `BF16` ou `FP16`.
2. **Otimização em Camadas:**
   - **Base Assimétrica (`pack`):** `FWHT128` + `s_k`/`r_blk` + calibração RMS (32 prompts) nos perfis `p1`, `p2`, `p3a`, `p3b`, `p3b_plus`, `p3c` ou `moe_asym`.
   - **Compensação Hessiana Cholesky (`p3d`, `p3d_plus`, `v11_gptq`):** `V11 GPTQ-RVQ` em blocos rotacionados de `128`, viabilizando `G=8` em modelos `<= 3B` e comprimindo um **`Qwen3-14B` para `4,40 GB` (`32,29 tok/s` com `8K KV BF16` em 8 GB)**.
   - **`V12` Codebook KD (`distill`):** `KL-Div` direta nos centróides (`~2–5 MB` treináveis) com `--train-from auto` e professor FP16 em streaming na RAM.
3. **Consumo:**
   - Na **`v2.0`**: **Chat CLI interativo em streaming** (`python -m engine.v2_triton chat ...`) + **Benchmark JSON** (`bench`).
   - Na **`v2.1`**: **Binário Go em repositório separado (`hpkia-v2.1-node`)** expondo `OpenAI /v1/*` + `Ollama /api/*` na LAN com autenticação Bearer.

---

## 2. Pilar 2 — Filosofia *Hardware-Aware* (Padrões + Controle Fino)

Ao carregar qualquer cartucho `.hpkia`, o runtime negocia automaticamente:
- **Política de Plataforma (`doctor`):** valida `x86_64` + NVIDIA CUDA (Windows/Linux) ou AMD ROCm (Linux experimental), bloqueando combinações sem paridade Triton (`Windows + AMD` e `ARM64` na `v2.0`; `Windows + AMD` passa a ser atendido nativamente na `v3.0` via AMD HIP SDK).
- **VRAM Real & Contexto:** mede `torch.cuda.mem_get_info()` respeitando a reserva WDDM (`350 MB` de segurança sobre o teto `~7.031 MB` em placas de 8 GB) e seleciona automaticamente `KV BF16` (quando há ampla folga, ex.: `14B p3d` em `8K`) ou `KV FP8` (metade da VRAM mantendo `100%` no `RULER 8K`).
- **Prefill Determinístico:**
  - `CUDA free >= 400 MB` → **`Full`** (`623 tok/s` no `Qwen3-14B p3c`; **`943 tok/s` / `0,54s`** no `Qwen3-14B p3d`).
  - `CUDA free < 400 MB` → **`Chunk512`** (`13,5–17,0 MB` scratchpad, **`CosSim >= 0,99987`**, zero *spill* PCIe).
- **MoE Pós-KD:** seleciona **`dyn0` (`Top-4` completo)** automaticamente quando `meta.kd_steps > 0`.

---

## 3. Pilar 3 — Desacoplamento Limpo entre `v2.0`, `v2.1` e `v3.0`

- **`main v2/` permanece 100% puro Python/Triton** (fácil de auditar, instalar com `pip` e testar com os 55 testes TDD).
- **`hpkia-v2.1-node/` vive separado** e importa `engine.v2_triton` apenas através de um adaptador IPC de ~120 linhas (`bridge/pyworker_v2.py`), detalhado em [`GUIA_PRATICO_ESCALA_E_ROADMAP_HPKIA.md`](GUIA_PRATICO_ESCALA_E_ROADMAP_HPKIA.md).
- **`hpkia-v3-native/` (C++20/CUDA/HIP)** implementa o mesmo contrato IPC para entregar *Persistent Megakernels*, *PagedAttention* multi-usuário, *Speculative Decoding* in-graph e *Conditional CUDA Graphs* no MoE, conforme especificado em [`ARQUITETURA_HPKIA_V3_NATIVA.md`](ARQUITETURA_HPKIA_V3_NATIVA.md).

---

## 4. Pilar 4 — Padrão Binário Aberto `.hpkia` (100% Concluído na `v2.0`)

- **Layout único `mmap`-friendly (Zero Pickle):** Magic `b"HPKIA"` (5B) + `header_len` (`uint64` LE, 8B) + JSON `{"meta": {...}, "index": [...]}` + payload binário contínuo, validado contra [`specs/hpkia_v2_format.schema.json`](../specs/hpkia_v2_format.schema.json).
- **Migração MoE Concluída:** tanto a conversão direta (`pack --profile moe_asym`) quanto a migração de arquivos antigos (`repack-moe`) geram containers `.hpkia v2.0` 100% binários puros, prontos para leitura direta pelo `pkg/hpkiaformat/reader.go` (`v2.1`) e pelo `format_mmap.hpp` (`v3.0`).
