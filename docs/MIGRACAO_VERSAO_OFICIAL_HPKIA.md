# Guia de Migração Oficial — Escada `v2.0` → `v2.1` → `v3.0`

Este documento define a transição dos scripts experimentais de `main llm compressor/` para o repositório oficial **`main v2/`**, dividido em três degraus limpos e sem retrabalho:

1. **`v2.0` — Referência Aberta Enxuta (Agora, Python/Triton, Apache 2.0):**
   - **Conversor / Destilador** (`pack` + `V11`/`V12` opcionais), **Chat CLI simples** (`chat` para conversar em streaming com a IA no terminal) e **Script de Benchmark JSON** (`bench`). Sem banco de dados, sem Go e sem servidor HTTP.
2. **`v2.1` — Nó de Rede LAN & Catálogo (Go + Mesmo Motor `v2.0`):**
   - Adiciona o **Control Plane em Go** (`cmd/hpkia`, SQLite WAL, downloader HF, Gateway **OpenAI + Ollama LAN**) acoplado ao motor Python `v2.0` via IPC local.
3. **`v3.0` — Motor Nativo C++/CUDA/HIP (Mesma Base Go da `v2.1`):**
   - Substitui apenas o processo worker GPU (`engine/v2_triton` → `engine/v3_native`) mantendo **100% do código Go da `v2.1` e 100% dos cartuchos `.hpkia` já convertidos**.

> **Documentos da pasta `main v2/docs/`:**
> - Engenharia da **v2.0 (Enxuta)**: [`ESTRUTURA_ENGENHARIA_HPKIA_V2.md`](ESTRUTURA_ENGENHARIA_HPKIA_V2.md)
> - Engenharia da **v2.1 (Go LAN + DB + base para v3.0)**: [`ESTRUTURA_ENGENHARIA_HPKIA_V2_1.md`](ESTRUTURA_ENGENHARIA_HPKIA_V2_1.md)
> - Arquitetura, *Roofline* e Benchmarks reais: [`HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md`](HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md)

---

## Visão da Evolução (`v2.0 → v2.1 → v3.0`)

```text
v2.0 (Agora):   [ Conversor/Destilador + Chat CLI + Bench JSON ]  (Python/Triton, Apache 2.0)
                        │
                        ▼  (mesmo formato binário .hpkia)
v2.1 (Depois):  [ CLI + SQLite + LAN OpenAI/Ollama (Go) ] ──IPC──▶ [ Motor v2.0 (Python/Triton) ]
                        │
                        ▼  (ZERO mudança no Go e ZERO mudança nos .hpkia)
v3.0 (Futuro):  [ MESMA BASE Go da v2.1                 ] ──IPC──▶ [ Motor v3.0 (C++/CUDA/HIP)  ]
```

---

## 1. Pilar 1 — O Fluxo Ponta a Ponta (Modular)

1. **Ingestão:** Aceita caminho GGUF local, manifesto Ollama (`OLLAMA_MODELS`) ou download via Hugging Face (`hf_hub_download` na `v2.0`; downloader Go paralelo na `v2.1`). Suporta `qwen2`, `qwen3` (`QK-Norm` sem *bias*) e `qwen2moe` (`60` experts + *Shared Expert*).
2. **Otimização em Camadas:**
   - **Base Assimétrica (obrigatória):** `FWHT128` + `s_k`/`r_blk` + calibração RMS (32 prompts) + perfis `p1`, `p2`, `p3b`, `p3b_plus`, `p3c` ou `moe_asym` (`~4–9,5 min` em 8 GB).
   - **`V11` GPTQ-RVQ (opcional):** obrigatório apenas para `G=8 L3` em modelos `<= 3B` (`dim <= 2048`).
   - **`V12` Codebook KD (opcional):** `KL-Div` nos centróides (`~2–5 MB` treináveis) com `--train-from` automático (`blk.32..47` em `14B` para caber em 8 GB).
3. **Consumo:**
   - Na **`v2.0`**: **Chat CLI interativo em streaming** (`python -m hpkia chat ...`) + **Benchmark JSON** (`python -m hpkia bench ...`).
   - Na **`v2.1`**: **CLI Go + Servidor LAN** (`OpenAI /v1/*` + `Ollama /api/*` para Open WebUI, Continue e Cline).

---

## 2. Pilar 2 — Filosofia *Hardware-Aware* (Padrões + Controle Fino)

Ao carregar qualquer cartucho `.hpkia`, o runtime negocia automaticamente:
- **VRAM Real & Driver:** mede `torch.cuda.mem_get_info()` (respeitando teto WDDM `~7.031 MB` no Windows vs. Linux headless).
- **Contexto & KV-Cache:** calcula `max_seq` seguro em `KV FP8` (`163 MB` para `2K` no `Qwen3-14B p3c`, deixando `337–609 MB` livres).
- **Prefill Determinístico:**
  - `CUDA free >= 400 MB` → **`Full`** (`135–170 MB`, **`623 tok/s`** no `Qwen3-14B p3c`).
  - `CUDA free < 400 MB` → **`Chunk512`** (`13,5–17,0 MB`, **`CosSim >= 0,99987`**, `450,6 tok/s`, zero spill).
- **MoE Pós-KD:** usa **`dyn0` (`Top-4` completo)** automaticamente quando `kd_steps > 0`.
- **Overrides explícitos:** `--max-seq`, `--kv-dtype`, `--prefill-mode`, `--temperature`, `--top-p`, `--top-k`, `--thinking` e `--draft` opcional.

---

## 3. Pilar 3 — Nó de Rede LAN (`v2.1`, mantendo base para `v3.0`)

Na `v2.1`, o Control Plane Go (`cmd/hpkia`) expõe `/v1/chat/completions`, `/v1/completions`, `/v1/models` (OpenAI) e `/api/chat`, `/api/generate`, `/api/tags`, `/api/show` (Ollama) com Bearer Token na LAN. Como o Go fala com o motor GPU exclusivamente via IPC (`EngineWorkerPort`), a **`v3.0` (C++/CUDA/HIP)** entra como substituição *drop-in* sem alterar uma linha de rede ou banco.

---

## 4. Pilar 4 — Padrão Binário Aberto `.hpkia` (Apache 2.0)

- **Layout único `mmap`-friendly:** Magic `b"HPKIA"` (5B) + `header_len` (`uint64` LE, 8B) + JSON `{"meta": {...}, "index": [...]}` + payload contínuo.
- **Pendência simples da `v2.0`:** adicionar repack binário no MoE (`moe_hpkia.py`) para remover `torch.save`/`pickle`, deixando **100% dos modelos** legíveis pelo `pkg/hpkiaformat/reader.go` (Go) e pela futura `v3.0` (C++).
