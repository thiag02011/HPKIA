# Arquitetura Oficial `HPKIA v3.0` — Motor Nativo GPU (`C++20` / `CUDA` / `HIP`)

> [!NOTE]
> **Nota de Nomenclatura no Histórico do Projeto:** Na raiz histórica do workspace existe a pasta legada `v3/` (`RESUMO_V3.md` / `V3ZA`), referente ao antigo compressor *lossless* de texto/HTML em Go (`.tbl`). No ecossistema de LLMs **HPKIA**, **`v3.0` (`hpkia-v3-native`)** designa o **Motor Nativo de Inferência GPU em C++20 / CUDA / HIP**, substituto *drop-in* do worker Python/Triton (`v2.0`) sob o mesmo Control Plane Go (`v2.1`) e lendo **exatamente os mesmos cartuchos binários `.hpkia v2.0`**.

> **Documentos relacionados em `docs/`:**
> - Estrutura de engenharia e contratos: [`ESTRUTURA_ENGENHARIA_HPKIA.md`](ESTRUTURA_ENGENHARIA_HPKIA.md)
> - Guia prático, modelos maiores e roadmap: [`GUIA_PRATICO_ESCALA_E_ROADMAP_HPKIA.md`](GUIA_PRATICO_ESCALA_E_ROADMAP_HPKIA.md)
> - Matemática `FWHT128` + `RVQ` e benchmarks: [`HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md`](HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md)

---

## 1. Objetivo de Engenharia da `v3.0`

A **`v2.0` (Python + Triton + PyTorch)** provou matematicamente e experimentalmente o formato `.hpkia` (`FWHT128` + `RVQ G=4/G=8` + `V11 GPTQ-RVQ` + `V12 Codebook KD`), atingindo **`32,29 tok/s` com `8K KV BF16` num `Qwen3-14B p3d` (`4,40 GB`)** e **`71,73 tok/s` num `MoE` em 8 GB VRAM**.

Porém, a stack Python/PyTorch/Triton impõe cinco tetos estruturais que só podem ser rompidos em **`C++20 + CUDA Driver/Runtime API + HIP`**:

1. **Dependência pesada de distribuição (`~4,5 GB` de `.venv` PyTorch + `triton-windows` + compilador C JIT no cliente).**
2. **Teto de eficiência de banda em `M=1` (`~48%–55%` da banda GDDR7 no grafo completo)** por falta de controle explícito sobre `Shared Memory` estática sem conflito de bancos, `LDG.E.128` assíncrono (`cp.async`) e fusão de epílogo entre kernels consecutivos (*Persistent Megakernel*).
3. **Impossibilidade de *Cold-Expert LRU Streaming* dinâmico no MoE sem quebrar o `CUDAGraph` Python** (o experimento da Seção 32 mostrou queda de `71,7 → 10,3 tok/s` ao sair do grafo em Python).
4. **KV-Cache estático contíguo mono-usuário (`M=1`)**, impedindo *Continuous Batching* eficiente quando múltiplos clientes LAN consomem o gateway Go da `v2.1` simultaneamente.
5. **Bloqueio de GPUs AMD no Windows (`Windows + AMD`)** causado pela ausência de suporte oficial do Triton/ROCm no Windows, enquanto o **AMD HIP SDK nativo C++** compila e roda diretamente em Windows e Linux.

---

## 2. Contrato de Invariância (`Zero Retrabalho` entre `v2.0`, `v2.1` e `v3.0`)

A transição `v2.1 → v3.0` obedece a **duas invariantes estritas**:

### 2.1. Invariante 1 — Compatibilidade Binária `100%` com `.hpkia v2.0`
Nenhum modelo convertido ou destilado na `v2.0` precisará ser reconvertido. Como a `v2.0` já eliminou completamente `torch.save`/`pickle` (inclusive no `qwen2moe` e nos perfis `p3d`/`p3d_plus`), o loader C++20 da `v3.0` mapeia o arquivo direto via SO (`CreateFileMapping` no Windows / `mmap` no Linux ou `cuFile` GPUDirect Storage):

```cpp
// Layout físico imutável (.hpkia v2.0 == v3.0):
// [0..4]   magic = "HPKIA" (5 bytes)
// [5..12]  header_len = uint64_t little-endian (8 bytes)
// [13..N]  UTF-8 JSON {"meta": {...}, "index": [{"name", "kind", "rows", "cols", "off", "len", ...}]}
// [N..]    Payload binário contíguo (offsets relativos ao início do payload N = 13 + header_len)
```

- **Conversão e Destilação (`V11` / `V12 KD`):** permanecem opcionalmente no módulo Python `v2.0` (onde PyTorch Autograd brilha para treino offline de centróides), ou em utilitário C++ dedicado de empacotamento rápido (`hpkia-pack-native`), gerando sempre o mesmo container `.hpkia`.

### 2.2. Invariante 2 — Substituição *Drop-in* no `EngineWorkerPort` da `v2.1`
O Control Plane em Go (`hpkia-v2.1-node`) seleciona o executável worker apenas por flag ou variável de ambiente (`--worker-bin hpkia-worker-v3.exe`), falando **exatamente o mesmo protocolo NDJSON sobre `stdio`** validado em `bridge/pyworker_v2.py` e `ndjson_worker.go` (`ready` → `load | status | generate | unload | shutdown`, com `token` + `done` retornando `prompt_tokens`, `completion_tokens`, `prefill_ns` e `eval_ns`):

```text
[ Clientes LAN: Open WebUI / Cline / Continue / SDK OpenAI ]
                             │  HTTP SSE / NDJSON (Porta 11435)
                             ▼
        ┌─────────────────────────────────────────┐
        │   hpkia-v2.1-node (Go + SQLite WAL)     │  <-- Mesmo contrato IPC na v3.0!
        └────────────────────┬────────────────────┘
                             │  IPC NDJSON (ready | load | status | generate | unload | shutdown)
              ┌──────────────┴──────────────┐
              ▼ (Hoje: v2.0)                ▼ (Futuro: v3.0 Drop-in)
   ┌─────────────────────┐       ┌─────────────────────────────┐
   │ bridge/pyworker_v2  │       │ hpkia-worker-v3 (C++20)     │
   │ Python + Triton 3.9 │       │ CUDA 12.x / HIP 6.x (~20MB) │
   └─────────────────────┘       └─────────────────────────────┘
```

> **Nota para *Continuous Batching* (`M > 1`):** Na `v2.1` atual, o `NDJSONWorker` serializa requisições (`1` geração por vez) porque o runtime `v2.0` é `M=1`. Para habilitar *Continuous Batching* concorrente na `v3.0`, o protocolo NDJSON adiciona um campo opcional `req_id` multiplexado (permitindo que o Go envie múltiplas requisições simultâneas no mesmo pipe sem alterar a arquitetura hexagonal).

---

## 3. As 6 Inovações de Kernel e Runtime da `v3.0`

### 3.1. *Persistent Cooperative Megakernel* para Decode `M=1..4`
Na `v2.0`, mesmo dentro de um `CUDAGraph`, cada camada Transformer dispara ~10–13 kernels separados (`rmsnorm_fwht`, `q`, `k`, `v`, `qk_norm_rope`, `flash_decode`, `fwht`, `wo`, `rmsnorm_fwht`, `gate`, `up`, `silu_mul_fwht`, `down`), gravando e relendo ativações intermediárias na cache L2/VRAM a cada barreira.

Na **`v3.0` (`CUDA Cooperative Groups` / `cudaLaunchCooperativeKernel`)**:
- Os SMs permanecem residentes durante **todas as camadas do token**, sincronizando ativações `1×dim` (`10 KB` em `BF16` para `14B`) diretamente via barreira rápida de L2 (`cg::this_grid().sync()`), eliminando `> 400` transições de kernel por token.
- **Codebooks em `Shared Memory` com `uint4` (`128-bit`) Broadcast:** cada codebook de estágio ocupa exatos **`256 × 8 × 2 B = 4.096 bytes` (`4 KB`)**. Em `G=8 L=3`, os 3 codebooks inteiros somam **`12 KB`** — cabendo confortavelmente nos `48–100 KB` de `Shared Memory` de cada bloco CUDA com replicação por warp para **zero *bank conflicts***, enquanto os índices `uint8` descem via `cp.async.cg` (`LDG.E.128`).
- **Leitura Nativa `24-bit` em `rvq_g8_l3` (`-400 a -500 MB` de VRAM vs. `v2.0`):** Na `v2.0` (`dense_runtime.py`), o PyTorch/Triton empacota os 3 índices `uint8` de `p3d_plus`/`p3c` em `torch.int32` (gastando `4 bytes` em vez de `3` = `+33%` de VRAM e tráfego). Em C++/CUDA (`v3.0`), ler `i0, i1, i2` em layout `uint8` nativo (`24 bits`/grupo) elimina esse desperdício e amplia a folga de contexto `KV` em 8 GB.
- **Proteção contra TDR no Windows WDDM:** Como `cudaLaunchCooperativeKernel` exige ocupação simultânea de todos os SMs e o Windows WDDM aplica timeout TDR (`~2s`), o runtime deve suportar fallback automático para **fatias cooperativas** (ex.: blocos de 8–10 camadas ou `CUDAGraph` de kernels fundidos) quando o número de camadas/tokens exceder o limite seguro do WDDM.
- **Ganho projetado em `M=1`:** eleva a eficiência útil da rede inteira de `~50%–55%` para **`75%–85%` da banda física** (**`+35% a +50%` `tok/s`** no mesmo hardware — ex.: `Qwen3-14B p3d` saltando de `32,3 tok/s` para **`~43–47 tok/s`** na RTX 5060!).

### 3.2. MoE com *CUDA Graph Conditional Nodes* + *Async DMA Cold-Expert Cache*
Na `v2.0`, tentar manter os *Cold Experts* (`L2*`) na RAM *pinned* para abrir `24K–32K` de contexto derrubou o MoE de `71,7` para `10,3 tok/s` porque o `if cache_miss:` em Python impedia o uso de `CUDAGraph`.

Na **`v3.0` (CUDA 12.4+ *Conditional Graph Nodes* — `cudaGraphConditionalHandleCreate`)**:
- Toda a lógica de roteamento `Top-K`, verificação da tabela hash GPU de *Cold Experts* em cache e eventual cópia PCIe `Host Pinned → GPU Slot` acontece **100% no device, dentro do `CUDAGraph`**, sem voltar à CPU!
- Além disso, o roteador da camada `l+1` pode pré-avaliar *hints* ou sobrepor o DMA na *Copy Engine* secundária enquanto o *Shared Expert* e a Atenção executam nos SMs.
- **Impacto prático:** permite rodar **`Qwen3-30B-A3B` (`30,5B` parâmetros!) dentro de `8 GB VRAM`** mantendo `Hot Experts` + cache LRU de `Cold Experts` na GPU e o restante em DDR5 *pinned*, com **`24K–32K` de contexto** a **`45–65 tok/s`**!

### 3.3. *PagedAttention* (`FP8 E4M3` / `BF16`) + *Continuous Batching* (`M=1..32`)
Para transformar o nó LAN da `v2.1` em um servidor multi-usuário real:
- Substitui os tensores monolíticos `[L, max_seq, n_kv, head_dim]` por páginas físicas de **`16` tokens** gerenciadas por um `BlockAllocator` C++ (zero fragmentação interna e compartilhamento automático de prefixo do `system_prompt` entre sessões!).
- Quando `2` a `8` requisições chegam simultaneamente na LAN (ex.: 3 desenvolvedores usando Continue/Cline + 1 job de agente), os kernels `RVQ` operam no modo *Multi-Token* (`M=2..16`), lendo os índices `uint8` dos pesos **uma única vez** da GDDR e reutilizando-os nos Tensor Cores (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`), multiplicando o throughput agregado da GPU por **`3,5× a 6,0×`** praticamente pelo mesmo custo de banda de `M=1`!

### 3.4. *In-Graph Speculative Decoding* Nativo (`Draft + Target` no Mesmo Processo)
Porque o gargalo de modelos `14B–32B` densos é puramente leitura de pesos da VRAM:
- Verificar $\gamma = 5$ tokens rascunhados por um cartucho minúsculo (`Qwen3-0.6B p2` de `~380 MB` ou `Qwen2.5-0.5B p2` de `345 MB`) em uma única passada `M=5` do `Qwen3-14B p3d` lê os `4,40 GB` de pesos **apenas uma vez** para validar até `5` tokens de uma só vez!
- Em Python (`v2.0`), o loop de aceitação/rejeição entre dois modelos adiciona latência de sincronização CPU↔GPU; em C++ (`v3.0`), rascunho + verificação `M=5` + *rollback* de ponteiro de página KV rodam em **um único lançamento na GPU**, elevando o decode efetivo de um `14B` em 8 GB de `~44 tok/s` para **`75–95 tok/s` em código** (onde a taxa de aceitação passa de `80%`)!

### 3.5. Desbloqueio Nativo `Windows + AMD GPU` (HIP SDK) e Backend Portátil
- Na `v2.0`, `Windows + AMD` precisou ser bloqueado no `env_check.py` porque o compilador Python `Triton` não tem suporte estável a ROCm no Windows.
- Em `C++20`, o mesmo código-fonte de kernel (escrito com macros finas de compatibilidade `CUDA/HIP` para `float8` / `bfloat16` / `warp_shuffle`) compila com **`nvcc`** (NVIDIA Windows/Linux) e com **`hipcc` (AMD HIP SDK oficial para Windows e ROCm para Linux)**, habilitando placas **Radeon RX 7000 / RX 9000** nativamente no Windows!
- **Fallback automático de `FP8` em RDNA3 (`gfx1100`):** como GPUs AMD RDNA3 (RX 7000) não possuem instruções nativas de `FP8` (disponíveis apenas em RDNA4 `gfx1200+` e CDNA3), o backend HIP detecta a arquitetura em runtime e força **`BF16`/`FP16` no KV-Cache e na Atenção** automaticamente (espelhando a proteção do `dense_runtime.py`).

### 3.6. Binário Único Ultraleve (`< 25 MB`, Zero Python)
- Startup frio cai de `~2,5–4,0s` (`import torch, triton`) para **`< 80 ms`** (`mmap` instantâneo do `.hpkia` + upload assíncrono DMA para VRAM).

---

## 4. Estrutura Planejada do Repositório `v3.0` (`hpkia-v3-native`)

Seguindo a mesma filosofia modular adotada na `v2.1`, o motor `v3.0` vive em pasta/repositório CMake próprio e gera o binário worker consumido pelo Go:

```text
hpkia-v3-native/
├── CMakeLists.txt                     # Targets: CUDA (sm_80..sm_120) e HIP (gfx1100, gfx1200)
├── include/hpkia/
│   ├── format_mmap.hpp                # Parser zero-copy do header JSON + mmap / VirtualLock
│   ├── tokenizer_bpe.hpp              # Tokenizador GPT-2 BPE em C++20 (paridade 1:1 com GGUFBPE)
│   ├── paged_kv.hpp                   # BlockManager PagedAttention (FP8 E4M3 / BF16, blocos de 16t)
│   ├── runtime_dense.hpp              # Grafo cooperativo Qwen2 / Qwen3 / Llama / Mistral
│   ├── runtime_moe.hpp                # MoE Conditional Graph + Async Cold-Expert LRU
│   ├── speculative.hpp                # Draft + Target M=K verification engine
│   └── ipc_ndjson.hpp                 # Loop NDJSON compatível 1:1 com EngineWorkerPort (v2.1 Go)
├── src/kernels/
│   ├── fwht128_rmsnorm.cu             # Fused RMSNorm + Warp-Butterfly FWHT128 (zero smem bank conflict)
│   ├── rvq_gemv_persistent.cu         # M=1..4 LUT em Shared Memory + cp.async uint4
│   ├── rvq_gemm_tensorcore.cu         # Dequant on-the-fly em registradores -> Tensor Core MMA (Prefill & Batch)
│   ├── paged_flash_decode.cu          # GQA Flash-Decoding c/ dequant KV FP8 em registrador
│   └── moe_router_conditional.cu      # Top-K + Hot/Cold dispatch via CUDA Graph Conditional Nodes
├── src/worker_main.cpp                # Executável `hpkia-worker-v3` (drop-in para o Go da v2.1)
└── tests/                             # Testes CTest comparando CosSim >= 0.9999 contra tensores da v2.0
```

---

## 5. Metas Quantitativas `v2.0` vs. `v3.0` (Mesma GPU RTX 5060 8 GB & Mesmo `.hpkia`)

| Métrica | `v2.0` (Python / Triton — Atual) | `v3.0` (C++20 / CUDA / HIP — Meta) | Origem do Ganho |
| :--- | :---: | :---: | :--- |
| **Tamanho do Runtime Instalado** | `~4,5 GB` (`.venv` Torch + Triton) | **`~20 MB`** (`hpkia-worker-v3` nativo) | Remoção total de Python/PyTorch em produção |
| **Cold Boot até 1º Token (`14B p3d`)** | `~3,8 s` | **`< 0,9 s`** | Zero import Python + `mmap` DMA direto |
| **Decode `M=1` (`Qwen3-14B p3d`, `8K KV`)** | `32,29 tok/s` (`~52%` BW) | **`43 – 47 tok/s`** (`~75%` BW) | Megakernel cooperativo + LUT 12 KB em `smem` |
| **Decode c/ Speculative (`0.6B + 14B p3d`)** | — *(não acoplado no grafo)* | **`75 – 95 tok/s`** (em código/JSON) | Verificação `M=5` in-graph lendo pesos 1× |
| **`Qwen3-30B-A3B` em `8 GB VRAM`** | Exige `12 GB` (sem LRU no grafo) | **`45 – 65 tok/s` em `8 GB`** (`24K KV`) | *Conditional Graph Nodes* + DMA LRU de *Cold Experts* |
| **Throughput Servidor LAN (`8` clientes)** | Serializado (`1×` `M=1`) | **`4,0× a 6,0×` throughput total** | *PagedAttention* + *Continuous Batching* Tensor Core |
| **Suporte `Windows + AMD Radeon`** | ❌ Bloqueado (limite do Triton) | ✅ **Nativo via AMD HIP SDK** | Compilação direta `hipcc` Windows/Linux |
