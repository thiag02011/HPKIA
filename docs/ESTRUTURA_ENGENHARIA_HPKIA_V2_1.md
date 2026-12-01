# Estrutura de Engenharia Oficial — Módulo Separado `HPKIA v2.1` (`Control Plane Go + IPC Worker GPU`)

Este documento especifica a arquitetura de engenharia de software do módulo **`HPKIA v2.1` (`hpkia-v2.1-node`)**, projetado para viver em **repositório/pasta separada** do núcleo Python/Triton (`main v2/`), cobrindo as **11 etapas de especificação, modelagem, contratos e implementação** para unificar catálogo SQLite WAL, downloader paralelo, supervisão *hardware-aware* via IPC e serviço LAN compatível com OpenAI e Ollama — já preparado como base inalterada para o motor nativo **`v3.0` (`C++20/CUDA/HIP`)**.

> **Referências complementares:**
> - Guia prático de perfis, modelos maiores e passo a passo de implementação separada da `v2.1`: [`GUIA_PRATICO_ESCALA_E_ROADMAP_HPKIA.md`](GUIA_PRATICO_ESCALA_E_ROADMAP_HPKIA.md)
> - Pilares de migração e visão `v2.0 → v2.1 → v3.0`: [`MIGRACAO_VERSAO_OFICIAL_HPKIA.md`](MIGRACAO_VERSAO_OFICIAL_HPKIA.md)
> - Especificação do motor nativo `v3.0` (`C++20/CUDA/HIP`): [`ARQUITETURA_HPKIA_V3_NATIVA.md`](ARQUITETURA_HPKIA_V3_NATIVA.md)
> - Arquitetura dos kernels Triton e benchmarks reais da `v2.0`: [`HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md`](HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md)

---

## 1. História Inicial (*User Story*)

> **Como** engenheiro de software / usuário avançado com uma GPU local de **8 GB a 16 GB de VRAM** (ex.: NVIDIA RTX 5060 sob Windows WDDM ou AMD RX 7800 XT sob Linux ROCm),  
> **quero** apontar diretamente para um identificador do Hugging Face ou arquivo GGUF local e, com um único fluxo contínuo, converter, opcionalmente calibrar/destilar, e servir modelos densos **`14B`** (`Qwen3-14B`, `Qwen2.5-14B`) ou esparsos **`MoE`** **100% residentes na VRAM**, sem precisar calcular manualmente *offsets* de KV-Cache ou *scratchpad*, expondo automaticamente uma API local/LAN compatível com **Ollama** e **OpenAI**,  
> **para que** minhas IDEs (`Cline`, `Continue`), interfaces web (`Open WebUI`) e scripts agênticos utilizem inteligência classe `14B` (~`87,5%` HumanEval) a velocidades interativas (`17–77 tok/s`), sem *offload* lento pela PCIe e sem invalidar meus arquivos `.hpkia` quando o motor nativo `v3.0` em C++/CUDA substituir o runtime Python/Triton `v2.0`.

---

## 2. Requisitos Funcionais e Não Funcionais

### 2.1. Requisitos Funcionais (RF)

| Código | Descrição Funcional |
| :--- | :--- |
| **RF-01 — Ingestão Unificada** | Aceitar origem por repositório/arquivo Hugging Face (`hf://owner/repo/file.gguf` ou URL HTTP), manifesto local do Ollama (`ollama://`) ou caminho `.gguf` local (`Q8_0`/`BF16`/`FP16`), validando checksum SHA-256 e extraindo metadados arquiteturais (`qwen2`, `qwen3` QK-Norm, `llama`, `mistral`, `qwen2moe`) + tokenizador BPE. |
| **RF-02 — Conversão Assimétrica Modular** | Converter pesos originais para cartucho binário `.hpkia` com alocação por perfil (`p1`, `p2`, `p3a`, `p3b`, `p3b_plus`, `p3c`, `p3d`, `p3d_plus`, `v11_gptq`, `moe_asym`), registrando manifesto JSON e hashes de integridade. |
| **RF-03 — Refinamento Opcional (`V11` + `V12 KD`)** | Permitir habilitar estágios modulares de calibração GPTQ-RVQ (`V11`) e destilação `KL-Div` nos centróides (`V12 KD`) com cache de logits `FP16` e congelamento automático de prefixo (`--train-from`) conforme VRAM livre. |
| **RF-04 — Negociação *Hardware-Aware*** | Detectar fabricante de GPU (`NVIDIA CUDA` / `AMD ROCm`), VRAM total e VRAM realmente livre pós-compositor (ex.: Windows WDDM), calculando automaticamente `max_seq`, `kv_dtype` (`fp8`/`bf16`), modo de Prefill (`Full` se `free >= 400 MB`, `Chunk512` se `< 400 MB`) e política MoE (`dyn0` pós-KD). |
| **RF-05 — Controle Fino Explícito** | Permitir ao usuário sobrescrever via CLI ou payload JSON qualquer parâmetro negociado (`max_seq`, `kv_dtype`, `prefill_mode`, `temperature`, `top_p`, `top_k`, `thinking`, `dyn_thresh` e acoplamento opcional de `--draft`). |
| **RF-06 — CLI Interativa & Daemon** | Disponibilizar comandos `hpkia pull`, `hpkia pack`, `hpkia distill`, `hpkia run`, `hpkia serve` e `hpkia bench` a partir de um único binário de controle. |
| **RF-07 — Gateway Híbrido LAN (OpenAI + Ollama)** | Expor servidor HTTP/SSE/NDJSON em `127.0.0.1` ou LAN (`0.0.0.0`) implementando `/v1/chat/completions`, `/v1/completions`, `/v1/models` (OpenAI) e `/api/chat`, `/api/generate`, `/api/tags`, `/api/show` (Ollama). |
| **RF-08 — Catálogo, Telemetria e Benchmarks JSON** | Persistir em banco local o inventário de cartuchos, jobs de conversão/KD, sessões de uso (`TTFT`, `tok/s`, VRAM livre) e relatórios JSON padronizados de validação (`v2.0`). |

### 2.2. Requisitos Não Funcionais (RNF)

| Código | Categoria | Meta Mensurável |
| :--- | :--- | :--- |
| **RNF-01** | **Residência VRAM** | Cartuchos `14B p3c` (`<= 5,84 GB` no Qwen3 / `<= 6,05 GB` no 2.5) e `MoE` (`<= 5,59 GB`) devem operar **100% residentes** em GPUs de `8 GB` sob Windows WDDM (`~7.031 MB` úteis) mantendo `>= 200 MB` livres em `2K KV FP8` (Qwen3) ou acionando `Chunk512`. |
| **RNF-02** | **Desempenho (`M=1` e Prefill)** | Decode `>= 17 tok/s` no `Qwen3-14B p3c` (`2K KV`), `>= 23 tok/s` no `2.5-14B p3b`, `>= 71 tok/s` no `MoE dyn0`; Prefill `512` tokens em `<= 0,90s` (`Full`) ou `<= 1,25s` (`Chunk512`). |
| **RNF-03** | **Equivalência Numérica** | Prefill `Chunk512` deve manter `CosSim >= 0,9998` frente ao `Full`; kernel `Multi-row` `M=1` deve manter `CosSim = 1,000000`. |
| **RNF-04** | **Portabilidade & Licença** | Camada de controle compilável cross-platform (`Windows x64`, `Linux x64`); referência GPU `v2.0` em Triton executável em NVIDIA CUDA e AMD ROCm sob licença **Apache 2.0**. |
| **RNF-05** | **Compatibilidade Binária (`v2 -> v3`)** | Formato binário `.hpkia` com magic `HPKIA` + header JSON versionado, carregável via `mmap` sem `pickle` para garantir leitura direta no motor futuro `v3.0` (C++/CUDA/HIP). |
| **RNF-06** | **Segurança em Rede (LAN)** | Bind em `0.0.0.0` deve exigir `Bearer Token` configurável, lista opcional de CIDRs permitidos e rejeitar *path traversal* em nomes de modelos/arquivos. |

---

## 3. Critérios de Aceite

1. **CA-01 (Pipeline Ponta a Ponta):** Dado um GGUF ou ID `hf://Qwen/Qwen3-14B-GGUF:Qwen3-14B-Q4_K_M.gguf`, executar `hpkia run` conclui download + conversão + boot *hardware-aware* e responde a um prompt sem configuração manual de VRAM.
2. **CA-02 (Regra `Full` vs. `Chunk512`):**
   - **Dado** um ambiente onde restam `>= 400 MB` após alocar pesos + KV-Cache (ex.: `Qwen3-14B p3c` em `2K KV` com `483–609 MB` livres), **quando** o runtime inicializa, **então** seleciona `prefill=Full` (`170 MB` scratchpad, `TTFT 512 <= 0,90s`).
   - **Dado** `< 400 MB` livres (ex.: `Qwen3-14B p3c` em `4K KV` ou `Qwen2.5-14B p3c` em `1K–2K` apertado), **então** seleciona `prefill=Chunk512` (`<= 17 MB`), mantendo `CosSim >= 0,9998` sem erro OOM.
3. **CA-03 (Qualidade Mínima Validada em 8 GB):** O relatório JSON emitido por `hpkia bench` atesta:
   - `Qwen3-14B p3c`: `HumanEval-40 >= 85%` e `GSM8K-30 >= 75%` (`512t`);
   - `Qwen2.5-14B p3b`: `RULER 8K >= 95%`;
   - `Qwen1.5-MoE KD50 (dyn0)`: `GSM8K-30 >= 45%` e `tok/s >= 70`.
4. **CA-04 (Gateway Híbrido LAN):** Ferramentas apontando para `/v1/chat/completions` (OpenAI SDK / Cline / Continue) e `/api/chat` (Open WebUI) recebem tokens em *streaming* SSE/NDJSON com estatísticas reais de `prompt_eval_duration` e `eval_duration`, e requisições sem token em LAN retornam `HTTP 401`.
5. **CA-05 (Independência `v2.0 -> v3.0`):** Todos os cartuchos (incluindo MoE após repack binário) são serializados sem `torch.save`/`pickle`, validados por leitor binário Go/C++ apenas lendo os 13 bytes iniciais + JSON de cabeçalho.

---

## 4. Linguagens

Arquitetura **poliglota desacoplada por contrato binário e IPC**, aproveitando os pontos fortes já validados no repositório:

| Camada | Linguagem / Stack | Justificativa Técnica |
| :--- | :--- | :--- |
| **Control Plane, CLI, Downloader, DB & Gateway HTTP LAN** | **Go (`Golang 1.23+`)** | Compilação em binário estático único (`Windows` / `Linux`), goroutines nativas de baixíssimo overhead para streaming HTTP/SSE/NDJSON simultâneo, parser binário rápido de cabeçalhos GGUF/HPKIA (evoluindo o núcleo Go já existente em `gguf.go` e `compressor.go`) e driver SQLite/PostgreSQL maduro. |
| **Referência GPU Portátil (`v2.0` — Inference, GPTQ, V12 KD)** | **Python `3.12` + Triton `3.9+` + PyTorch** | Única stack que entrega kernels customizados portáteis entre **NVIDIA CUDA** (`PTX`) e **AMD ROCm** (`AMDGPU`) sem código C++ duplicado, além de prover autograd/checkpointing nativo para o **`V12 Codebook KD`** dentro de 8 GB VRAM. |
| **Motor Nativo Futuro (`v3.0` — Substituição Drop-in)** | **C++20 + CUDA / HIP (CUTLASS)** | Substitui o worker Python/Triton via IPC/gRPC local mantendo o **mesmo Control Plane Go** e os **mesmos arquivos `.hpkia`**, removendo overhead de interpretador em batching contínuo e MoE dinâmico. |

---

## 5. Serviços

O sistema é dividido em **6 serviços internos de domínio** desacoplados:

1. **`IngestService`:** Resolve URIs (`hf://`, `http(s)://`, `ollama://`, arquivo local), executa downloads paralelos multi-range com retomada, verifica SHA-256 e lê metadados GGUF/Safetensors + tokenizador.
2. **`HardwareProfilerService`:** Executa sondagem da GPU (`nvidia-smi` / NVML / `rocm-smi` / probe PyTorch), detecta SO e teto WDDM, e devolve o perfil de capacidade em tempo real (`VRAMTotalMB`, `VRAMFreeMB`, `Vendor`, `ComputeArch`).
3. **`OptimizationPipelineService`:** Orquestra de forma modular os estágios sobre o modelo bruto: conversão assimétrica base (`p1..p3c`, `moe_asym`), estágio opcional `V11` (GPTQ-RVQ Cholesky) e estágio opcional `V12 KD` (`--train-from` automático + cache de logits do professor).
4. **`CartridgeCatalogService`:** Mantém o registro local de modelos de origem, cartuchos gerados, validações JSON de qualidade/velocidade e políticas recomendadas por modelo × GPU.
5. **`RuntimeSupervisorService`:** Calcula a negociação *hardware-aware* (`max_seq`, `kv_dtype`, `prefill_mode`, `dyn_thresh`, `draft`), gerencia o ciclo de vida do worker GPU (`v2.0` Triton ou `v3.0` C++) via IPC local (gRPC/Unix Socket/Named Pipe), executa *healthcheck* e captura métricas de sessão.
6. **`GatewayAPIService`:** Servidor HTTP LAN em Go traduzindo requisições **OpenAI v1** (`/v1/*`) e **Ollama** (`/api/*`) para chamadas internas padronizadas ao `RuntimeSupervisorService`, aplicando autenticação *Bearer*, *rate limit* e streaming SSE/NDJSON.

---

## 6. Estrutura (Módulo Separado `hpkia-v2.1-node/`)

Organização física oficial recomendada sob **Clean Architecture / Hexagonal** em **repositório/pasta independente** de `main v2/`, consumindo o motor Python `v2.0` como pacote instalado (`pip install -e "../main v2"`) via `bridge/pyworker_v2.py` hoje e o executável nativo `hpkia-worker-v3` (`C++20/CUDA/HIP`) no futuro:

```text
hpkia-v2.1-node/                          # Módulo Go independente (sem poluir main v2/)
├── cmd/
│   └── hpkia/
│       └── main.go                       # Entrypoint único (CLI: pull, pack, distill, run, serve, bench, ps)
├── internal/
│   ├── domain/                           # Entidades puras, erros e regras Hardware-Aware (zero deps externas)
│   │   ├── cartridge.go                  # Structs CartridgeArtifact, BinaryHeader, TensorIndexEntry
│   │   ├── hardware.go                   # Regra de orçamento VRAM + Full (>=400MB) vs Chunk512
│   │   ├── inference.go                  # InferenceConfig, ChatMessage, CompletionChunk
│   │   └── pipeline.go                   # OptimizationJob, CompressionProfile, DistillationConfig
│   ├── application/
│   │   ├── ports/                        # Contratos das interfaces (Inbound/Outbound Ports)
│   │   │   ├── downloader.go
│   │   │   ├── engine_worker.go          # Contrato IPC agnóstico (v2.0 Python hoje / v3.0 C++ depois)
│   │   │   ├── hardware_probe.go
│   │   │   └── repositories.go
│   │   └── usecases/                     # Casos de uso concretos orquestrando domínio + ports
│   │       ├── ensure_and_serve.go       # Fluxo completo: ingestão -> pack/KD -> negotiate -> serve
│   │       ├── optimize_cartridge.go     # Pipeline modular base + V11 + V12
│   │       └── run_benchmark.go          # Execução da suíte e gravação do JSON homologado
│   └── adapters/
│       ├── inbound/
│       │   ├── cli/                      # Comandos Cobra/flag para terminal
│       │   └── httpapi/                  # Gateway LAN unificado (OpenAI /v1/* + Ollama /api/* + Auth)
│       └── outbound/
│           ├── db/                       # Repositórios SQLite (WAL, modernc.org/sqlite) / PostgreSQL
│           ├── hf/                       # Cliente Hugging Face multi-range + resolvedor Ollama blobs
│           ├── gpuprobe/                 # Sonda NVML/nvidia-smi + rocm-smi + heurística WDDM
│           └── worker/                   # Supervisor Go + cliente NDJSON IPC (stdio / Named Pipe)
├── pkg/
│   └── hpkiaformat/                      # Parser Go zero-copy (Apache 2.0) do header binário HPKIA v2.0
├── bridge/
│   └── pyworker_v2.py                    # Adaptador fino (~120 linhas) importando `engine.v2_triton`
├── migrations/
│   └── 001_initial_schema.up.sql         # DDL versionado (SQLite + PostgreSQL compatível)
├── go.mod
└── LICENSE                               # Apache License 2.0
```

---

## 7. Banco de Dados

### 7.1. Tecnologia Escolhida
- **Padrão (Nó Local / Workstation 8 GB):** **SQLite 3 (`WAL mode` + `PRAGMA foreign_keys = ON`)** embarcado no binário Go via driver puro (`modernc.org/sqlite`), garantindo **zero instalação externa** e persistência transacional local.
- **Escala Multi-Nó / Servidor Corporativo:** **PostgreSQL 16+**, utilizando exatamente o mesmo DDL ANSI SQL padrão e os mesmos repositórios Go (`database/sql`), alternável via `HPKIA_DB_DSN`.
- **Nota:** O banco armazena **apenas catálogo, estado de jobs, metadados dos cartuchos, hardware e telemetria**; os gigabytes de tensores ficam no sistema de arquivos (`.hpkia` com `mmap`).

### 7.2. Modelo Lógico / Relacional

```mermaid
erDiagram
    HARDWARE_PROFILES ||--o{ INFERENCE_SESSIONS : hosts
    HARDWARE_PROFILES ||--o{ BENCHMARK_RUNS : measures
    MODEL_SOURCES ||--o{ CARTRIDGE_ARTIFACTS : produces
    MODEL_SOURCES ||--o{ OPTIMIZATION_JOBS : triggers
    CARTRIDGE_ARTIFACTS ||--o{ OPTIMIZATION_JOBS : outputs
    CARTRIDGE_ARTIFACTS ||--o{ BENCHMARK_RUNS : evaluates
    CARTRIDGE_ARTIFACTS ||--o{ INFERENCE_SESSIONS : serves

    HARDWARE_PROFILES {
        text id PK
        text gpu_name
        text vendor
        text os_driver_mode
        int vram_total_mb
        int vram_usable_mb
        datetime detected_at
    }
    MODEL_SOURCES {
        text id PK
        text source_uri
        text arch
        int block_count
        int hidden_dim
        text sha256
        text local_path
        bigint size_bytes
    }
    CARTRIDGE_ARTIFACTS {
        text id PK
        text source_id FK
        text model_alias
        text profile
        int has_v11_gptq
        int kd_steps
        text format_version
        text file_path
        bigint file_size_bytes
        text sha256
        datetime created_at
    }
    OPTIMIZATION_JOBS {
        text id PK
        text source_id FK
        text cartridge_id FK
        text status
        text stages_json
        text error_message
        real duration_sec
        datetime started_at
        datetime finished_at
    }
    INFERENCE_SESSIONS {
        text id PK
        text cartridge_id FK
        text hardware_id FK
        int negotiated_max_seq
        text negotiated_kv_dtype
        text prefill_mode
        int cuda_free_mb
        real avg_ttft_ms
        real avg_decode_tps
        datetime started_at
    }
    BENCHMARK_RUNS {
        text id PK
        text cartridge_id FK
        text hardware_id FK
        text suite_name
        real humaneval_pass1
        real gsm8k_em
        real ruler8k_score
        real prefill_512_tps
        real decode_tps
        text raw_report_json
        datetime created_at
    }
```

---

## 8. Struct dos Dados em Go

Entidades principais em `internal/domain/`:

```go
package domain

import "time"

type GPUVendor string

const (
	VendorNVIDIA GPUVendor = "nvidia"
	VendorAMD    GPUVendor = "amd"
	VendorCPU    GPUVendor = "cpu"
)

type CompressionProfile string

const (
	ProfileP1      CompressionProfile = "p1"
	ProfileP2      CompressionProfile = "p2"
	ProfileP3B     CompressionProfile = "p3b"
	ProfileP3BPlus CompressionProfile = "p3b_plus"
	ProfileP3C     CompressionProfile = "p3c"
	ProfileMoEAsym CompressionProfile = "moe_asym"
)

type PrefillMode string

const (
	PrefillAuto     PrefillMode = "auto"
	PrefillFull     PrefillMode = "full"
	PrefillChunk512 PrefillMode = "chunk512"
)

// HardwareSnapshot representa o estado real da GPU onde o runtime irá operar.
type HardwareSnapshot struct {
	ID           string    `json:"id" db:"id"`
	GPUName      string    `json:"gpu_name" db:"gpu_name"`
	Vendor       GPUVendor `json:"vendor" db:"vendor"`
	OSDriverMode string    `json:"os_driver_mode" db:"os_driver_mode"` // "windows_wddm" | "linux_headless"
	VRAMTotalMB  int       `json:"vram_total_mb" db:"vram_total_mb"`
	VRAMFreeMB   int       `json:"vram_free_mb" db:"vram_free_mb"`
	VRAMUsableMB int       `json:"vram_usable_mb" db:"vram_usable_mb"`
	DetectedAt   time.Time `json:"detected_at" db:"detected_at"`
}

// ModelSource descreve o modelo bruto ingerido (HF, Ollama blob ou GGUF local).
type ModelSource struct {
	ID         string `json:"id" db:"id"`
	SourceURI  string `json:"source_uri" db:"source_uri"`
	Arch       string `json:"arch" db:"arch"` // "qwen2", "qwen3", "qwen2moe"
	BlockCount int    `json:"block_count" db:"block_count"`
	HiddenDim  int    `json:"hidden_dim" db:"hidden_dim"`
	SHA256     string `json:"sha256" db:"sha256"`
	LocalPath  string `json:"local_path" db:"local_path"`
	SizeBytes  int64  `json:"size_bytes" db:"size_bytes"`
}

// TensorIndexEntry mapeia um bloco no payload binário do arquivo .hpkia (v2.0/v3.0).
type TensorIndexEntry struct {
	Name string `json:"name"`
	Kind string `json:"kind"` // "f32", "fp8", "rvq_g4_l3", "rvq_g8_l2", "rvq_g8_l3", "rvq_g8_l4", "gguf_8"
	Rows int    `json:"rows"`
	Cols int    `json:"cols"`
	Off  int64  `json:"off"`
	Len  int64  `json:"len"`
}

// CartridgeArtifact representa um modelo já convertido pronto para consumo.
type CartridgeArtifact struct {
	ID            string             `json:"id" db:"id"`
	SourceID      string             `json:"source_id" db:"source_id"`
	ModelAlias    string             `json:"model_alias" db:"model_alias"` // ex.: "qwen3:14b-p3c"
	Profile       CompressionProfile `json:"profile" db:"profile"`
	HasV11GPTQ    bool               `json:"has_v11_gptq" db:"has_v11_gptq"`
	KDSteps       int                `json:"kd_steps" db:"kd_steps"`
	FormatVersion string             `json:"format_version" db:"format_version"` // "2.0"
	FilePath      string             `json:"file_path" db:"file_path"`
	FileSizeBytes int64              `json:"file_size_bytes" db:"file_size_bytes"`
	SHA256        string             `json:"sha256" db:"sha256"`
	CreatedAt     time.Time          `json:"created_at" db:"created_at"`
}

// OptimizationSpec parametriza os estágios modulares de otimização.
type OptimizationSpec struct {
	Profile       CompressionProfile `json:"profile"`
	EnableV11GPTQ bool               `json:"enable_v11_gptq"`
	KDSteps       int                `json:"kd_steps"`
	KDTrainFrom   int                `json:"kd_train_from"` // -1 = auto conforme VRAM
	KDLearningRate float64           `json:"kd_lr"`
	OutputPath    string             `json:"output_path"`
}

// RuntimePlan guarda o plano negociado pela política Hardware-Aware (+ overrides).
type RuntimePlan struct {
	CartridgePath string      `json:"cartridge_path"`
	MaxSeq        int         `json:"max_seq"`
	KVDType       string      `json:"kv_dtype"`     // "fp8" | "bf16"
	PrefillMode   PrefillMode `json:"prefill_mode"` // "full" | "chunk512"
	MoEDynThresh  float64     `json:"moe_dyn_thresh"`
	DraftPath     string      `json:"draft_path,omitempty"`
	DraftK        int         `json:"draft_k,omitempty"`
	EstFreeMB     int         `json:"est_free_mb"`
}

// GenerationParams controla inferência explícita por requisição (CLI / OpenAI / Ollama).
type GenerationParams struct {
	MaxTokens     int      `json:"max_tokens"`
	Temperature   float64  `json:"temperature"`
	TopP          float64  `json:"top_p"`
	TopK          int      `json:"top_k"`
	RepeatPenalty float64  `json:"repeat_penalty"`
	Stop          []string `json:"stop,omitempty"`
	ThinkingMode  string   `json:"thinking_mode,omitempty"` // "auto" | "on" | "off"
	Seed          int64    `json:"seed,omitempty"`
}

// OptimizationJob rastreia o estado persistido da esteira de conversão/destilação.
type OptimizationJob struct {
	ID           string    `json:"id" db:"id"`
	SourceID     string    `json:"source_id" db:"source_id"`
	CartridgeID  string    `json:"cartridge_id" db:"cartridge_id"`
	Status       string    `json:"status" db:"status"` // "pending" | "running" | "succeeded" | "failed"
	StagesJSON   string    `json:"stages_json" db:"stages_json"`
	ErrorMessage string    `json:"error_message" db:"error_message"`
	DurationSec  float64   `json:"duration_sec" db:"duration_sec"`
	StartedAt    time.Time `json:"started_at" db:"started_at"`
	FinishedAt   time.Time `json:"finished_at" db:"finished_at"`
}

// BenchmarkResult armazena o relatório JSON padronizado de validação (Apache 2.0).
type BenchmarkResult struct {
	ID            string    `json:"id" db:"id"`
	CartridgeID   string    `json:"cartridge_id" db:"cartridge_id"`
	HardwareID    string    `json:"hardware_id" db:"hardware_id"`
	SuiteName     string    `json:"suite_name" db:"suite_name"`
	HumanEvalP1   float64   `json:"humaneval_pass1" db:"humaneval_pass1"`
	GSM8KEM       float64   `json:"gsm8k_em" db:"gsm8k_em"`
	RULER8KScore  float64   `json:"ruler8k_score" db:"ruler8k_score"`
	Prefill512TPS float64   `json:"prefill_512_tps" db:"prefill_512_tps"`
	DecodeTPS     float64   `json:"decode_tps" db:"decode_tps"`
	RawReportJSON string    `json:"raw_report_json" db:"raw_report_json"`
	CreatedAt     time.Time `json:"created_at" db:"created_at"`
}
```

---

## 9. Contratos das Interfaces dos Serviços (*Ports*)

Contratos em `internal/application/ports/` desacoplando a lógica de negócio dos adaptadores externos:

```go
package ports

import (
	"context"
	"hpkia/internal/domain"
)

// ModelDownloaderPort abstrai Hugging Face, Ollama blobs e arquivos locais.
type ModelDownloaderPort interface {
	ResolveAndFetch(ctx context.Context, sourceURI string, destDir string) (domain.ModelSource, error)
}

// HardwareProbePort sonda GPU (CUDA/ROCm), sistema operacional e VRAM livre real.
type HardwareProbePort interface {
	Inspect(ctx context.Context) (domain.HardwareSnapshot, error)
}

// EngineWorkerPort abstrai o motor GPU (v2.0 Python/Triton hoje; v3.0 C++/CUDA no futuro).
type EngineWorkerPort interface {
	Pack(ctx context.Context, src domain.ModelSource, spec domain.OptimizationSpec) (domain.CartridgeArtifact, error)
	DistillKD(ctx context.Context, src domain.ModelSource, cartridge domain.CartridgeArtifact, spec domain.OptimizationSpec) (domain.CartridgeArtifact, error)
	StartRuntime(ctx context.Context, plan domain.RuntimePlan) (activeFreeMB int, err error)
	GenerateStream(ctx context.Context, prompt string, params domain.GenerationParams, onToken func(tok string, done bool) error) error
	RunBenchmark(ctx context.Context, cartridge domain.CartridgeArtifact, suite string) (domain.BenchmarkResult, error)
	Shutdown(ctx context.Context) error
}

// CartridgeRepositoryPort persiste e consulta modelos e cartuchos no banco.
type CartridgeRepositoryPort interface {
	UpsertSource(ctx context.Context, src domain.ModelSource) error
	SaveCartridge(ctx context.Context, c domain.CartridgeArtifact) error
	FindByAliasOrSource(ctx context.Context, alias string, profile domain.CompressionProfile) (*domain.CartridgeArtifact, error)
	ListCartridges(ctx context.Context) ([]domain.CartridgeArtifact, error)
}

// JobRepositoryPort registra histórico de execuções de empacotamento/KD e sessões.
type JobRepositoryPort interface {
	SaveHardware(ctx context.Context, hw domain.HardwareSnapshot) error
	CreateJob(ctx context.Context, job domain.OptimizationJob) error
	UpdateJob(ctx context.Context, job domain.OptimizationJob) error
	RecordBenchmark(ctx context.Context, res domain.BenchmarkResult) error
}
```

---

## 10. Criação do Banco de Dados

Schema inicial (`migrations/001_initial_schema.up.sql`) compatível com **SQLite (WAL)** e **PostgreSQL**:

```sql
-- 001_initial_schema.up.sql

CREATE TABLE IF NOT EXISTS hardware_profiles (
    id              TEXT PRIMARY KEY,
    gpu_name        TEXT NOT NULL,
    vendor          TEXT NOT NULL CHECK (vendor IN ('nvidia', 'amd', 'cpu')),
    os_driver_mode  TEXT NOT NULL,
    vram_total_mb   INTEGER NOT NULL,
    vram_usable_mb  INTEGER NOT NULL,
    detected_at     TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_sources (
    id              TEXT PRIMARY KEY,
    source_uri      TEXT NOT NULL UNIQUE,
    arch            TEXT NOT NULL,
    block_count     INTEGER NOT NULL,
    hidden_dim      INTEGER NOT NULL,
    sha256          TEXT NOT NULL,
    local_path      TEXT NOT NULL,
    size_bytes      INTEGER NOT NULL,
    created_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS cartridge_artifacts (
    id              TEXT PRIMARY KEY,
    source_id       TEXT NOT NULL REFERENCES model_sources(id) ON DELETE CASCADE,
    model_alias     TEXT NOT NULL,
    profile         TEXT NOT NULL CHECK (profile IN ('p1', 'p2', 'p3b', 'p3b_plus', 'p3c', 'moe_asym')),
    has_v11_gptq    INTEGER NOT NULL DEFAULT 0,
    kd_steps        INTEGER NOT NULL DEFAULT 0,
    format_version  TEXT NOT NULL DEFAULT '2.0',
    file_path       TEXT NOT NULL UNIQUE,
    file_size_bytes INTEGER NOT NULL,
    sha256          TEXT NOT NULL,
    created_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_cartridge_alias_profile
    ON cartridge_artifacts(model_alias, profile, kd_steps);

CREATE TABLE IF NOT EXISTS optimization_jobs (
    id              TEXT PRIMARY KEY,
    source_id       TEXT NOT NULL REFERENCES model_sources(id) ON DELETE CASCADE,
    cartridge_id    TEXT REFERENCES cartridge_artifacts(id) ON DELETE SET NULL,
    status          TEXT NOT NULL CHECK (status IN ('pending', 'running', 'succeeded', 'failed')),
    stages_json     TEXT NOT NULL,
    error_message   TEXT NOT NULL DEFAULT '',
    duration_sec    REAL NOT NULL DEFAULT 0,
    started_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at     TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON optimization_jobs(status, started_at DESC);

CREATE TABLE IF NOT EXISTS inference_sessions (
    id                  TEXT PRIMARY KEY,
    cartridge_id        TEXT NOT NULL REFERENCES cartridge_artifacts(id) ON DELETE CASCADE,
    hardware_id         TEXT NOT NULL REFERENCES hardware_profiles(id) ON DELETE CASCADE,
    negotiated_max_seq  INTEGER NOT NULL,
    negotiated_kv_dtype TEXT NOT NULL CHECK (negotiated_kv_dtype IN ('fp8', 'bf16')),
    prefill_mode        TEXT NOT NULL CHECK (prefill_mode IN ('full', 'chunk512')),
    cuda_free_mb        INTEGER NOT NULL,
    avg_ttft_ms         REAL NOT NULL DEFAULT 0,
    avg_decode_tps      REAL NOT NULL DEFAULT 0,
    started_at          TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS benchmark_runs (
    id              TEXT PRIMARY KEY,
    cartridge_id    TEXT NOT NULL REFERENCES cartridge_artifacts(id) ON DELETE CASCADE,
    hardware_id     TEXT NOT NULL REFERENCES hardware_profiles(id) ON DELETE CASCADE,
    suite_name      TEXT NOT NULL,
    humaneval_pass1 REAL NOT NULL DEFAULT 0,
    gsm8k_em        REAL NOT NULL DEFAULT 0,
    ruler8k_score   REAL NOT NULL DEFAULT 0,
    prefill_512_tps REAL NOT NULL DEFAULT 0,
    decode_tps      REAL NOT NULL DEFAULT 0,
    raw_report_json TEXT NOT NULL,
    created_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_bench_cartridge ON benchmark_runs(cartridge_id, created_at DESC);
```

---

## 11. Caso de Uso

Implementação concreta em `internal/application/usecases/ensure_and_serve.go` orquestrando **Ingestão -> Otimização Modular -> Negociação *Hardware-Aware* (`>= 400 MB -> Full`, `< 400 MB -> Chunk512`) -> Boot do Worker GPU**:

```go
package usecases

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"hpkia/internal/application/ports"
	"hpkia/internal/domain"
)

type ServeRequest struct {
	ModelAlias      string
	SourceURI       string                    // ex.: "hf://Qwen/Qwen3-14B-GGUF:Qwen3-14B-Q4_K_M.gguf"
	Profile         domain.CompressionProfile // vazio = negociado automaticamente pela VRAM
	EnableV11       bool
	KDSteps         int                       // 0 = pula V12 KD
	MaxSeqOverride  int                       // 0 = negociação automática Hardware-Aware
	KVDTypeOverride string                    // "" = auto ("fp8")
	PrefillOverride domain.PrefillMode        // "" ou "auto" = regra >= 400 MB
	DraftPath       string                    // opcional para speculative decoding
	ModelsDir       string
}

type EnsureAndServeUseCase struct {
	downloader ports.ModelDownloaderPort
	hwProbe    ports.HardwareProbePort
	worker     ports.EngineWorkerPort
	cartridges ports.CartridgeRepositoryPort
	jobs       ports.JobRepositoryPort
}

func NewEnsureAndServeUseCase(
	dl ports.ModelDownloaderPort,
	hw ports.HardwareProbePort,
	wk ports.EngineWorkerPort,
	cr ports.CartridgeRepositoryPort,
	jr ports.JobRepositoryPort,
) *EnsureAndServeUseCase {
	return &EnsureAndServeUseCase{
		downloader: dl, hwProbe: hw, worker: wk, cartridges: cr, jobs: jr,
	}
}

func (uc *EnsureAndServeUseCase) Execute(ctx context.Context, req ServeRequest) (domain.RuntimePlan, error) {
	// 1. Sondar GPU e registrar perfil de hardware
	hw, err := uc.hwProbe.Inspect(ctx)
	if err != nil {
		return domain.RuntimePlan{}, fmt.Errorf("hardware probe failed: %w", err)
	}
	if err := uc.jobs.SaveHardware(ctx, hw); err != nil {
		return domain.RuntimePlan{}, err
	}

	// 2. Definir perfil padrão Hardware-Aware caso omitido
	profile := req.Profile
	if profile == "" {
		if hw.VRAMFreeMB >= 6500 {
			profile = domain.ProfileP3C
		} else {
			profile = domain.ProfileP3BPlus
		}
	}

	// 3. Verificar se cartucho compatível já existe no catálogo e em disco
	cartridge, err := uc.cartridges.FindByAliasOrSource(ctx, req.ModelAlias, profile)
	if err != nil {
		return domain.RuntimePlan{}, err
	}
	if cartridge != nil {
		if _, statErr := os.Stat(cartridge.FilePath); statErr != nil {
			cartridge = nil // arquivo ausente em disco: reconstruir
		}
	}

	// 4. Se não existir, executar Ingestão + Otimização Modular (Base + V11/V12 opcionais)
	if cartridge == nil {
		src, err := uc.downloader.ResolveAndFetch(ctx, req.SourceURI, filepath.Join(req.ModelsDir, "raw"))
		if err != nil {
			return domain.RuntimePlan{}, fmt.Errorf("ingest failed: %w", err)
		}
		if err := uc.cartridges.UpsertSource(ctx, src); err != nil {
			return domain.RuntimePlan{}, err
		}

		trainFrom := 0
		if src.BlockCount >= 40 && hw.VRAMFreeMB < 10000 {
			trainFrom = src.BlockCount - 16 // congela prefixo em 8 GB (ex.: blk.32..47 no 14B)
		}
		spec := domain.OptimizationSpec{
			Profile:        profile,
			EnableV11GPTQ:  req.EnableV11 || (src.HiddenDim <= 2048 && profile == domain.ProfileP3C),
			KDSteps:        req.KDSteps,
			KDTrainFrom:    trainFrom,
			KDLearningRate: 0.002,
			OutputPath:     filepath.Join(req.ModelsDir, "cartridges", fmt.Sprintf("%s_%s.hpkia", req.ModelAlias, profile)),
		}

		stagesBytes, _ := json.Marshal(spec)
		job := domain.OptimizationJob{
			ID: fmt.Sprintf("job_%d", time.Now().UnixNano()), SourceID: src.ID,
			Status: "running", StagesJSON: string(stagesBytes), StartedAt: time.Now(),
		}
		_ = uc.jobs.CreateJob(ctx, job)

		t0 := time.Now()
		built, err := uc.worker.Pack(ctx, src, spec)
		if err == nil && spec.KDSteps > 0 {
			built, err = uc.worker.DistillKD(ctx, src, built, spec)
		}
		job.FinishedAt = time.Now()
		job.DurationSec = time.Since(t0).Seconds()
		if err != nil {
			job.Status = "failed"
			job.ErrorMessage = err.Error()
			_ = uc.jobs.UpdateJob(ctx, job)
			return domain.RuntimePlan{}, fmt.Errorf("optimization pipeline failed: %w", err)
		}
		built.ModelAlias = req.ModelAlias
		if err := uc.cartridges.SaveCartridge(ctx, built); err != nil {
			return domain.RuntimePlan{}, err
		}
		job.Status = "succeeded"
		job.CartridgeID = built.ID
		_ = uc.jobs.UpdateJob(ctx, job)
		cartridge = &built
	}

	// 5. Negociar parâmetros Hardware-Aware (KV + contexto + regra Full vs Chunk512)
	plan := negotiateRuntimePlan(hw, *cartridge, req)

	// 6. Subir worker GPU (v2.0 Triton hoje / v3.0 C++ no futuro) com os ajustes finais
	activeFreeMB, err := uc.worker.StartRuntime(ctx, plan)
	if err != nil {
		return domain.RuntimePlan{}, fmt.Errorf("start runtime failed: %w", err)
	}
	plan.EstFreeMB = activeFreeMB
	return plan, nil
}

func negotiateRuntimePlan(hw domain.HardwareSnapshot, c domain.CartridgeArtifact, req ServeRequest) domain.RuntimePlan {
	cartMB := int(c.FileSizeBytes / (1024 * 1024))
	availAfterWeights := hw.VRAMFreeMB - cartMB

	kvDType := req.KVDTypeOverride
	if kvDType == "" {
		kvDType = "fp8"
	}
	maxSeq := req.MaxSeqOverride
	if maxSeq <= 0 {
		switch {
		case availAfterWeights >= 2500:
			maxSeq = 8192
		case availAfterWeights >= 700:
			maxSeq = 2048
		default:
			maxSeq = 1024
		}
	}

	// Regra determinística: prefill Full (170 MB) se sobrarem >= 400 MB após pesos + KV; caso contrário Chunk512 (17 MB)
	prefill := req.PrefillOverride
	if prefill == "" || prefill == domain.PrefillAuto {
		estKVMB := (maxSeq * 80) / 1024 // ~160 MB em 2K FP8 para 14B
		if availAfterWeights-estKVMB >= 400 {
			prefill = domain.PrefillFull
		} else {
			prefill = domain.PrefillChunk512
		}
	}

	// MoE pós-KD opera em Top-4 completo (dyn0) para proteger raciocínio multi-passo
	dynThresh := -1.0
	if c.Profile == domain.ProfileMoEAsym && c.KDSteps == 0 {
		dynThresh = 0.04
	}

	return domain.RuntimePlan{
		CartridgePath: c.FilePath,
		MaxSeq:        maxSeq,
		KVDType:       kvDType,
		PrefillMode:   prefill,
		MoEDynThresh:  dynThresh,
		DraftPath:     req.DraftPath,
		EstFreeMB:     availAfterWeights,
	}
}
```
