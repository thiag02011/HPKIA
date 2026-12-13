# HPKIA v3.0 Native (`hpkia-v3-native`) — Motor CUDA Zero-Python / Zero-Triton

Motor nativo **`HPKIA v3.0`** em **Go + CUDA Driver API** (Windows `nvcuda.dll` / `nvrtc64_120_0.dll` / `cublas64_12.dll` com **zero CGO**, e Linux `libcuda.so.1` / `libnvrtc.so.12` / `libcublas.so.12` via `dlopen`/`-ldl` com `CGO_ENABLED=1`), compilado como executável único **`hpkia-worker-v3`** (`~4,6 MB`) — **zero Python, zero Triton e zero Visual Studio/CMake** em tempo de execução.

100% compatível binariamente com os cartuchos **`.hpkia v2.0`**, com detecção automática de *Compute Capability* (`compute_70` a `compute_90`, cobrindo de V100/RTX 20/30 até RTX 40/50 e L4/A100/H100), e *drop-in* para o Control Plane Go [`../hpkia-v2.1-node/`](../hpkia-v2.1-node/) via `--worker-bin`.

---

## Principais Recursos da `v3.0`

- **Armazenamento `24-bit` nativo (`rvq_g8_l3`) e `16-bit` (`rvq_g8_l2`):** elimina o *padding* `int32` da `v2.0`, economizando **`-414 MB` a `-839 MB`** de VRAM real em modelos `14B`.
- **`CUDAGraph` no Decode `M=1`:** captura todas as camadas Transformer + `output_norm` + `lm_head` + `argmax` em **1 único `cuGraphLaunch`** por token (`dPos` dinâmico na GPU), eliminando o overhead de lançamento do Windows WDDM.
- **Prefill em Lote via `cublas64_12.dll` (Tensor Cores BF16):** inicialização *lazy* após alocação do KV-Cache, com fatiamento adaptativo automático (`full` → `chunk2048` → `chunk1024` → `chunk512` → `token`) conforme VRAM livre.
- **Otimizações de 2ª Rodada nos Kernels `.cu` (`0 bytes` de *local spill* auditado por TDD):**
  - **PTX FP8 nativo (`SM >= 8.9`):** `cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16` (2 pesos FP8/instrução no silício Ada/Hopper/Blackwell; fallback software portátil automático em GPUs anteriores).
  - **Multi-Row `4` linhas/warp (`16` linhas/bloco)** + alto *Memory-Level Parallelism* (`__ldcs` paralelos + `uint4`) em **todos** os GEMVs (`rvq_g8_l2/l3/l4`, `rvq_g4`, `fp8_gemv`), com guarda `N % 4 != 0` e alinhamento estrito de `16 bytes` no upload.
  - **Fusões de kernels:** `AddResidual + RMSNorm + FWHT128` e `SiLU*Mul + FWHT128` (cortando `120` kernels/token em `14B` e `~680 MB` de tráfego no prefill `512t`).
  - **RoPE `cos`/`sin` LUT pré-computada na VRAM** + **KV-Cache vetorizado** (`uint2` em `BF16` / `uint32_t` em `FP8`).
- **Blindagem contra corrupção e OOM:** validação estrita de cabeçalho/geometria/offsets, rollback automático de VRAM em erro de `Load()` (zero leaks) e guarda contra buffers truncados em todos os formatos de embedding GGUF.

---

## Resultados Validados na RTX 5060 (8 GB VRAM / Windows 11 WDDM)

Comparativo real medido na mesma GPU entre **`v2.0` (Python/Triton)**, **`Ollama` (`llama.cpp Q4_K_M`)** e **`v3.0` Nativo (`hpkia-worker-v3.exe`)**:

| Modelo / Perfil | Contexto & KV (`v3.0`) | Prefill `~512t` (`v2.0`) | **Prefill `~502t` (`v3.0`)** | Decode (`v2.0`) | Decode (`Ollama Q4_K_M`) | **Decode (`v3.0` CUDAGraph)** | **Ganho Decode vs `v2.0`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B p2`** | `8192 / BF16` (`6419 MB` livre) | — | **`11.008,5 tok/s`** (`0,046s`) | — | — | **`472,03 tok/s`** | — |
| **`Qwen2.5-3B p2`** | `8192 / BF16` (`4431 MB` livre) | `1.382 tok/s` | **`2.953,8 tok/s`** (`0,170s`) | `65,18 tok/s` | `109,58 tok/s` | **`129,97 tok/s`** | **`+99,4%` (`1,99×`)** *(+18,6% vs Ollama)* |
| **`Qwen2.5-7B p2`** | `8192 / BF16` (`698 MB` livre) | `664,1 tok/s` | **`1.674,0 tok/s`** (`0,300s`) | `31,50 tok/s` | `60,66 tok/s` | **`65,83 tok/s`** | **`+109,0%` (`2,09×`)** *(+8,5% vs Ollama)* |
| **`Qwen3-14B p3d`** | **`8192 / BF16`** (`658 MB` livre) | `943,5 tok/s` | **`675,6–720,4 tok/s`** | `31,71–32,29 tok/s` | — | **`34,00–36,08 tok/s`** | **`+10,2%` a `+13,8%`** |
| **`Qwen3-14B p3d_plus`** | **`8192 / FP8`** (`643 MB` livre) | `917,5 tok/s` | **`702,3 tok/s`** (`0,715s`) | `29,03 tok/s` | — | **`32,70–34,07 tok/s`** | **`+12,6%` a `+17,4%`** |
| **`Qwen3-14B p3c`** | `256 / FP8` (`190 MB` livre) | `623,1 tok/s` | **`155,4 tok/s`** (`224t`) | `24,65 tok/s` | — | **`31,43–33,19 tok/s`** | **`+27,5%` a `+34,6%`** |

---

## Compilação, Testes TDD e Uso

### 1. Rodar a suíte TDD completa (mocks + auditoria de registradores + paridade GPU)
```powershell
cd native_driver
go test -v -cover -count=1 ./...
```

| Pacote | Cobertura TDD | Escopo |
| :--- | :---: | :--- |
| `internal/worker` | **`98,6%`** | Protocolo NDJSON, telemetria `v3`, streaming, erros e BOM |
| `internal/bpe` | **`92,2%`** | Tokenizador GPT-2 BPE byte-level e `EOS` |
| `internal/pagedkv` | **`89,5%`** | Blocos físicos `16t`, refcount e `ForkPrefix` |
| `internal/embd` | **`89,0%`** | `bf16`/`f32`/`fp16`/`Q5_0`/`Q8_0`/`Q4_K`/`Q6_K` + guardas de truncamento |
| `internal/runtime` | **`82,5%`** | 13 casos de corrupção, OOM, `16B` align, `p2`/`p3d`/`p3c`, `0 spill` e paridade GPU (`N%4!=0`) |
| `internal/cuda` | **`75,1%`** | `nvcuda.dll`, NVRTC, `CUDAGraph`, `cuBLAS`, eventos e atributos de kernel |

### 2. Compilar o worker nativo (`Windows` zero-CGO ou `Linux` via `dlopen`)
```powershell
# Windows (zero-CGO, resolve CUDA_PATH / Program Files CUDA v12* / PATH automaticamente)
cd native_driver
go build -o hpkia-worker-v3.exe ./cmd/hpkia-worker-v3
```
```bash
# Linux (Colab L4/A100, Ubuntu/Debian — usa cgo apenas para dlopen/-ldl, zero headers CUDA)
cd native_driver
CGO_ENABLED=1 go build -o hpkia-worker-v3 ./cmd/hpkia-worker-v3
```

### 3. Executar acoplado ao Control Plane `v2.1` (OpenAI `/v1/*` + Ollama `/api/*`)
```powershell
cd ..\hpkia-v2.1-node
.\hpkia.exe serve --addr 127.0.0.1:11435 --scan-dir "..\cartridges" --worker-bin "..\hpkia-v3-native\native_driver\hpkia-worker-v3.exe"
```
*(Opcional: defina `HPKIA_CUDA_DIR` ou passe `--nvrtc-dir` se `nvrtc64_120_0.dll`/`libnvrtc.so.12` estiver em um diretório fora do `CUDA_PATH`/`PATH`.)*

---

## Estrutura do Repositório

```text
hpkia-v3-native/
├── include/hpkia/           # compat_gpu.cuh (PTX FP8 SM89+ & fallback) + headers C++20/HIP
├── src/kernels/             # Kernels CUDA/HIP (.cu):
│   ├── fwht128_rmsnorm.cu   #   Fused RMSNorm+FWHT128, AddRes+RMS+FWHT, SiLU*Mul+FWHT128
│   ├── rvq_gemv_24bit.cu    #   Multi-row 4x RVQ G=8 L3 (24-bit) & L2 (16-bit)
│   ├── rvq_extra_gemv.cu    #   Multi-row 4x FP8 (uint4 + PTX FP8), RVQ G=4, RVQ G=8 L4
│   ├── transformer_ops.cu   #   RoPE LUT, QK-Norm, KV vetorizado (uint2/uint32), Argmax GPU
│   ├── prefill_ops.cu       #   Dequantização vetorizada + atenção causal em lote p/ cuBLAS
│   └── paged_flash_decode.cu#   PagedAttention GQA (16t/bloco)
├── native_driver/           # Driver Go zero-Python/zero-CGO + suíte TDD completa
│   ├── cmd/hpkia-worker-v3/ #   Binário drop-in hpkia-worker-v3.exe
│   └── internal/            #   cuda, runtime (DenseEngine + DriverAPI), embd, bpe, pagedkv, worker
└── CHANGELOG.md             # Histórico de versões (v3.0 -> v3.2.2)
```
