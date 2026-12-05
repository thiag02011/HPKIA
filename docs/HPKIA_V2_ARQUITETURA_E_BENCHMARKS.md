# Arquitetura Assimétrica `.hpkia v2`: Inferência e Destilação In-GPU de LLMs 14B/MoE em 8 GB VRAM

Documento técnico consolidado do motor **`.hpkia v2`** (evolução GPU do projeto **HyperPack V3K**), cobrindo o modelo de quantização residual assimétrica pós-Hadamard (compatível com **`Qwen2.5`**, **`Qwen3`** com `QK-Norm` e **`Qwen1.5-MoE`**), a análise *Roofline* dos kernels Triton `M=1` e Prefill acelerado (`Full` / `Chunk512`) na **NVIDIA GeForce RTX 5060 (8 GB GDDR7 / Windows WDDM)**, os benchmarks comparativos frente a `GGUF Q4_K_M`, o pipeline de calibração e destilação local (**GPTQ-RVQ + V12 KD**) e guia de perfis.

> **Referência Histórica:** O registro cronológico completo dos experimentos intermediários (da prova de conceito Go `V3K-SoA` e `.hpllm` até o `.hpkia v2`) foi originalmente documentado em `RESULTADOS_LLM_TINYSOA.md` (ciclo de pesquisa anterior à unificação na `v2.0`).

---

## 1. Arquitetura Assimétrica e Análise *Roofline*

### 1.1. Por que o formato `.hpkia v2` existe

Em GPUs de consumo com **8 GB de VRAM** sob **Windows WDDM** (`8.151 MiB` físicos, dos quais ~`750–1.000 MB` são reservados pelo compositor DWM e pelo sistema, deixando **`~7.031 MB` úteis**), formatos uniformes de 4 bits como `GGUF Q4_K_M` (~`9,0 GB` no `Qwen2.5-14B` e `9,49 GB` no `Qwen1.5-MoE-A2.7B`) excedem a memória residente e sofrem *spill* pela interface PCIe (`9,07 tok/s`). Por outro lado, comprimir toda a rede uniformemente para `2,125 bpw` (`G=8 L2*`) degrada severamente a geração de código e o raciocínio multi-passo.

O formato **`.hpkia v2`** resolve esse impasse aplicando **alocação mista assimétrica de bits no domínio ortogonal `FWHT128`** (Transformada Rápida de Walsh-Hadamard em blocos de 128 canais + normalização por canal `s_k` e por bloco `r_blk`), distribuindo o orçamento de bits exatamente onde o erro numérico causa maior impacto espectral ou amplificação entre camadas:

```mermaid
flowchart LR
    X["Entrada x (BF16)"] -->|"RMSNorm + FWHT128"| XR["x_rot = H128^T x"]

    subgraph ATN ["Atenção e KV-Cache"]
        direction TB
        QKV["Q, K, V, O"]
        KV["KV-Cache"]
    end

    subgraph EDGE ["Gargalos Estruturais (14B)"]
        direction TB
        B0["blk.0 (Camada 0)"]
        HEAD["lm_head (output.weight)"]
    end

    subgraph MLP ["Projeções MLP / Experts"]
        direction TB
        GU["ffn_gate / ffn_up (blk.1..47) ou Cold Experts"]
        DOWN["ffn_down (p3c) ou Top-20 Hot Experts (MoE)"]
        SHEXP["Shared Expert + Router (MoE)"]
    end

    XR --> QKV
    QKV --> KV
    XR --> B0
    B0 --> GU
    GU -->|"SwiGLU = SiLU(gate) * up"| DOWN
    XR --> SHEXP
    DOWN --> HEAD
    SHEXP --> HEAD
```

#### Mapa de Alocação Assimétrica por Componente

| Componente | Modelo Denso (`14B p3b+` / `p3c`) | Modelo Esparso (`Qwen1.5-MoE-A2.7B` Assimétrico) | Motivação Matemática e Estatística |
| :--- | :--- | :--- | :--- |
| **KV-Cache** | **`FP8` (`e4m3fn`, `8 bpw`)** | **`FP8` (`e4m3fn`, `8 bpw`)** | Corta a memória de contexto pela metade (`8.256` tokens em `805 MB` no `14B`) preservando **`100%` no RULER 8K**. |
| **Atenção (`Q, K, V, O`)** | **`RVQ G=4 L3` (`6,125 bpw`)** *(ou `FP8` no `3B/7B p2`)* | **`FP8` (`e4m3fn`, `8 bpw`)** | Preserva a geometria das chaves/queries para atenção de longo alcance. No `14B`, `G=4 L3` economiza ~`200 MB` críticos frente a `FP8` sem perder *retrieval*. |
| **`Shared Expert` & `Router`** | *(N/A)* | **Shared: `FP8` (`8 bpw`) / Router: `BF16/FP32`** | O *Shared Expert* (`dim=5632`) atua em 100% dos tokens ancorando a distribuição residual; quantizar o roteador (`~2,9M` params) corrompe a seleção `Top-4`. |
| **`blk.0` & `lm_head`** | **`G=8 L4` (`4,125 bpw`)** (`p3b+` e `p3c`) | **`lm_head` em `FP8` (`8 bpw`)** | **Amplificação de erro:** desvios em `blk.0` propagam-se e multiplicam-se pelas **48 camadas** seguintes do `14B`; desvios em `lm_head` (`152.064` linhas) distorcem diretamente a distribuição `softmax` dos logits. |
| **`ffn_down` (`blk.1..47`) / Hot Experts** | **`G=8 L3` (`3,125 bpw`)** no `p3c` (`L2*` no `p3b/p3b+`) | **`G=8 L3` (`3,125 bpw`)** nos **Top-20 Hot Experts** | **Outliers pós-SwiGLU:** após $\text{SiLU}(W_{\text{gate}}x) \odot W_{\text{up}}x$, surgem picos assimétricos de alta variância em `ffn_dim = 13.824`. Em `L2*`, o erro residual de `ffn_down` estrangula código (`50%` teto); `L3` recupera **`+40,0 p.p.`** no `HumanEval-40`. No MoE, os 20 experts quentes concentram **`54,5%`** das ativações roteadas. |
| **`ffn_gate` / `ffn_up` / Cold Experts** | **`G=8 L2*` (`2,125 bpw`)** | **`G=8 L2*` (`2,125 bpw`)** nos **40 Cold Experts** | Após `FWHT128` + `s_k`/`r_blk`, vetores 8D de peso exibem distribuição gaussiana isotrópica. `L2*` usa K-Means ponderado pela norma RMS das ativações rotacionadas ($H_{128}^T x$), reduzindo a matriz a `~0,27 B/peso`. |

> **Por que `FWHT128` + K-Means 8D em vez de dicionário de texto?** Experimentos prévios (`gpu_l1_l2_l3_bench.py`, `gpu_hybrid_u64_bench.py`) mostraram que pesos pós-Hadamard formam uma gaussiana isotrópica de entropia máxima — *n-grams* e caches locais (`L1/L2` de texto) perdem em taxa e latência, enquanto codebooks RVQ compactos de **`256 × 8` (`4 KB` por estágio)** cabem integralmente no cache L1/SMEM dos SMs e escalam com `1 codebook` por matriz sem ganho relevante por sub-blocos (`+0,01 a +0,27 dB` contra `+4,68 dB` ao adicionar `L3`).

---

### 1.2. Eficiência de Hardware (`M=1`): Kernel Triton `Multi-row BN=16/8`

Na **RTX 5060** (`272 GB/s` GDDR7 teóricos), o decode autoregressivo (`M=1`) no `.hpkia v2` desloca o regime de execução de puramente *memory-bound* (`BF16`: `2,00 B/peso`, `~1 op/B`) para *ALU/LSU-bound* (`0,26–0,39 B/peso` com lookups e escalas). Nos kernels iniciais com `BLOCK_N = 1` (1 linha de saída por CTA), a ocupação dos SMs e o reuso de entrada limitavam a banda efetiva da matriz `13824 × 5120` a **`59,1 GB/s` (`21,7%` da GDDR7)** em `G=8 L2*`.

O kernel campeão **`rvq_g8_multirow_kernel`** (prototipado em `bench_frente_a_sweep.py` / `hpkia_v2_engine.py` e consolidado em [`engine/v2_triton/kernels.py`](../engine/v2_triton/kernels.py)) resolveu o gargalo em **Triton puro**, sem nenhuma linha de CUDA C++ escrita à mão, através de quatro técnicas combinadas:

1. **Processamento `Multi-row` (`BLOCK_N = 16` para `L2*`, `BLOCK_N = 8` para `L3/L4`, `BLOCK_V8 = 64`):** cada CTA processa um bloco 2D `[BLOCK_N, BLOCK_V8]` com acesso coalescido aos índices empacotados `pk` (`uint16` para 2 estágios, `uint32` para 3–4 estágios).
2. **Compartilhamento de linha de `x_rot` e `s_k` (*Line-Sharing*):** o vetor de ativação rotacionada `xr` e as escalas de canal `sk` são carregados em `uint64` (4× `bf16` por transação) com máscara 1D e propagados em *broadcast* (`[None, :]`) para todas as `16` ou `8` linhas simultaneamente na Shared Memory / L1 e registradores, cortando em até **`16×`** as leituras redundantes de ativações.
3. **Decodificação direta em registradores via `bitcast` (`uint16 -> bfloat16`):** os codebooks `tl_i / th_i` (`256 × 4 bf16` = `2 KB` por metade) são lidos como `uint64` e desempacotados com deslocamentos de bits seguidos de `.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)`, evitando conversões caras `int8 -> fp32` (que derrubaram o teste `INT8` de `0,318 ms` para `0,505 ms`).
4. **Controle explícito de cache (`evict_first` / `evict_last`):** os índices `pk` em *streaming* recebem `eviction_policy="evict_first"` para não poluir a L1/L2, enquanto os codebooks de `4 KB`/estágio recebem `eviction_policy="evict_last"`, mantendo-os residentes no cache próximo aos SMs.

#### Resultado *Roofline* Medido na RTX 5060 (`272 GB/s` GDDR7)

| Kernel / Carga | Latência | Banda Efetiva | % Pico GDDR7 | Ganho vs `BN=1` | Observação |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`G=8 L2* BN=1`** *(baseline antigo)* | `0,318 ms` | `59,1 GB/s` | `21,7%` | `1,00×` | Subutilização dos SMs em `13824 × 5120` |
| **`G=8 L2* Multi-row BN=16 BV8=64`** | **`0,128 ms`** | **`146,8 GB/s`** | **`54,0%`** | **`2,48×`** | **`CosSim = 1,000000`**, mesmo arquivo sem re-treinar |
| **`G=8 L3 Multi-row BN=8 BV8=64`** | **`0,191 ms`** | **`190,6 GB/s`** | **`70,1%`** | **`1,92×`** *(vs `0,366 ms`)* | Aplicado em `3B v11_kd`, `lm_head` e `ffn_down p3c` |
| **E2E `Qwen2.5-14B p3b` (`M=1`)** | `42,39 ms/tok` | **`128,1 GB/s`** | **`47,1%`** | **`+66,8%`** *(vs `14,14 tok/s`)* | **`23,59 tok/s`** solo na RTX 5060 |
| **E2E `Qwen1.5-MoE` Assim. (`M=1`, `dyn04`)** | `13,00 ms/tok` | **`~134 GB/s`** | **`~49,3%`** | **`+1,8%`** *(vs `75,52 tok/s`)* | **`76,91 tok/s`** com poda `w_e < 0,04` (`71,73 tok/s` em `dyn0`) |

> **Por que T-MAC, `INT8` e Codebooks `FP8` perderam no microbenchmark?** O kernel estilo T-MAC (`DOT_T1/T2` de `640 KB`) estourou a L1 (`128 KB`) causando *thrashing* (`1,127 ms` / `6,1%` banda), codebooks `INT8` pagaram mais instruções ALU (`0,505 ms`) que o `bitcast` nativo `uint16 -> bf16`, e codebooks `FP8` (`2 KB`/estágio em `bench_moe_fp8_cb.py`) renderam apenas `1,07×` (`0,1601 -> 0,1492 ms`, `CosSim=0,999176`), não justificando ruído extra nos centróides.

### 1.3. Prefill Acelerado por Tensor Cores (`Full` vs. `Chunk512` Automático)

Para o processamento de prompts (`M >= 16`) sem tocar no `CUDAGraph` do decode `M=1`, o `HPKIAV2Runtime` utiliza o kernel `rvq_g8_dequant_bf16_any_kernel` + `cuBLAS` (`F.linear`) com atenção causal vetorizada (`SDPA`) e `lm_head` executado apenas no último token (`H[-1]`). Após carregar pesos + KV-Cache, o runtime seleciona automaticamente o *scratchpad*:
- **`CUDA free >= 400 MB` → `Full` (`135–170 MB`):** dequantiza a matriz inteira em 1 disparo Triton + `cuBLAS`, atingindo **`623,0 tok/s`** (`0,8218s` / `512` toks) no `Qwen3-14B p3c` (**`+26,9%`** acima do `Ollama Q4_K_M` a `491,0 tok/s`).
- **`CUDA free < 400 MB` → `Chunk512` (`13,5–17,0 MB`, `-153 MB` no `Qwen3-14B`):** fatia a dequantização em blocos de `512` linhas preservando **`CosSim = 0,999872–0,999904`** (`1,1362s` / `450,6 tok/s` em `512` toks no `Qwen3-14B p3c`), evitando spill PCIe sob WDDM.

---

## 2. Benchmarks Reais Consolidados (RTX 5060 8 GB / Windows WDDM)

Todas as medições abaixo foram executadas em hardware real (**NVIDIA GeForce RTX 5060 `8.151 MiB`**, **teto útil sob Windows WDDM: `~7.031 MB`** livres após `~830 MiB` do sistema/desktop), usando `torch.cuda.CUDAGraph` e auditoria via `torch.cuda.mem_get_info()` + `nvidia-smi`.

### 2.1. Comparativo de Mercado (`Ollama GGUF Q4_K_M` vs. `.hpkia v2` vs. Ref. `BF16` Hugging Face)

| Modelo | Formato / Perfil | Disco | VRAM Alocada | `CUDA free` | Velocidade (`M=1`) | Qualidade Medida / Referência | Residência (`7.031 MB` WDDM) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`Qwen3-14B`** | **`.hpkia v2 p3c`** *(`40` cam. + `QK-Norm`)* | **`5.839,4 MB`** | `6.185 MB` *(`2K`)* | **`337–609 MB`** *(`2K`)* | **`17,28 tok/s`** *(`2K`)* \| Prefill **`623 tok/s`** | **`HumanEval-40: 87,50%`**, **`GSM8K-30: 76,67%`** *(`512t`)* | **100% Residente** *(`2K`)* |
| **`Qwen2.5-14B`** | **Ref. Oficial `BF16`** *(HF / Qwen)* | `~29,5 GB` | — | — | — | `HumanEval: 83,5%` \| `GSM8K: 94,8%` *(full, 8-shot)* | **Inviável em 8 GB** |
| **`Qwen2.5-14B`** | **Ollama `Q4_K_M`** *(local)* | `~9,0 GB` | — | — | `9,07–9,46 tok/s` \| Prefill `491 tok/s` | — *(não avaliado na suíte; sem scorecard `Q4_K_M` no HF)* | **Spill PCIe** |
| **`Qwen2.5-14B`** | **`.hpkia v2 p3b`** *(local)* | `5.418,6 MB` | `5.131,9 MB` | `1.339 MB` | **`23,59 tok/s`** *(2,60×)* | **`RULER 8K: 100%`** (`12/12`), `ARC: 51,11%` | **100% Residente** |
| **`Qwen2.5-14B`** | **`.hpkia v2 p3c`** *(local)* | `6.051,6 MB` | `6.423 MB` *(`2K`)* | `201 MB` *(`2K`)* / `416 MB` *(`1K`)* | **`15,86 tok/s`** *(`2K`)* / **`19,33`** *(`1K`)* | **`HumanEval-40: 82,50%`**, **`GSM8K-30: 70,00%`** | **100% Residente** *(`1K–2K`)* |
| **`Qwen1.5-MoE-A2.7B`** | **Ref. Oficial `BF16`** *(HF / Qwen Base)* | `~28,6 GB` | — | — | — | `HumanEval: 34,2%` \| `GSM8K: 61,5%` *(full base)* | **Inviável em 8 GB** |
| **`Qwen1.5-MoE-A2.7B`** | **GGUF `Q4_K_M`** *(local / HF)* | `9,49 GB` | — | — | — | — *(não cabe em 8 GB; sem scorecard `Q4_K_M` no HF)* | **Não cabe em 8 GB** |
| **`Qwen1.5-MoE-A2.7B`** | **`.hpkia v2` Assim. + `KD50` (`dyn0`)** | `5.590 MB` | `5.346,7 MB` | `956 MB` *(`1K`)* | **`71,73 tok/s`** *(`dyn0`)* | **`HumanEval-40: 35,00%`**, **`GSM8K-30: 46,67%`** | **100% Residente** |
| **`Qwen2.5-7B`** | **Ref. Oficial `BF16`** *(HF / Qwen)* | `~15,2 GB` | — | — | — | `HumanEval: ~85%` \| `GSM8K: 91,6%` *(full)* | **Inviável em 8 GB** |
| **`Qwen2.5-7B`** | **`.hpkia v2 p1`** *(local)* | `4.155,1 MB` | `3.941,5 MB` | `2.795 MB` | **`31,24 tok/s`** | — *(sanidade Fibonacci OK)* | **100% Residente** |
| **`Qwen2.5-3B`** | **Ref. Oficial `BF16`** *(HF / Qwen)* | `~6,2 GB` | — | — | — | `HumanEval: 74,4%` \| `GSM8K: 86,7%` *(full)* | **100% Residente** |
| **`Qwen2.5-3B`** | **Ollama `Q4_K_M`** *(local)* | `~1,9 GB` | — | — | **`141,99 tok/s`** | `HumanEval-40: 70,0%`, `GSM8K-30: 33,3%`, `RULER 4K: 100%` | **100% Residente** |
| **`Qwen2.5-3B`** | **`.hpkia v2 p2`** (`Attn FP8 + G=4 L2`) | `1.862,8 MB` | `1.855,9 MB` | `4.869 MB` | **`60,44 tok/s`** | `HumanEval-40: 67,5%`, **`GSM8K-30: 46,7%`**, `RULER 4K: 87,5%` | **100% Residente** |
| **`Qwen2.5-3B`** | **`.hpkia v2 v11_kd`** (`GPTQ + KD`) | `1.557,3 MB` | `1.893,5 MB` | `4.903 MB` | **`67,65 tok/s`** | `Top-1: 88,10%`, `GSM8K-30: 43,33%`, `RULER 4K: 37,5%` | **100% Residente** |

> **Notas sobre medições e referências Hugging Face:**
> - **Por que `Q4_K_M` em `14B` e `MoE` segue com `—` na qualidade:** Os repositórios GGUF no Hugging Face (`Qwen/Qwen2.5-14B-Instruct-GGUF`, `bartowski/Qwen2.5-14B-Instruct-GGUF`, `Qwen/Qwen1.5-MoE-A2.7B-Chat`) não publicam tabelas padronizadas de `HumanEval`/`GSM8K` para `Q4_K_M`, e o Ollama `14B Q4_K_M` não foi executado na suíte local de qualidade (apenas velocidade sob offload PCIe). As linhas **`Ref. Oficial BF16`** trazem os tetos oficiais publicados pela equipe Qwen no Hugging Face / blog técnico (`qwenlm.github.io`) no dataset completo.
> - **Protocolo de avaliação (`GSM8K` vs `HumanEval`):** No `HumanEval` com wrapper ChatML, nossa medição local acompanha de perto o teto oficial (`14B p3c = 82,50%` vs `83,5%` BF16; `MoE = 35,00%` vs `34,2%` base; `3B Q4_K_M = 70,0%` vs `74,4%` BF16). Já no `GSM8K`, o harness local (`4-shot` com extração estrita `#### <num>`) é mais severo que o `8-shot` oficial (por isso `3B Q4_K_M` mede `33,3%` e `3B Q8_0` mede `40,0%` localmente frente a `86,7%` oficial). No `MoE Assim. + KD50`, os `71,73 tok/s` referem-se à velocidade medida no layout idêntico pré-KD em `dyn0` (chegando a `76,91 tok/s` com `dyn04` + `BN=8`).

---

### 2.2. Histórico de Ablações no `Qwen2.5-14B` (`p3a -> p3b -> p3b+ -> p3c`)

A tabela abaixo registra exatamente quanto cada decisão arquitetural no `14B` custou em **espaço de VRAM (`CUDA free`)** e quanto recuperou em **fidelidade**:

| Etapa / Perfil | Alocação de Bits (`14B`, `48` camadas) | Disco | `CUDA free` (WDDM) | Velocidade (`M=1`) | `HumanEval-40` *(ChatML)* | `GSM8K-30` *(4-shot)* | Outras Métricas / Diagnóstico |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`p3a`** | Attn `G=4 L3`, MLP & `lm_head` `G=8 L3` | `6.727,0 MB` | **`15 MB`** *(`1K` KV)* | `8,96 tok/s` *(`BN=1`)* | — | — | `6.447,6 MB` alloc; inviável para KV longo em 8 GB. |
| **`p3b`** | Attn `G=4 L3`, MLP & `lm_head` **`G=8 L2*`** | `5.418,6 MB` | **`1.339 MB`** *(base)* | **`23,59 tok/s`** *(`BN=16/8`)* | `26,25%` *(21/80 Pure)* | `53,33%` *(8/15)* | **`RULER 8K: 100,0%` (`12/12`)**, `ARC: 51,11%`. |
| **`p3b+`** | `+` Proteção **`blk.0` & `lm_head` em `L4`** | `5.654,9 MB` | **`914–1.009 MB`** *(`2K` KV)* | `16,59 tok/s` *(`2K` KV)* | `42,50%` *(17/40)* | **`63,33%`** *(19/30)* | `+236 MB` no arquivo; **`+10,0 p.p.`** no GSM8K. |
| **`p3b+ KD50`** | `p3b+` + **`V12 KD` (`50` passos, `blk.32..47`)** | `5.654,9 MB` | **`1.018 MB`** *(`2K` KV)* | — | **`50,00%`** *(20/40)* | `60,00%` *(18/30)* | `D_KL` caiu `1,97×` (`1,19 -> 0,61`); **`RULER 8K: 91,67%` (`11/12`)**. |
| **`p3c` (`Qwen2.5-14B`)** | `p3b+` + **`ffn_down` (`blk.1..47`) em `L3`** | `6.051,6 MB` | **`201 MB`** *(`2K`)* / `416 MB` *(`1K`)* | **`15,86`** *(`2K`)* / **`19,33 tok/s`** *(`1K`)* | **`82,50%`** *(33/40)* | **`70,00%`** *(21/30)* | `+397 MB` vs `p3b+`; **`+40,0 p.p.`** HumanEval sem KD. |
| **`p3c` (`Qwen3-14B`)** | `40` cam. + **`QK-Norm`**, `blk.0`/`lm_head` `L4`, `down` `L3` | **`5.839,4 MB`** | **`337–609 MB`** *(`2K` KV)* | **`17,28 tok/s`** *(`2K` KV)* | **`87,50%`** *(35/40)* | **`76,67%`** *(23/30, `512t`)* | **Recorde do projeto** (sem KD); Prefill `512` em **`0,82s` (`623 tok/s`)**. |

---

## 3. Diferencial de Calibração In-GPU e Curva de Escalabilidade do `V12 KD`

### 3.1. Treino e Destilação Completa Dentro dos 8 GB

Métodos de quantização vetorial de estado da arte como **AQLM** e **QuIP#** requerem tipicamente **clusters ou GPUs de datacenter (`A100`/`H100` de `40–80 GB`) por várias horas** para otimização *end-to-end* de parâmetros e codebooks em modelos de 7B–14B.

No `.hpkia v2`, toda a cadeia de calibração e destilação (**`V11` GPTQ-RVQ Cholesky + `V12` Codebook Knowledge Distillation**) executa **localmente na mesma RTX 5060 de 8 GB em minutos**, graças a três decisões de engenharia originalmente prototipadas em `run_14b_v12_kd.py`, `run_moe_v12_kd.py` e `run_lote1_3b.py` (e hoje unificadas em [`engine/v2_triton/distiller.py`](../engine/v2_triton/distiller.py)):

1. **Índices Congelados / Otimização Exclusiva nos Codebooks:** apenas os vetores dos centróides `cb_param` (`256 × 8` em `FP32`, `4 KB` por estágio) recebem gradientes (`AdamW` + `CosineAnnealingLR`). Os gigabytes de índices (`uint16`/`uint32`) permanecem estáticos na VRAM.
2. **Cache de Prefixos Triton (`--train-from 32`):** no `14B`, o script executa as 32 primeiras camadas (`blk.0..31`) em `torch.no_grad()` usando os próprios kernels Triton rápidos (`_prefill_lin`) e armazena os estados ocultos `H_prefix_cpu` em RAM CPU. O grafo de gradientes (`torch.utils.checkpoint`) roda apenas sobre o bloco final (`blk.32..47`) e o `lm_head_chunked` (`chunk_rows = 19.008`).
3. **Cache de Logits do Professor em Streaming (`FP16` CPU):** os logits de referência do professor `Q4_K_M` (`16 × 96` tokens, `~466 MB` em `FP16`) são gerados camada a camada em *streaming* direto do GGUF e armazenados em disco/RAM, evitando manter dois modelos simultâneos na GPU.

#### Tempos e Resultados Observados do `V12 KD` na RTX 5060 (8 GB)

| Modelo | Escopo Treinado | Passos / Tempo Total | Queda de `D_KL` | `Top-1 Agreement` | Ganho Downstream Medido |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`Qwen2.5-3B v11_kd`** (`G=8 L3`) | Todas as camadas | `50` passos / **`278,0s` (`4,6 min`)** | `1,7075 -> 0,2350` (**`7,27×`**) | `57,67% -> 88,10%` | `GSM8K-30`: **`0,00% -> 43,33%`** *(bate `Q8_0` `40,0%`)* |
| **`Qwen1.5-MoE` Assim.** | Codebooks dos `60` experts (`24` camadas) | `50` passos / **`2.442,9s` (`40,7 min`)** | `1,1736 -> 0,2865` (**`4,10×`**) | `42,38% -> 79,43%` | `GSM8K-30`: **`33,33% -> 46,67%`** (`+13,34 p.p.`); `HumanEval-40`: `32,5% -> 35,0%` |
| **`Qwen2.5-14B p3b+`** | `--train-from 32` (`blk.32..47`) | `50` passos / **`2.864,4s` (`47,7 min`)** | `1,1927 -> 0,6053` (**`1,97×`**) | `64,32% -> 74,22%` | `HumanEval-40`: **`42,50% -> 50,00%`** (`+7,50 p.p.`) |

### 3.2. Curva de Escalabilidade e Potencial de Fidelidade (`93% -> 99%` do BF16)

Os resultados do `p3c` e do `V12 KD` definem dois regimes claros de operação para o perfil **`p3c`**:

1. **Regime Rápido em 8 GB (`--train-from 32`, `blk.32..47`, `50–100` passos):**
   - O `14B p3c` **já nasce sem KD** em **`82,50%` HumanEval-40** e **`70,00%` GSM8K-30** (~**93–95%** da fidelidade de referência do `14B` pleno, onde `p3b+` precisou de `KD50` para chegar a `50%`).
   - Aplicando `V12 KD` com `--train-from 32` sobre o `p3c`, ajusta-se o terço final da rede localmente dentro dos `8 GB` (com o *trade-off* de folga do KV sob WDDM).
2. **Regime Completo (`--train-from 0`, `blk.0..47` em GPUs de `16–24 GB` ou *gradient checkpointing* em estágios):**
   - No `3B` (`V11 + V12 KD` em todas as camadas), o `D_KL` caiu **`7,27×`** (`0,235`) e o `Top-1 Agreement` atingiu **`88,10%`**.
   - Em GPUs de `16–24 GB` (ou com offload de ativações por estágios em 8 GB) treinando **`blk.0..47`** do `14B p3c` sobre janelas de `512` tokens (código + matemática + *needle retrieval*), a maior redundância paramétrica do `14B` permite projetar **`97%–99%` da fidelidade BF16 original** (`D_KL < 0,05–0,08`) mantendo o mesmo arquivo de `6,05 GB` em disco para inferência em placas de `8 GB`.

---

## 4. Guia Prático de Escolha de Perfis e Reprodutibilidade

### 4.1. Matriz de Decisão Rápida

| Cenário de Uso | Cartucho / Perfil Recomendado | Disco | `CUDA free` (WDDM) | Velocidade (`M=1`) | Qualidade / Janela de Contexto |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Contexto Longo (`8K–16K`) em 8 GB** | **`14B p3b`** *(ou **`14B p3b+`** para `2K–8K`)* | `5,42 GB` / `5,65 GB` | `1,34 GB` *(base)* / `1,01 GB` *(`2K`)* | **`23,59 tok/s`** *(`p3b`)* | **`100%` RULER 8K** (`p3b`); `p3b+` soma `+10 p.p.` no GSM8K (`63,3%`). *(Obs.: `p3a` a `6,73 GB` foi superado em 8 GB WDDM.)* |
| **Máxima Inteligência Código & Raciocínio** | **`Qwen3-14B p3c`** *(ou `Qwen2.5-14B p3c`)* | **`5,84 GB`** / `6,05 GB` | **`337–609 MB`** *(`2K`)* / `201 MB` *(`2K`)* | **`17,28`** / **`15,86 tok/s`** *(`2K`)* | **`87,50%` HumanEval / `76,67%` GSM8K** (`Qwen3-14B`, sem KD) \| `82,50% / 70,00%` (`Qwen2.5-14B`). |
| **Baixa Latência (`> 70 tok/s`) com `14,3B` Totais** | **`MoE-A2.7B` Assim. + `V12 KD50` (`dyn0`)** | `5,59 GB` | `956 MB` *(`1K`)* | **`71,73 tok/s`** | **`35,00%` HumanEval / `46,67%` GSM8K**. Usar **`Top-4` completo (`dyn0`)** pós-KD (evitar `dyn04`). |
| **Agentes / Borda / Multi-instância (`3B`)** | **`3B p2`** ou **`3B v11_kd`** | `1,86 GB` / `1,56 GB` | `4,87 GB` / `4,90 GB` | **`60,44`** / **`67,65 tok/s`** | `46,7%` GSM8K (`p2`) \| `88,1%` Top-1 (`v11_kd`). `p1` venceu `Q4_K_M` no WebWorker (`11/18` vs `9/18`). |

---

### 4.2. Pipeline de 3 Comandos (Reprodutibilidade Direta)

Todos os comandos abaixo devem ser executados a partir de `main llm compressor/` com o ambiente Python ativo (`.venv`).

#### Fluxo A — Modelo Denso (`Qwen2.5-14B`, perfil `p3c` / `p3b_plus` / `p3b`)

```powershell
# 1. Empacotar (convert): converte o GGUF local para cartucho .hpkia v2 (ex.: p3c)
python -c "from hpkia_v2_engine import convert_to_hpkia_v2; convert_to_hpkia_v2(r'CAMINHO_DO_MODELO.gguf', 'qwen25_14b_p3c.hpkia', 'p3c')"

# 2. Calibrar (V12 KD in-GPU): destila codebooks de blk.32..47 em 8 GB usando cache de prefixo Triton
python run_14b_v12_kd.py --blob "CAMINHO_DO_MODELO.gguf" --src qwen25_14b_p3c.hpkia --out qwen25_14b_p3c_kd50.hpkia --steps 50 --train-from 32

# 3. Benchmark & Avaliação (bench): avalia HumanEval-40 (ChatML) + GSM8K-30 ou perfil Roofline completo
python eval_14b_p3b_plus.py --hpkia qwen25_14b_p3c_kd50.hpkia --tag 14b_p3c_kd50 --max-seq 1024
```
*(Para `p3b` completo com RULER 8K e ARC-Challenge: `python hpkia_e2e_suite.py --model 14b --profile p3b` e `python eval_14b_suite.py --target p3b`, ou `python profile_roofline_table.py` para auditar banda `GB/s` e `TTFT`.)*

#### Fluxo B — Modelo Esparso MoE (`Qwen1.5-MoE-A2.7B-Chat`)

```powershell
# 1. Empacotar (convert): converte para .hpkia e aplica fatiamento assimétrico (20 Hot L3 + 40 Cold L2* + Shared FP8)
python moe_hpkia.py --convert --make-asym --gguf "moe_models\qwen1.5-moe-a2.7b-chat-imat-Q4_K_M.gguf"

# 2. Calibrar (V12 KD in-GPU): destila os codebooks dos experts contra o professor Q4_K_M em streaming
python run_moe_v12_kd.py --src qwen15_moe_a27b_asym.hpkia --out qwen15_moe_a27b_asym_kd50.hpkia --steps 50

# 3. Benchmark & Geração (bench): mede velocidade M=1 em Top-4 completo (dyn0)
python moe_hpkia.py --bench --use-asym --asym-hpkia qwen15_moe_a27b_asym_kd50.hpkia
```
*(Para avaliar qualidade do MoE em `HumanEval-40` + `GSM8K-30`, execute `python eval_moe_qual.py --hpkia qwen15_moe_a27b_asym_kd50.hpkia --tag moe_kd50`, ajustando `dyn_thresh=-1.0` para `dyn0` completo.)*

---

## 5. Limitações Conhecidas

1. **Impacto do Windows WDDM vs. Linux Nativo:**
   - Na RTX 5060 (`8.151 MiB` físicos), o compositor DWM do Windows consome **`~750–1.000 MB`** (`830 MiB` em repouso medidos no script histórico `verify_vram_audit.py`), reduzindo o orçamento real para **`~7.031 MB`**. Isso limita o **`Qwen2.5-14B p3c`** (`6.051,6 MB`) a janelas de **`1K–2K` tokens** (`201–416 MB` livres), enquanto o **`Qwen3-14B p3c`** (`5.839,4 MB`, `40` camadas) entrega **`337–609 MB` livres em `2K KV`** (e comuta automaticamente para `Chunk512` de `17 MB` abaixo de `400 MB` livres).
2. **Restrição Dimensional de `G=8 L2*` em Modelos Pequenos (`dim <= 2048`):**
   - No `Qwen2.5-3B` (`dim=2048`), os perfis `p3b` e `p3c` colapsam para `0,0%` porque matrizes estreitas não têm redundância suficiente para `2,125 bpw` em `gate_up`. Modelos `<= 3B` devem usar `G=4` (`p1`/`p2`) ou `G=8 L3` com `V11 GPTQ + V12 KD` (`v11_kd`).
3. **Poda Dinâmica `dyn04` e Cache LRU via CPU no MoE:**
   - A poda de experts com peso `w_e < 0,04` (`dyn04`) atinge `76,91 tok/s` antes do KD, mas derruba `GSM8K-30` (`30,0%`) e `HumanEval-40` (somado ao fechamento imediato do prefill Markdown pós-KD). Após `V12 KD50`, operar em **`Top-4` completo (`dyn0`, `71,7 tok/s`)**, que recupera **`46,67%` GSM8K / `35,00%` HumanEval**.
   - Mover os 960 experts frios para RAM *Pinned* com Cache LRU (experimento `bench_moe_cold_ram.py`) comprovou viabilidade de VRAM para **`24K` (`639 MB` livres)** e **`32K` (`330 MB` livres)**, mas quebrar o `CUDAGraph` para checagem LRU na CPU derrubou o decode para **`10,29–11,98 tok/s`**, não compensando frente à residência 100% em VRAM (`8K KV`).
4. **CLI Unificada e Servidor OpenAI:**
   - No protótipo anterior, `hpkia_v2_engine.py` expunha `convert_to_hpkia_v2` e `HPKIAV2Runtime` sem wrapper CLI dedicado e `hpkia_openai_server.py` utilizava a geração anterior (`v1`); ambos foram substituídos na `v2.0` pela CLI unificada `python -m engine.v2_triton` (com Gateway OpenAI/Ollama planejado no módulo separado `v2.1`).

---

## 6. Considerações Finais

Sob o orçamento real de uma GPU de **8 GB sob Windows WDDM** (`~7.031 MB` úteis após o sistema), o **`.hpkia v2`** eleva em uma classe inteira o patamar de inteligência que cabe 100% residente em VRAM:

| Abordagem em 8 GB VRAM (WDDM) | Teto de Modelo Residente | Velocidade Típica (`2K KV`) | Capacidade / Qualidade |
| :--- | :--- | :---: | :--- |
| **Sem o compressor** (`GGUF Q4_K_M` / `AWQ`) | Classe **`7B–9B`** (`~4,7–5,8 GB`; `14B` = `~9,0 GB` exige offload) | `9,07–9,46 tok/s` *(14B em offload)* | Teto residente limitado a `8B`; `Q2_K` uniforme (`2 bits`) degrada código e raciocínio |
| **Com `.hpkia v2`** (`p3c` / `p3b` / `MoE`) | Classe **`14B–14,8B`** (**`Qwen3-14B p3c`**, `5,84 GB`) | **`17,28 tok/s`** (`Qwen3 p3c`) / **`23,59 tok/s`** (`2.5 p3b`) / **`71,7–76,9 tok/s`** (`MoE`) | **`87,50%` HumanEval-40** e **`76,67%` GSM8K-30** no `Qwen3-14B p3c` sem KD; **`100%` RULER 8K** no `2.5-14B p3b` |

- **Teto físico de escala em 8 GB:** A família **`14B` (`14,3B–14,8B`)** representa praticamente o limite físico para manter alta fidelidade (`~3 bpw` nos pontos críticos `blk.0`, `lm_head` e `ffn_down`) dentro de 8 GB VRAM — o degrau seguinte de mercado (`24B–30B`, como `Mistral-Small-24B` ou `Qwen3-30B-A3B`) ultrapassa `9–10 GB` mesmo comprimido, enquanto o **`Qwen3-14B p3c`** entrega hoje o melhor equilíbrio entre inteligência, folga de memória (`337–609 MB` livres em `2K KV`) e velocidade ponta a ponta (**`623 tok/s`** de prefill e **`17,28 tok/s`** de decode).

