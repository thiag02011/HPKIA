# Guia Prático Consolidado HPKIA — Operação `v2.0`, Escala para Modelos Maiores e Implementação Modular da `v2.1`

Este documento consolida o conhecimento prático acumulado em **42 ciclos experimentais** (`RESULTADOS_LLM_TINYSOA.md`) e nos benchmarks públicos validados da **`HPKIA v2.0`**, respondendo a três frentes de engenharia:

1. **Operação Prática da `v2.0`:** regras de ouro de conversão, escolha exata entre os **10 perfis (`p1`..`p3d_plus`, `v11_gptq`, `moe_asym`)**, quando aplicar `V11`/`V12 KD`, orçamento de VRAM no Windows WDDM vs. Linux e o que **não** repetir.
2. **Propensão de Modelos Maiores (`8B` a `72B`, Densos e MoE):** quais arquiteturas e tamanhos têm maior retorno técnico por faixa de VRAM (`8 GB`, `12 GB`, `16 GB`, `24 GB`), projeção matemática de tamanho/KV-Cache e métricas esperadas (`tok/s`, `HumanEval`, `GSM8K`, `RULER`).
3. **Como Implementar a `v2.1` em um Módulo Separado:** arquitetura desacoplada (repositório/pasta independente em Go + SQLite WAL + Gateway LAN OpenAI/Ollama) consumindo a `v2.0` via IPC sem poluir o núcleo Python/Triton.

> **Links relacionados em `docs/`:**
> - Arquitetura e Benchmarks da `v2.0`: [`HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md`](HPKIA_V2_ARQUITETURA_E_BENCHMARKS.md)
> - Engenharia interna da `v2.0`: [`ESTRUTURA_ENGENHARIA_HPKIA_V2.md`](ESTRUTURA_ENGENHARIA_HPKIA_V2.md)
> - Engenharia do Control Plane `v2.1`: [`ESTRUTURA_ENGENHARIA_HPKIA_V2_1.md`](ESTRUTURA_ENGENHARIA_HPKIA_V2_1.md)
> - Especificação nativa C++/CUDA/HIP da `v3.0`: [`ARQUITETURA_HPKIA_V3_NATIVA.md`](ARQUITETURA_HPKIA_V3_NATIVA.md)
> - Escada de evolução `v2.0 → v2.1 → v3.0`: [`MIGRACAO_VERSAO_OFICIAL_HPKIA.md`](MIGRACAO_VERSAO_OFICIAL_HPKIA.md)

---

## Parte 1 — Consolidação Prática do Projeto (`v2.0`)

### 1.1. As 7 Regras de Ouro Operacionais

1. **Nunca comprima a partir de `Q4_K_M` — exija sempre `Q8_0`, `BF16` ou `FP16`:**
   - A rotação de Hadamard (`FWHT128`) espalha o ruído já existente dos blocos `Q4_K` em todos os canais antes do `RVQ`, causando **dupla perda de quantização**.
   - *Evidência prática:* `Hermes-3-Llama-3.2-3B` convertido de `Q8_0` (`p2`) manteve código e sanidade intactos (`58,7 tok/s`); convertido de `Q4_K_M` (`p3c`) quebrou lógica, JSON e agulha no palheiro.
2. **Respeite o Teto Real do Windows 11 WDDM (`~86%` da VRAM física):**
   - Em uma placa de `8.124 MB` (ex.: RTX 5060), o Windows 11 reserva `~1,1 GB` para compositor/driver, deixando um teto útil de **`~7.031 MB`** antes de paginar silenciosamente pelo PCIe (o que derruba um `14B` de `17–32 tok/s` para `< 9 tok/s`).
   - Em **Linux Headless**, a mesma placa de 8 GB libera **`~7.650–7.800 MB`** (`+600 a +750 MB` extras para KV-Cache ou estágios `L3`).
3. **`token_embd.weight` na CPU Pinned RAM é ganho líquido gratuito:**
   - Em vocabulários modernos (`151.936` tokens nos Qwen, `128.256` nos Llama 3), manter embeddings na RAM *pinned* economiza **`~0,6 a 1,1 GB` de VRAM** ao custo de apenas um lookup `1×dim` (`< 10 KB` via PCIe por token gerado).
4. **Use `KV FP8` quando a folga de VRAM for `< 1,2 GB`; use `KV BF16` quando sobrar VRAM:**
   - O `KV FP8 (E4M3)` corta o custo de contexto **pela metade** (`2K` no `Qwen3-14B`: `327 MB → 163 MB`; `8K`: `1.310 MB → 655 MB`) mantendo **`100%` (`12/12`) no `RULER 8K`**.
   - Já em perfis ultra-compactos (`Qwen3-14B p3d` em `4,40 GB` ou modelos `3B/7B p2`), sobra tanta VRAM que até **`8K KV BF16`** roda com folga e sem overhead de conversão FP8 (`31,7–32,3 tok/s`).
5. **Deixe `--prefill-mode auto` gerenciar `Full` vs. `Chunk512`:**
   - Com `CUDA free >= 400 MB`, o modo **`Full`** desconstrói a projeção inteira na hora e chama `cuBLAS BF16 GEMM` (`623 tok/s` no `14B p3c`; **`943 tok/s` / `0,54s` TTFT** no `14B p3d`).
   - Com `CUDA free < 400 MB`, o **`Chunk512`** fatia em blocos de `512` linhas (`13,5–17 MB` de scratchpad vs. `135–170 MB`), preservando equivalência matemática (**`CosSim = 0,99987–0,99994`**) e zero *spill* WDDM.
6. **Orçamento de tokens de saída em modelos `Qwen3` e `GSM8K`:**
   - Modelos `Qwen3` e destilados de raciocínio são naturalmente mais verbosos passo a passo: limitar `GSM8K` a `220` tokens truncou respostas válidas (`46,7%`), enquanto `--gsm-max-tokens 512` revelou os **`76,67%`** reais no `Qwen3-14B p3c`.
   - Só ative `--thinking` (`<think>...</think>`) quando `max_seq >= 4096` (ex.: `14B p3d` com `8K KV` ou placas `>= 12 GB`); em `max_seq = 1024`, o bloco `<think>` consome a janela antes da resposta final.
7. **Em modelos MoE destilados (`kd_steps > 0`), nunca use poda dinâmica `dyn04`:**
   - O `V12 KD` alinha os centróides assumindo soma exata dos `Top-K` experts (`dyn0`). Cortar experts secundários pós-KD degrada severamente código; o `MoERuntime` da `v2.0` já força **`dyn0` automaticamente** quando detecta `kd_steps > 0` no cabeçalho.

---

### 1.2. Matriz Completa dos 10 Perfis da `v2.0` (Custo `bpw` e Uso Ideal)

Cada estágio `RVQ` usa `256` centróides (`1 byte/índice`) + escala `rblk` (`BF16` a cada `128` pesos = `0,125 bpw`) + `sk` por coluna:
- **`G=4`** (`4` pesos por índice `uint8`): **`2,0 bpw` por estágio** → `L=2 ≈ 4,13 bpw` | `L=3 ≈ 6,13 bpw`.
- **`G=8`** (`8` pesos por índice `uint8`): **`1,0 bpw` por estágio** → `L=2 ≈ 2,13 bpw` | `L=3 ≈ 3,13 bpw` | `L=4 ≈ 4,13 bpw`.
- **`FP8` (`E4M3` por linha)**: **`8,0 bpw`** (decodificação direta em Tensor Core / registrador).

| Perfil | Atenção (`attn_*`) | FFN (`gate` / `up` / `down`) | `output.weight` | Calibração / Tempo (`14B`) | `bpw` Médio GPU* | Uso Recomendado na Prática |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **`p2`** | `FP8` (`8 bpw`) | `G=4 L=2` (`blk.0` em `L=3`) | `G=4 L=3` | Nenhuma (`~2–4 min` em `3B–7B`) | `~5,05 bpw` | **Padrão para `0.5B` a `7B/8B`** (`Qwen2.5-3B/7B`, `Llama-3.2-3B`): máxima fidelidade e velocidade sem precisar de KD. |
| **`p1`** | `G=4 L=3` | `G=4 L=2` (`blk.0` em `L=3`) | `G=4 L=3` | Nenhuma | `~4,65 bpw` | Alternativa ao `p2` para GPUs sem suporte nativo eficiente a `FP8` (ex.: AMD RDNA3 experimental). |
| **`p3a`** | `G=4 L=3` | `G=8 L=3` uniforme | `G=8 L=3` | Nenhuma (`~5 min`) | `~3,80 bpw` | Compressão intermediária rápida para `7B–14B` em placas de `12 GB+` quando não se quer rodar calibração. |
| **`p3b`** | `G=4 L=3` | `G=8 L=2` uniforme | `G=8 L=2` | RMS 32 prompts (`~8 min`) | `~2,98 bpw` | Alta compressão legada (`Qwen2.5-14B` = `5,42 GB`, `100%` RULER-8K), hoje superado em qualidade pelo `p3c` e em tamanho pelo `p3d`. |
| **`p3b_plus`** | `G=4 L=3` | `blk.0` `G=8 L=4`; demais `G=8 L=2` | `G=8 L=4` | RMS 32 prompts (`~8,5 min`) | `~3,05 bpw` | Protege entrada (`blk.0`) e saída (`lm_head`) com custo extra de apenas `+85 MB` sobre o `p3b`. |
| **`p3c`** *(default)* | `G=4 L=3` | `blk.0` `L=4`; `ffn_down` `L=3`; `gate/up` `L=2` | `G=8 L=4` | RMS 32 prompts (`~9,5 min`) | `~3,30 bpw` | **Campeão de qualidade *zero-KD* em `14B`** (`5,84 GB`, `87,5%` HE-40 / `76,7%` GSM8K-30) para contextos `1K–2K` em 8 GB ou `8K+` em 12 GB. |
| **`p3d`** | `GPTQ G=8 L=3` | `blk.0` `GPTQ G=8 L=3`; demais `GPTQ G=8 L=2` | `RVQ G=8 L=3` | Hessiana Cholesky (`~14–18 min`) | **`~2,38 bpw`** | **Campeão de velocidade e contexto em 8 GB** (`Qwen3-14B` = **`4,40 GB`**, **`32,2 tok/s`**, **`8K KV BF16`**, `100%` RULER-8K, `71%` GSM8K-100). Ideal como base para `V12 KD`. |
| **`p3d_plus`** | `GPTQ G=8 L=3` | `blk.0` `L=3`; `ffn_down` `GPTQ L=3`; `gate/up` `L=2` | `RVQ G=8 L=3` | Hessiana Cholesky (`~16–20 min`) | `~2,66 bpw` | **Sweet-spot cirúrgico entre `p3d` e `p3c`:** une a compensação Cholesky do `p3d` com proteção `L=3` na `ffn_down` (`~4,88 GB` num `14B`, liberando `4K–8K KV FP8` em 8 GB). |
| **`v11_gptq`** | `FP8` (`8 bpw`) | `GPTQ-RVQ G=8 L=3` (Cholesky 128) | `FP8` | Hessiana Cholesky (`~4 min` em `3B`) | `~4,10 bpw` | **Obrigatório se quiser usar `G=8` em modelos estreitos (`<= 3B`, `dim <= 2048`)**, preparando o cartucho para `V12 KD`. |
| **`moe_asym`** | `FP8` | `Shared` `FP8`; *Hot* `G=8 L=3`; *Cold* `G=8 L=2` | `FP8` | Perfilamento de roteamento (`~12 min`) | `~2,65 bpw` | Exclusivo para arquiteturas **Mixture-of-Experts** (`qwen2moe` hoje; base direta para `qwen3moe` e `mixtral`). |

*\*Nota: `bpw` Médio GPU refere-se aos pesos residentes na VRAM (já descontando `token_embd.weight`, que fica em CPU RAM).*

---

### 1.3. Resumo Histórico Destilado (`RESULTADOS_LLM_TINYSOA.md` — 42 Ciclos)

Para evitar reexplorar becos sem saída em ciclos futuros (`v2.1` e `v3.0`), a tabela abaixo separa as descobertas validadas das hipóteses refutadas em hardware real:

| Categoria | Técnica Testada | Resultado Medido na RTX 5060 | Veredito de Engenharia |
| :--- | :--- | :--- | :--- |
| ✅ **Pilar `v2.0`** | **`FWHT128` + `s_k` por canal + `r_blk` (`128`)** | Subiu `CosSim` de `0,960` para **`0,9941`** (`G=4 L=2`) | Tornou os pesos isotrópicos Gaussianos sem matriz densa auxiliar. |
| ✅ **Pilar `v2.0`** | **1 Codebook `4 KB` por matriz + `evict_last`/`evict_first`** | **`146,8–190,6 GB/s`** (`54%–70%` da banda GDDR7) | Codebook cabe inteiro no L1/L2 enquanto índices passam em streaming. |
| ✅ **Pilar `v2.0`** | **Kernel Multi-row `BN=16 (L2*)` / `BN=8 (L3/L4)` `BV8=64`** | **`2,48×` mais rápido** (`9,51 → 23,59 tok/s` no `14B`) | Amortiza a leitura do vetor `x` e maximiza paralelismo por SM. |
| ✅ **Pilar `v2.0`** | **Fused `RMSNorm + FWHT128` (`1` kernel por subcamada)** | **`8,0×` mais rápido** (`4,32 ms → 0,54 ms` por token) | Eliminou centenas de micro-dispatches PyTorch fora/dentro do `CUDAGraph`. |
| ✅ **Pilar `v2.0`** | **Assimetria Estrutural (`blk.0 L4` + `ffn_down L3` + `lm_head L4`)** | **`HumanEval` `+40,0 p.p.`** (`32,5% → 72,5%` no `Qwen2.5-14B`) | `ffn_down` e extremidades da rede concentram a sensibilidade de precisão. |
| ✅ **Pilar `v2.0`** | **`V11` GPTQ-RVQ (Cholesky em blocos rotacionados de `128`)** | Resgatou `G=8` em `3B` e gerou **`Qwen3-14B p3d` (`4,40 GB`, `32,2 tok/s`)** | Compensação intra-bloco corrige o erro acumulado entre os 16 grupos `G=8`. |
| ✅ **Pilar `v2.0`** | **`V12` Codebook KD (índices congelados, centróides treináveis)** | Reduziu `D_KL` em **`4,1×`–`12×`** treinando apenas `2–5 MB` de parâmetros | Permite destilar `14B` dentro de `8 GB VRAM` com professor FP16 em streaming na CPU. |
| ❌ **Descartado** | **Compressão Lossless (`V3K-SoA` / Huffman) sobre `Q4_K`/`Q8_0`** | Ganho pífio de **`3%–6%`** | Bits inferiores de pesos já quantizados têm entropia próxima à máxima (`~7,9 b/B`). |
| ❌ **Descartado** | **`dynCache3` (`L1`) e `Phrase4` (`L2`) nos índices RVQ** | Hit rate `1,8%` (uniforme = `1,2%`), ganho líquido `0%` | Pós-Hadamard, vizinhos espaciais tornam-se estatisticamente independentes. |
| ❌ **Descartado** | **Tabelas `T-MAC` (`640 KB` LUT de produtos parciais por camada)** | **`0,28×`** (`3,5×` mais lento que `RVQ`) | Estoura os `128 KB` de L1/Shared por SM e causa *cache thrashing* severo. |
| ❌ **Descartado** | **Codebooks `INT8` (com escala) ou `FP8`** | `INT8` = **`0,63×`** (overhead ALU); `FP8` = `+7%` speed c/ perda de precisão | Bitcast nativo `uint16 → bf16` (`4×BF16` em `int64`) é imbatível em custo/precisão. |
| ❌ **Descartado** | **Redução `Split-K=4` com `tl.atomic_add` em `M=1`** | **`0,47×–0,71×`** | Contenção atômica em L2 e zeragem de saída custam mais que a redução sequencial. |
| ❌ **Descartado na `v2.0`** | **Cache LRU CPU→GPU de Cold Experts em Python Eager** | Caiu de **`71,7 → 10,3 tok/s`** | Quebra o `CUDAGraph` no Python; só é viável na **`v3.0` C++/CUDA** com Conditional Graph Nodes. |

---

### 1.4. Painel Consolidado de Benchmarks Públicos Validados (`RTX 5060 8 GB`, Windows 11 WDDM)

A tabela abaixo reúne os resultados oficiais já medidos em `benchmarks/*.json` (incluindo as rodadas completas **`HumanEval-164`**, **`GSM8K-100/200`** e **`RULER 8K/16K/32K`**):

| Cartucho `.hpkia v2.0` | Disco | Contexto / KV | Prefill (`512t`) | Decode (`M=1`) | `HumanEval` (`pass@1`) | `GSM8K` (`EM`) | `RULER` (Contexto Longo) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-14B p3c`** *(sem KD)* | `5.839 MB` | `2K` (`FP8`) | **`623 tok/s`** (`0,82s`) | **`24,65 tok/s`** | **`78,05%`** *(Full 164)* | **`85,00%`** *(GSM-100)* | — *(teto `~2K–3K` em 8 GB)* |
| **`Qwen3-14B p3d_plus`** *(V11+, sem KD)* | `4.815 MB` | **`8K` (`FP8`)** | **`917 tok/s`** | **`29,03 tok/s`** | **`65,24%`** *(Full 164)* | **`77,00%`** *(GSM-100)* | **`100,0%`** (`8K`, `12/12`) |
| **`Qwen3-14B p3d`** *(V11, sem KD)* | **`4.401 MB`** | **`8K` (`BF16`)** | **`943 tok/s`** (`0,54s`) | **`31,71–32,29 tok/s`** | **`65,85%`** *(Full 164)* | **`71,00%`** *(GSM-100)* | **`100,0%`** (`8K`, `12/12`) |
| **`Qwen2.5-14B p3b`** *(sem KD)* | `5.419 MB` | **`8K` (`FP8`)** | `405 tok/s` (`Chunk512`) | `23,59 tok/s` *(1K)* / `7,7` *(8K)* | `32,50%` *(HE-40)* | `53,33%` *(GSM-30)* | **`100,0%`** (`8K`, `12/12`) |
| **`Qwen2.5-7B p2`** *(sem KD)* | `4.338 MB` | **`8K` (`BF16`)** | `664 tok/s` (`0,77s`) | **`31,50 tok/s`** | **`76,22%`** *(Full 164)* | **`87,00%`** *(GSM-100)* | **`100,0%`** (`8K`, `12/12`) |
| **`Qwen2.5-3B p2`** *(sem KD)* | `1.863 MB` | **`8K–32K` (`BF16`)** | **`1.382 tok/s`** (`0,37s`) | **`65,18 tok/s`** | **`59,76%`** *(Full 164)* | **`72,50%`** *(GSM-200)* | **`100%` (`8K` e `16K`)** / `75%` (`32K`) |
| **`Qwen2.5-3B v11_kd`** | `1.557 MB` | `1K–8K` | **`2.451 tok/s`** (`0,21s`) | **`61,7–77,5 tok/s`** | `42,50%` *(HE-40)* | `43,33%` *(GSM-30)* | — |
| **`Qwen1.5-MoE-A2.7B KD50`** | `5.590 MB` | `2K` (`FP8`) | — | **`71,73 tok/s`** (`dyn0`) | `35,00%` *(HE-40)* | `46,67%` *(GSM-30)* | — |
| *Ref: `Ollama Qwen2.5-7B Q4_K_M`* | `~4.700 MB` | `8K` | — | `60,66 tok/s` | `82,32%` *(Full 164)* | `92,00%` *(GSM-100)* | `100,0%` (`8K`, `12/12`) |
| *Ref: `Ollama Qwen2.5-3B Q4_K_M`* | `~2.050 MB` | `8K` | — | `109,58 tok/s` | `65,24%` *(Full 164)* | `77,50%` *(GSM-200)* | `83,33%` (`8K`, `10/12`) |
| *Ref: `Ollama Qwen2.5-14B Q4_K_M`* | `~8.990 MB` | `2K` *(offload)* | `491 tok/s` (`1,26s`) | `9,46 tok/s` | — | — | Inviável em 8 GB sem *spill* |

> [!IMPORTANT]
> **Destaque Estratégico (`Qwen3-14B p3d` vs. `Qwen2.5-7B p2`):** Ambos ocupam praticamente o mesmo espaço em disco (**`4,40 GB` vs. `4,34 GB`**) e rodam na mesma velocidade (**`~32 tok/s` com `8K KV BF16` e `100%` no `RULER 8K`**), mas o `Qwen3-14B p3d` carrega **o dobro de parâmetros (`14,8B`)** e ainda está com `kd_steps = 0` — tornando-o o candidato mais forte para uma rodada rápida de `V12 KD` ou `p3d_plus`.

---

## Parte 2 — Propensão de Modelos Maiores que Valem o Teste e Métricas Esperadas

### 2.1. Equações Rápidas de Dimensionamento (Sem Rodar GPU)

Antes de baixar qualquer GGUF `Q8_0`/`BF16`, a viabilidade física e a velocidade esperada podem ser previstas com erro `< 8%` usando três fórmulas calibradas nos experimentos da `v2.0`:

1. **Pesos Residentes na GPU (`VRAM_pesos`):**
   $$\text{VRAM}_{\text{pesos}} \approx \frac{(P_{\text{total}} - V \cdot d) \times \text{bpw}_{\text{perfil}}}{8}$$
   onde $P_{\text{total}}$ é o número total de parâmetros, $V \cdot d$ são os parâmetros do `token_embd.weight` (que ficam na CPU RAM; se o modelo tiver *tied embeddings*, `output.weight` continua na GPU), e $\text{bpw}_{\text{perfil}}$ vem da Tabela 1.2 (`p3d ≈ 2,38`, `p3d_plus ≈ 2,66`, `p3c ≈ 3,30`, `p2 ≈ 5,05`, `moe_asym ≈ 2,65`).

2. **Custo de KV-Cache (`VRAM_KV`):**
   $$\text{VRAM}_{\text{KV}} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times S_{\max} \times B_{\text{dtype}}$$
   onde $B_{\text{dtype}} = 1$ byte para `KV FP8` e $2$ bytes para `KV BF16`.

3. **Velocidade de Decode `M=1` (*Roofline Efetivo* da `v2.0`):**
   $$\text{TPS}_{\text{decode}} \approx \frac{\eta \times \text{BW}_{\text{GPU}}}{\text{Bytes}_{\text{ativos por token}}}$$
   onde a eficiência sustentável de ponta a ponta da rede completa em Triton + `CUDAGraph` na `v2.0` é **$\eta \approx 0,48\text{ a }0,55$** (ex.: `132–150 GB/s` úteis numa RTX 5060 de `272 GB/s`). Em modelos **MoE**, $\text{Bytes}_{\text{ativos por token}}$ conta apenas Atenção + Shared Expert + `Top-K` experts roteados!

---

### 2.2. Checklist de Compatibilidade Arquitetural (`FWHT128`)

| Família / Modelo | `arch` GGUF | `dim` / `ffn_dim` (`% 128 == 0`?) | Status na `v2.0` | Observação Técnica |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen2.5` / `Qwen2.5-Coder` (`14B`, `32B`, `72B`)** | `qwen2` | `5120` / `13824` (`14B`), `27648` (`32B`), `29568` (`72B`) ✅ | ✅ **Pronto hoje** | Zero alteração de código; `Q8_0` amplamente disponível no HF. |
| **`DeepSeek-R1-Distill-Qwen` (`14B`, `32B`)** | `qwen2` | Idêntico ao `Qwen2.5-14B` / `32B` ✅ | ✅ **Pronto hoje** | Exige `max_seq >= 4096` (`KV FP8`) para cadeias longas `<think>`. |
| **`Qwen3` Denso (`8B`, `14B`, `32B`)** | `qwen3` | `4096`/`12288` (`8B`), `5120`/`17408` (`14B`), `5120`/`25600` (`32B`) ✅ | ✅ **Pronto hoje** | Suporte nativo a `QK-Norm` e `head_dim=128` explícito já validado. |
| **`Mistral-Nemo-12B` & `Mistral-Small-24B-2501`** | `mistral` | `5120` / `14336` (`12B`), `5120` / `32768` (`24B`) ✅ | ✅ **Pronto hoje** | `head_dim=128`, `n_kv=8`, RoPE intercalado já suportado em `dense_runtime.py`. |
| **`Llama-3.1-8B` & `Llama-3.3-70B-Instruct`** | `llama` | `4096` / `14336` (`8B`), `8192` / `28672` (`70B`) ✅ | ✅ **Pronto hoje** | GQA `n_kv=8` super enxuto (`KV FP8 8K` gasta só `262 MB` no `8B` e `655 MB` no `70B`!). |
| **`Qwen3-30B-A3B` (`30.5B` total / `3.3B` ativos)** | `qwen3moe` | `dim=2048`, `moe_dim=768` (`6×128`) ✅ | 🔧 **Pequena extensão (~45 linhas)** | Igual ao `qwen2moe` já implementado, porém **sem `shexp`** (shared expert) e **com `QK-Norm`** (`128` experts, `Top-8`). Altíssimo retorno! |
| **`Mixtral-8x7B` / `8x22B`** | `llama` (MoE) | `dim=4096`, `moe_dim=14336` (`8x7B`) ✅ | 🔧 **Pequena extensão (~35 linhas)** | `8` experts roteados (`Top-2`, ex.: `3 Hot L3 + 5 Cold L2*`), sem shared expert. |
| **`Gemma-2` (`9B`/`27B`) / `Gemma-3` (`12B`/`27B`)** | `gemma2`/`3` | Alinhado a `128`, mas usa **GeGLU + Softcapping + Sliding Window** | ❌ **Não suportado na `v2.0`** | Exigiria novo kernel de ativação GeGLU, `RMSNorm + 1.0` e máscara híbrida. Menor prioridade frente a Qwen3/Mistral. |

---

### 2.3. Ranking de Modelos Maiores que Mais Valem o Teste (e Métricas Esperadas)

#### Faixa 1 — Placas de `8 GB VRAM` (ex.: RTX 4060 / RTX 5060 — Teto WDDM `~7,03 GB`)

> **Por que `24B` e `32B` densos não cabem em 8 GB WDDM?** Mesmo no perfil extremo `p3d` (`~2,38 bpw`), um `24B` exige `~6,9 GB` só de pesos na GPU (sem espaço para KV-Cache/buffers no WDDM de `7,03 GB`), e um `32B` exige `~9,4 GB`. Em **8 GB**, o teto ótimo absoluto são **densos de `12B–14B`** e **MoEs de `14B–16B` totais**.

| Prioridade | Modelo Candidato & Perfil | Tamanho Disco / VRAM Pesos | KV-Cache Seguro (8 GB WDDM) | Decode Esperado (`RTX 5060`) | Métricas de Qualidade Esperadas | Por que vale o teste? |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **🥇 1º** | **`Qwen3-14B` em `p3d + V12 KD (80 steps)`** | `4,40 GB` / `~3,65 GB` GPU | **`8K KV BF16`** (`2,6 GB`) ou **`16K KV FP8`** (`1,3 GB`) | **`31,5 – 32,5 tok/s`** | `HumanEval-164`: **`72% – 76%`** (+6 a +10 p.p.)<br>`GSM8K-100`: **`78% – 83%`**<br>`RULER-8K/16K`: **`100%`** | Já temos o `p3d` pronto (`65,85%` HE / `71%` GSM sem KD); `V12 KD` recupera precisão sem adicionar 1 byte nem perder `0,1 tok/s`. |
| **🥈 2º** | **`Qwen3-14B` em `p3d_plus`** *(e opcional KD)* | `~4,88 GB` / `~4,12 GB` GPU | **`8K KV FP8`** (`655 MB`) + `Full` prefill | **`27,5 – 29,5 tok/s`** | `HumanEval-164`: **`75% – 80%`**<br>`GSM8K-100`: **`79% – 84%`**<br>`RULER-8K`: **`100%`** | Protege `ffn_down` em `GPTQ L=3` (a lição chave do `p3c`), eliminando a queda de código do `p3d` puro e ainda sobrando `> 1,8 GB` livres em 8 GB! |
| **🥉 3º** | **`Qwen2.5-Coder-14B-Instruct` (`p3c` / `p3d_plus`)** | `5,42 GB` (`p3c`) ou `~4,75 GB` (`p3d_plus`) | `2K–4K` (`p3c`) ou **`8K KV FP8`** (`p3d_plus`) | **`21 – 29 tok/s`** | `HumanEval-164`: **`85% – 89%`**<br>`MBPP`: **`82% – 86%`**<br>`RULER-8K`: **`100%`** | Especialista puro de programação: em 8 GB VRAM entrega qualidade de código superior a modelos genéricos `32B`, 100% compatível hoje. |
| **4º** | **`DeepSeek-R1-Distill-Qwen-14B` (`p3d_plus`)** | `~4,75 GB` / `~4,05 GB` GPU | **`8K KV FP8`** (`786 MB`) | **`27 – 30 tok/s`** | `GSM8K`: **`86% – 91%`**<br>`MATH-500`: **`72% – 78%`** | Raciocínio matemático profundo exige `4K–8K` tokens de `<think>`; o perfil `p3d`/`p3d_plus` abre exatamente esse espaço em 8 GB. |
| **5º** | **`Mistral-Nemo-Instruct-2407 (12.2B)` (`p3c` / `p3d_plus`)** | `~4,65 GB` (`p3c`) / `~4,05 GB` (`p3d_plus`) | **`8K KV FP8`** (`524 MB`) | **`25 – 34 tok/s`** | `HumanEval-164`: **`68% – 73%`**<br>`GSM8K`: **`78% – 82%`**<br>`RULER-8K/16K`: **`100%`** | Valida em escala real o caminho `arch=mistral` (`dim=5120`, `head_dim=128`), ótimo em PT-BR/multilíngue e contexto longo (`128K` nativo). |
| **6º** | **`Qwen3-8B` / `Llama-3.1-8B-Instruct` (`p3c` ou `p2`)** | `~3,25 GB` (`p3c`) / `~4,55 GB` (`p2`) | **`16K–32K KV FP8`** (`524 MB–1,05 GB`) | **`32 – 46 tok/s`** | `HumanEval-164`: **`72% – 78%`**<br>`GSM8K`: **`82% – 87%`**<br>`RULER-16K`: **`100%`** | Alternativa ultra-rápida para agentes com contexto de `16K–32K` tokens onde um `14B` ficaria apertado. |

---

#### Faixa 2 — Placas de `12 GB VRAM` (ex.: RTX 4070 / RTX 5070 / RTX 3060 12GB — Teto WDDM `~10,6 GB`)

Aqui o HPKIA desbloqueia modelos que **jamais cabem em `Q4_K_M`** (`15–19 GB`) sem *offload* severo:

| Prioridade | Modelo Candidato & Perfil | Tamanho Disco / VRAM Pesos | KV-Cache Seguro (12 GB WDDM) | Decode Esperado (`RTX 4070/5070`, `504–672 GB/s`) | Métricas de Qualidade Esperadas | Impacto Estratégico |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **🥇 1º** | **`Qwen3-30B-A3B` (`moe_asym`: `32 Hot L3 + 96 Cold L2*`)** *(após habilitar `qwen3moe`)* | `~9,4 GB` / **`~8,8 GB` GPU** *(vs. `18,6 GB` em `Q4_K_M`!)* | **`4K–8K KV FP8`** (`393–786 MB`) + `Chunk512` | **`65 – 95 tok/s`** *(lê só `3,3B` ativos!)* | `HumanEval-164`: **`87% – 91%`**<br>`GSM8K-100`: **`89% – 93%`**<br>`RULER-8K`: **`100%`** | **O maior salto qualidade×velocidade possível:** inteligência de classe `30B` rodando a quase `80 tok/s` numa GPU intermediária de 12 GB! |
| **🥈 2º** | **`Mistral-Small-24B-Instruct-2501 (24B)` (`p3d_plus` / `p3d`)** | `~7,4 GB` (`p3d`) / `~8,1 GB` (`p3d_plus`) *(vs. `14,5 GB` `Q4_K_M`)* | **`8K KV FP8`** (`524 MB`) | **`28 – 42 tok/s`** | `HumanEval-164`: **`82% – 86%`**<br>`GSM8K-100`: **`87% – 91%`**<br>`RULER-8K`: **`100%`** | **Compatível hoje sem mudar código!** Coloca um denso `24B` moderno 100% em VRAM em 12 GB. |

---

#### Faixa 3 — Placas de `16 GB VRAM` (ex.: RTX 4060 Ti 16GB / RTX 5060 Ti 16GB / RX 7800 XT — Teto WDDM `~14,5 GB`)

Em placas de 16 GB, o grande gargalo do ecossistema GGUF/Ollama é a família **`32B`**, pois um `32B Q4_K_M` pesa **`19,8 GB`** e transborda `~5 GB` para a RAM DDR4/DDR5, derrubando a geração para `3–6 tok/s`. Com o HPKIA:

| Prioridade | Modelo Candidato & Perfil | Tamanho Disco / VRAM Pesos | KV-Cache Seguro (16 GB WDDM) | Decode Esperado (`5060 Ti 16GB`, `448 GB/s`) | Métricas de Qualidade Esperadas | Impacto Estratégico |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **🥇 1º** | **`Qwen3-32B` (`p3d_plus` ou `p3c`)** | `~10,5 GB` (`p3d_plus`) / `~12,8 GB` (`p3c`) *(vs. `19,8 GB` `Q4_K_M`!)* | **`8K–16K KV FP8`** (`1,05–2,10 GB`) | **`17 – 24 tok/s`** *(3,5× a 5× o `Q4_K_M` c/ offload!)* | `HumanEval-164`: **`88% – 92%`**<br>`GSM8K-100`: **`90% – 94%`**<br>`RULER-16K`: **`100%`** | **100% compatível hoje!** Transforma qualquer GPU de 16 GB numa estação capaz de rodar `32B` denso sem tocar no PCIe. |
| **🥈 2º** | **`Qwen2.5-Coder-32B-Instruct` (`p3d_plus` / `p3c`)** | `~10,8 GB` (`p3d_plus`) / `~13,1 GB` (`p3c`) | **`8K–12K KV FP8`** | **`16 – 23 tok/s`** | `HumanEval-164`: **`89% – 92%`** *(nível Claude 3.5 Sonnet / GPT-4o em código)* | Melhor modelo aberto de engenharia de software para rodar localmente na LAN (`v2.1` + Cline/Continue). |
| **🥉 3º** | **`Qwen3-30B-A3B` (`moe_asym` c/ `48 Hot L3 + 80 Cold L2*`)** | `~10,2 GB` / `~9,6 GB` GPU | **`16K–32K KV FP8`** (`1,5–3,1 GB`) | **`70 – 105 tok/s`** | `HumanEval-164`: **`89% – 92%`**<br>`RULER-16K`: **`100%`** | Agente autônomo de altíssima velocidade com contexto amplo para repositórios inteiros. |

---

#### Faixa 4 — Placas de `24 GB VRAM` (ex.: RTX 3090 / RTX 4090 — Teto `~22,2 GB` WDDM / `23,5 GB` Linux)

| Prioridade | Modelo Candidato & Perfil | Tamanho Disco / VRAM Pesos | KV-Cache Seguro (24 GB) | Decode Esperado (`RTX 4090`, `1.008 GB/s`) | Métricas de Qualidade Esperadas | Impacto Estratégico |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **🥇 1º** | **`Llama-3.3-70B-Instruct` (`p3d`)** | `~20,4 GB` / **`~19,6 GB` GPU** *(vs. `42,5 GB` `Q4_K_M`!)* | **`4K–8K KV FP8`** (`655 MB` p/ `8K` graças a `n_kv=8`!) + `Chunk512` | **`22 – 28 tok/s`** | `HumanEval-164`: **`84% – 88%`**<br>`GSM8K-100`: **`91% – 94%`**<br>`RULER-8K`: **`100%`** | Coloca um **`70B` denso inteiro em uma única GPU de 24 GB** sem precisar de dual-GPU! |
| **🥈 2º** | **`Mixtral-8x7B-Instruct` (`46.7B` em `moe_asym`)** | `~14,8 GB` / `~14,5 GB` GPU *(vs. `26,4 GB` `Q4_K_M`)* | **`16K–32K KV FP8`** (`2,1–4,2 GB`) | **`55 – 80 tok/s`** | `HumanEval-164`: **`72% – 76%`**<br>`GSM8K`: **`78% – 82%`** | Cabe com `32K` de contexto em 1× 24 GB. |

---

### 2.4. Pequena Extensão Recomendada no Próximo Ciclo de GPU (`qwen3moe`)

Quando a GPU estiver livre, a adição de maior alavancagem no código da `v2.0` (apenas ~45 linhas entre `converter.py` e `moe_runtime.py`) é habilitar **`general.architecture == "qwen3moe"`** para o **`Qwen3-30B-A3B`**:
1. Em `converter.py` (`convert_moe_to_hpkia_binary`): tornar `ffn_gate_inp_shexp` / `ffn_*_shexp` opcionais (`has_shared_expert = f"{p}.ffn_gate_shexp.weight" in t_infos`) e serializar `attn_q_norm.weight` / `attn_k_norm.weight` quando presentes (exatamente como já faz o `convert_dense_to_hpkia`).
2. Em `moe_runtime.py`: pular o ramo do *Shared Expert* quando `has_shared_expert == False`, aplicar `QK-Norm` antes do RoPE e parametrizar `top_k = meta.expert_used_count` (`8` no `Qwen3-30B-A3B` vs. `4` no `Qwen1.5-MoE`).

---

## Parte 3 — Como Implementar a `v2.1` em um Módulo Separado (`hpkia-node`)

### 3.1. Por que Separar a `v2.1` em Outra Pasta / Repositório?

Manter `main v2/` (`hpkia-v2` Python/Triton) **100% isolado** da `v2.1` (`hpkia-node` Go + SQLite + HTTP LAN) traz quatro ganhos diretos:
1. **Zero poluição de toolchain:** quem quer apenas comprimir modelos, destilar ou estudar os kernels Triton instala `main v2/` com `pip` sem precisar de compilador Go ou SQLite.
2. ** Ciclo de release independente:** melhorias de rede LAN, autenticação Bearer, fila de requisições, interface Web ou endpoints Ollama/OpenAI evoluem sem tocar nos testes TDD de GPU da `v2.0`.
3. **Contrato IPC rígido desde o Dia 1:** como o Go não compartilha árvore de código com o Python, a fronteira IPC (`NDJSON` via `stdio` ou socket local) fica obrigatoriamente limpa — preparando o terreno exato para plugar o binário C++/CUDA da **`v3.0`** no futuro.
4. **Licenciamento flexível:** o núcleo e formato `.hpkia` em `main v2/` permanecem `Apache 2.0` puro, enquanto o módulo `v2.1` pode ser distribuído em paralelo como binário Go *single-executable*.

---

### 3.2. Topologia Recomendada entre os Dois Módulos

```text
Projetos/
├── main v2/                          # Repositório 1: hpkia-engine-v2 (Python/Triton, INTOCADO)
│   ├── pyproject.toml                # Exporta pacote `engine.v2_triton`
│   ├── specs/                        # Schemas JSON compartilhados (format & bench)
│   └── engine/v2_triton/             # load_runtime, convert_to_hpkia, distill_hpkia, BenchmarkRunner
│
└── hpkia-v2.1-node/                  # Repositório 2 (NOVO, Separado): Go Control Plane + LAN Gateway
    ├── go.mod                        # Zero CGO (usa modernc.org/sqlite puro Go)
    ├── cmd/
    │   └── hpkia/
    │       └── main.go               # Binário único: pull | pack | distill | run | serve | bench | ps
    ├── pkg/
    │   └── hpkiaformat/
    │       └── reader.go             # Leitor puro Go do header binário .hpkia (zero Python!)
    ├── internal/
    │   ├── domain/                   # Entidades Cartridge, RuntimeLease, InferenceRequest
    │   ├── ports/                    # EngineWorkerPort, CatalogRepoPort, DownloaderPort
    │   ├── catalog/                  # SQLite WAL (models, cartridges, benchmarks, api_tokens)
    │   ├── downloader/               # HTTP Range multi-conexão + retomada + SHA256
    │   ├── worker/                   # Supervisor Go do subprocesso GPU + cliente NDJSON IPC
    │   └── gateway/                  # HTTP Router: OpenAI (/v1/*) + Ollama (/api/*) + Auth LAN
    └── bridge/
        └── pyworker_v2.py            # Adaptador fino (~120 linhas) que importa `engine.v2_triton`
```

> [!TIP]
> **O Segredo do Desacoplamento (`bridge/pyworker_v2.py`):** O repositório `main v2/` **não precisa de nenhuma alteração**! Basta instalar `main v2/` de forma editável no `.venv` (`pip install -e "../main v2"`) e colocar o pequeno script `bridge/pyworker_v2.py` dentro do repositório `hpkia-v2.1-node/`. Esse script apenas lê comandos JSON em `stdin`, chama `load_runtime()` / `generate_stream()` do pacote `engine.v2_triton` e devolve eventos JSON em `stdout`!

---

### 3.3. Protocolo IPC Enxuto (`EngineWorkerPort` sobre `NDJSON` via `stdio` ou Named Pipe)

Usar **NDJSON (`1` objeto JSON por linha) sobre `stdin`/`stdout` dedicados** (redirecionando `print`/logs normais do Python para `stderr` no início do `pyworker_v2.py` com `sys.stdout = real_ipc_pipe; sys.stdout_log = sys.stderr`) elimina problemas de firewall no Windows, não abre portas TCP extras e funciona identicamente em Windows e Linux — e será trivial de implementar em `C++20` (`std::getline`) na `v3.0`:

```jsonc
// 1. Go -> Worker: Carregar cartucho na GPU
{"id":"req-1","op":"load","path":"models/qwen3_14b_p3d.hpkia","max_seq":"auto","kv_dtype":"auto","prefill_mode":"auto"}
// Worker -> Go: Pronto + telemetria negociada
{"id":"req-1","type":"ready","stats":{"arch":"qwen3","profile":"p3d","max_seq":8192,"prefill_mode":"Full","cuda_free_mb":1180}}

// 2. Go -> Worker: Gerar tokens em streaming (já formatado ou lista de mensagens)
{"id":"req-2","op":"generate","messages":[{"role":"user","content":"Explique RVQ em 3 linhas."}],"max_tokens":256,"temperature":0.0,"thinking":false}
// Worker -> Go: Eventos token a token (convertidos pelo Go em SSE `data: {...}` OpenAI ou NDJSON Ollama)
{"id":"req-2","type":"token","text":"A "}
{"id":"req-2","type":"token","text":"quantização..."}
{"id":"req-2","type":"done","prompt_tokens":29,"completion_tokens":48,"prefill_tps":940.2,"decode_tps":32.1,"cuda_free_mb":1180}

// 3. Go -> Worker: Healthcheck / Unload / Shutdown limpo (chama runtime.close())
{"id":"req-3","op":"unload"}
{"id":"req-3","type":"ok"}
```

**Detalhe Crítico no Adaptador `bridge/pyworker_v2.py`:**
- Na linha 1 do `pyworker_v2.py`, capture `ipc_out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)` e redirecione `os.dup2(2, 1)` (`stdout → stderr`). Assim, **qualquer `print()` interno do PyTorch, Triton ou `DenseRuntime` vai automaticamente para `stderr` (logado pelo Go)**, mantendo o canal `ipc_out` 100% puro com NDJSON!
- Serialização de GPU: como o `CUDAGraph` da `v2.0` é `M=1` (*single-sequence*), o supervisor Go coloca um `sync.Mutex` / fila `chan InferenceJob` com timeout e cancelamento de contexto (`http.Request.Context()`): se o cliente LAN fechar a aba do navegador, o Go envia `{"id":"req-2","op":"cancel"}` e interrompe o loop `for chunk in runtime.generate_stream(...)` no token seguinte, poupando GPU!

---

### 3.4. Roteiro Passo a Passo para Implementar a `v2.1` (5 Fases Curtas)

1. **Fase 1 — Bootstrap Go & Leitor `.hpkia` Zero-Copy (`pkg/hpkiaformat`):**
   - Criar `hpkia-v2.1-node/go.mod` (`go 1.23+`, `modernc.org/sqlite`).
   - Implementar `ReadHeader(path string) (*Header, int64, error)` lendo os `5` bytes `HPKIA` + `uint64 LE` + `json.Unmarshal`. Isso permite que `hpkia list` e `/api/tags` listem todos os modelos instantaneamente em `< 1 ms` **sem subir Python nem usar VRAM**.
2. **Fase 2 — Catálogo SQLite WAL (`internal/catalog`):**
   - Criar tabelas `cartridges` (caminho, SHA256, `arch`, `profile`, `size_mb`, `kd_steps`), `benchmarks` (importando direto os JSONs validados pelo schema da `v2.0`) e `api_tokens` (hash SHA-256 dos tokens Bearer LAN).
3. **Fase 3 — Bridge `pyworker_v2.py` + Supervisor IPC Go (`internal/worker`):**
   - Escrever `bridge/pyworker_v2.py` (~120 linhas) importando `load_runtime`, `format_chatml_prompt`, `convert_to_hpkia`, `distill_hpkia` e `BenchmarkRunner` de `engine.v2_triton`.
   - Implementar no Go: *lazy load* no primeiro request, *keep-alive* configurável (ex.: descarregar da VRAM após `10 min` ocioso chamando `runtime.close()`), *auto-restart* em caso de crash e hot-swap de cartucho quando outro modelo é pedido na API.
4. **Fase 4 — Gateway HTTP Dual OpenAI + Ollama LAN (`internal/gateway`):**
   - **OpenAI:** `GET /v1/models`, `POST /v1/chat/completions` (com SSE `stream: true` e modo JSON normal), `POST /v1/completions`.
   - **Ollama (compatibilidade imediata com Open WebUI, Continue, Cline):** `GET /api/tags`, `POST /api/show`, `GET /api/ps` (exibindo VRAM livre e `tok/s` em tempo real!), `POST /api/chat` e `POST /api/generate`.
   - **Segurança LAN:** bind `127.0.0.1:11435` por padrão; ao passar `--lan 0.0.0.0:11435`, exigir `Authorization: Bearer <token>` (com flag explícita `--allow-lan-no-auth` para redes domésticas isoladas).
5. **Fase 5 — Downloader Paralelo Go & Orquestração CLI (`cmd/hpkia`):**
   - Implementar `hpkia pull Thi2011/HPKIA-Qwen3-14B-p3d` com conexões HTTP Range paralelas e barra de progresso nativa em Go, registrando automaticamente o `.hpkia` no SQLite e deixando-o pronto para `hpkia serve --lan`.
