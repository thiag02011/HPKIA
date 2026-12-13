# Changelog — HPKIA v3 Native (`hpkia-v3-native`)

## [v3.2.2] — 2026-12-08

### Otimizado
- **`lm_head` + `argmax` em lote (`S = 2..8`) dentro do `smallGraphExec`:**
  - `forwardBatchChunkDevice` em [dense_engine.go](native_driver/internal/runtime/dense_engine.go) executa `RMSNormBatch`/`FusedRMSFWHTBatch`, uma única projeção `lm_head` fundida para os `S` tokens (`dLogitsBatch`) e `fnArgmax` para as `S` posições (`dArgmaxBatch`) dentro do mesmo grafo CUDA.
  - `verifyDraftBatch` em [speculative.go](native_driver/internal/runtime/speculative.go) faz 1 cópia D2H de `S*4` bytes (`20 bytes`) + 1 `StreamSync` em `greedy` e lê `lm_head` apenas 1 vez por ciclo também em `sampled` (`sampleFromPtr`).

### Resultados Medidos na RTX 5060 (`KV = q8_0`, paridade greedy `True`)
- **Testes Go:** `go vet ./...` e `go test -count=1 ./...` — **100% PASS** nos 6 pacotes.
- **`Qwen2.5-7B p2` + `Qwen2.5-0.5B p2` (`8K q8_0`, `612 MB` livres):**
  - `spec_k=4` greedy: **`74,3–75,6 tok/s`** *(vs `67,0–68,5 tok/s` solo; `83,0%` aceitação; acima do Ollama `Q4_K_M` solo de `72,9 tok/s`)*.
  - `spec_k=5` sampled (`t=0.2, r=1.1`, `Draft 10%`): até **`67,0 tok/s`** (`72,0%` aceitação, vs `64,3 tok/s` solo).
- **`Qwen3-14B Extended (`p3d`)` + `Qwen2.5-0.5B p2` (`8K q8_0`, `272 MB` livres):**
  - `spec_k=4` greedy: **`44,1 tok/s`** *(vs `35,5 tok/s` solo, **+24%**; `84,6%` aceitação)*.
  - `spec_k=4` sampled (`t=0.2, r=1.1`): saltou de `29,3` para **`38,1 tok/s`** *(vs `34,7 tok/s` solo, **+30%** sobre `v3.2.1`; `71,2%` aceitação)*.
- **`Qwen3-14B Compact (`p3d+`)` + `Qwen2.5-0.5B p2` (`4K q8_0`, `237 MB` livres):**
  - `spec_k=4` sampled: **`31,4 tok/s`** *(vs `30,9 tok/s` solo)*.

---

## [v3.2.1] — 2026-12-08

### Adicionado / Otimizado
- **CUDA Graph para verificação `S = 5` (`spec_k = 4`) via `d_start_pos` na GPU:**
  - `hpkia_v3_qkv_rope_kv_write_batch` e `hpkia_v3_causal_gqa_prefill` em [prefill_ops.cu](src/kernels/prefill_ops.cu) passaram a aceitar `d_start_pos` opcional em memória de GPU.
  - `forwardBatchChunk` em [dense_engine.go](native_driver/internal/runtime/dense_engine.go) captura e reutiliza `smallGraphExec` para `S = 5` (`e.dPos`).
- **Alinhamento de `repeat_penalty` no `draft` ([speculative.go](native_driver/internal/runtime/speculative.go)):**
  - `SpeculativeGenerateStream` agora mantém `draftSeen` atualizado dentro do lote e passa `repPen` para `draft.sampleNext(0.0, 1.0, 0, repPen, draftSeen)`.

### Resultados Medidos na RTX 5060 (`Qwen2.5-7B p2` + `Qwen2.5-0.5B p2`, `8K q8_0`)
- **Testes Go:** `go vet ./...` e `go test -count=1 ./...` — **100% PASS** nos 6 pacotes.
- **Greedy (`temp=0.0`, `spec_k=4`, `83,0%` aceitação, paridade `True`):** **`71,3–73,4 tok/s`** *(vs `67,2–68,4 tok/s` solo)*.
- **Sampled (`temp=0.2, rep=1.1`):**
  - Full LMHead (`spec_k=5`): subiu de `57,9 tok/s` (`62,8%`) para **`61,0 tok/s` (`66,7%`)**.
  - `spec_k=4` (`612 MB` VRAM livres): chegou a **`68,3 tok/s` (`76,6%` aceitação)** superando os `65,0 tok/s` do `7B` solo.

---

## [v3.2.0] — 2026-12-08

### Adicionado
- **Kernels CUDA fundidos *Small-Batch* (`S = 2..8`) em [rvq_extra_gemv.cu](src/kernels/rvq_extra_gemv.cu):**
  - `hpkia_v3_fp8_gemm_small`, `hpkia_v3_rvq_g4_gemm_small` (`L=2/L=3`) e `hpkia_v3_rvq_g8_gemm_small` (`L=2/L=3/L=4`).
  - Lêm os pesos comprimidos 1 única vez por linha (1 linha/warp) e multiplicam pelos `S` tokens diretamente em registradores/L1, eliminando a materialização de ~14 GB de `BF16` na VRAM durante `verifyDraftBatch`.
  - Integrados em `prefillLinOnStream(..., useFusedSmall)` em [dense_engine.go](native_driver/internal/runtime/dense_engine.go) (ativo em `verifyDraftBatch`; `PrefillTokens` segue usando cuBLAS para prompts longos).
- **`lm_head` Dinâmico Opcional (por quantidade `1000..vocabSize` ou porcentagem `0.01..1.0`):**
  - Novo kernel `hpkia_v3_fp8_lmhead_indexed` em [rvq_extra_gemv.cu](src/kernels/rvq_extra_gemv.cu) computando apenas os `M` IDs ativos (`baseTopN + EOS + tokens únicos do prompt`).
  - API `SetLMHeadVocab(spec float64)` / `ActiveLMHeadVocab()` / `prepareDynamicLMHead(promptIDs)` em [dense_engine.go](native_driver/internal/runtime/dense_engine.go) com suporte em `sampleNext` (mapeamento `localIdx -> activeIDs[localIdx]` em greedy e sampled/`repeat_penalty`).
  - Exposto no protocolo NDJSON (`load` aceita `lmhead_vocab` e `draft_lmhead_vocab` opcionais; `status` reporta `lmhead_vocab`, `draft_lmhead_vocab` e `engine_version: "v3.2-native-cuda"`).
- **TDD ampliado em [speculative_test.go](native_driver/internal/runtime/speculative_test.go):**
  - `TestDynamicLMHeadVocabSelectionAndPromptInjection` (validação de erro `< 1000`, seleção por porcentagem, injeção de tokens do prompt, mapeamento de IDs em `sampleNext` com `temp=0.2/rep=1.1` e desativação com `0`).

### Validação & Benchmark Real (RTX 5060 — `Qwen2.5-7B p2` + `Qwen2.5-0.5B p2`, `8K q8_0`)
- **Testes Go:** `go vet ./...` e `go test -count=1 ./...` — **100% PASS** nos 6 pacotes (`bpe`, `cuda`, `embd`, `pagedkv`, `runtime`, `worker`).
- **Paridade Greedy (`temp=0.0`):** **`True`** em `spec_k=4`, `spec_k=5` e entre sessões (`Full LMHead` vs `Draft 10% Dynamic LMHead`).
- **Desempenho medido:**
  - `spec_k=4` (greedy): saltou de `40.2 tok/s` (`v3.1`) para **`71.0–72.2 tok/s`** (**+77%**, superando o `7B` solo de `66.9–68.1 tok/s`), mantendo **`83,0%`** de aceitação (`44/53`).
  - `Draft 10% Dynamic LMHead` (`15.194` de `151.936` tokens): manteve **`83,0%`** de aceitação e paridade 100% lossless (`71.7–72.2 tok/s`, `621 MB` VRAM livres).
  - `temp=0.2, rep=1.1`: `56.3–57.9 tok/s` (vs `39.1–39.9` na `v3.1`, `+45%`; `7B` solo `64.6–65.3 tok/s` dentro de CUDA Graph).

---

## [v3.1.0] — 2026-12-08

### Adicionado
- **Speculative Decoding lossless (`draft + target` na mesma GPU):**
  - Novo módulo [speculative.go](native_driver/internal/runtime/speculative.go) com `SpeculativeGenerateStream`, `verifyDraftBatch`, `buildAcceptPlan` e verificação de compatibilidade de tokenizador (`tokenizersCompatible`, suportando diferenças de padding de vocabulário como `Qwen2.5-7B 152064` vs `Qwen2.5-0.5B 151936`).
  - Refatoração de `PrefillTokens` em [dense_engine.go](native_driver/internal/runtime/dense_engine.go) extraindo `forwardBatchChunk(ids, startPos)` para reuso na verificação em lote de `K+1` tokens com *early-exit* no `lm_head` na primeira divergência e rollback automático de KV-Cache por `pos`.
  - Protocolo NDJSON atualizado em [handler.go](native_driver/internal/worker/handler.go) e [main.go](native_driver/cmd/hpkia-worker-v3/main.go):
    - `load` aceita `draft_cartridge_path` e `draft_kv_dtype` opcionais;
    - `generate` aceita `spec_k` (padrão `5` quando há draft carregado; `0` força decode padrão);
    - `status` reporta `draft_loaded`, `draft_cartridge_path` e `engine_version: "v3.1-native-cuda"`;
    - `done.stats` reporta `draft_tokens` e `accepted_tokens`.
- **Suíte TDD em [speculative_test.go](native_driver/internal/runtime/speculative_test.go):**
  - `TestSpeculativeAcceptPlan` (aceitação total + bônus + sync do draft, aceitação parcial, rejeição total);
  - `TestSpeculativeGreedyEquivalenceAndVocabGuard` (equivalência exata greedy solo vs especulativo em aceitação e rejeição, `stop` e cancelamento no meio do lote, amostragem `temp=0.2 / repPen=1.1`, compatibilidade de vocabulário com padding e rejeição de tokenizador incompatível).

### Otimizado
- **Otimização de `sampleNext` (`temp > 0` / `repeat_penalty != 1.0`) em [dense_engine.go](native_driver/internal/runtime/dense_engine.go):**
  - Leitura *zero-copy* de `hostLogits` como `[]float32`, *stamp* reutilizável sem alocar `map` no `repeat_penalty`, e pré-filtro `maxLogit - 20*temp` antes do `sort.Slice` (eliminando ordenação de 151.936 logits na CPU por token).
  - Ganho medido na **RTX 5060 (`8K q8_0`, `temp=0.2`, `repeat_penalty=1.1`)**:
    - `Qwen2.5-3B p2`: `20.3` → **`127.3 tok/s`** (**6,27×**)
    - `Qwen2.5-7B p2`: `18.5` → **`64.9 tok/s`** (**3,51×**)
    - `Qwen3-14B p3d+`: `14.4` → **`33.1 tok/s`** (**2,30×**)

### Validação & Benchmark Real (RTX 5060 8 GB)
- **Testes Go:** `go vet ./...` e `go test -count=1 ./...` — **100% PASS** nos 6 pacotes (`bpe`, `cuda`, `embd`, `pagedkv`, `runtime`, `worker`).
- **Teste ao vivo `Qwen2.5-7B p2` + `Qwen2.5-0.5B p2` (`8K q8_0`, `544 MB` VRAM livres):**
  - **Paridade Greedy (`temp=0.0`):** **`True`** (100% idêntico byte a byte ao `7B p2` solo em `spec_k=4` e `spec_k=5`).
  - **Taxa de Aceitação do Draft `0.5B`:** **`83,0%`** (`44/53` em `spec_k=4`) e **`73,8%`** (`45/61` em `spec_k=5`).
  - **Velocidade atual:** `68.3 tok/s` (solo) vs `44.9 tok/s` (`spec_k=5`, greedy) e `65.2` vs `39.9 tok/s` (`temp=0.2, rep=1.1`).
  - **Diagnóstico de gargalo identificado:** a verificação atual reutiliza `prefillLinOnStream`, que descompacta todos os pesos do `7B` para `BF16` na VRAM (~14 GB de escrita+leitura) por lote — ótimo para `S=512`, mas ~6× mais pesado que 1 GEMV para `S=5..6`. **Próximo passo (`v3.2`):** kernel fundido *small-batch* (`S=2..8`) de RVQ GEMM em registradores (sem materializar BF16 na VRAM) para converter os **83% de aceitação** em aceleração líquida acima de `100+ tok/s`.
