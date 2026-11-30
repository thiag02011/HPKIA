# HPKIA v2.0 — Núcleo Aberto Enxuto (Python / Triton, Apache 2.0)

Versão oficial **`v2.0`** do motor **`.hpkia`**: conversor assimétrico (`FWHT128` + `RVQ`), destilador in-GPU (`V11 GPTQ-RVQ` + `V12 Codebook KD`), runtime *hardware-aware* (`Full` vs `Chunk512` automático e `dyn0` pós-KD no MoE), Chat CLI interativo em streaming e suíte de benchmark com saída JSON validada por schema.

## Estrutura

```text
main v2/
├── engine/
│   └── v2_triton/
│       ├── __init__.py
│       ├── __main__.py        # CLI: pack | distill | chat | bench | inspect | repack-moe
│       ├── contracts.py       # Dataclasses, validador JSON Schema e ABCs internas
│       ├── format.py          # Container binário HPKIA (mmap, zero pickle), GGUF e BPE
│       ├── kernels.py         # Kernels Triton autocontidos (Dense + MoE)
│       ├── converter.py       # Conversor local / hf:// / ollama:// (p1..p3c, moe_asym)
│       ├── distiller.py       # V11 GPTQ-RVQ e V12 Codebook KD (--train-from automático)
│       ├── dense_runtime.py   # DenseRuntime (Qwen2.5 / Qwen3 QK-Norm, Full/Chunk512)
│       ├── moe_runtime.py     # MoERuntime (binário puro, dyn0 pós-KD automático)
│       ├── chat_cli.py        # REPL interativo ChatML em streaming
│       └── bench_json.py      # Suíte speed/prefill/humaneval/gsm8k/ruler8k -> JSON
├── benchmarks/                # Relatórios JSON gerados
├── specs/                     # Schemas JSON oficiais (format & bench)
├── tests/                     # Suíte TDD e mocks (mock_gguf, mock_cuda, mock_runtime)
└── docs/                      # Documentação técnica e arquitetura
```

## Uso Rápido

```powershell
# 1. Converter GGUF (ou hf://org/repo/model.gguf) para cartucho .hpkia v2.0
python -m engine.v2_triton pack modelo.gguf --out qwen3_14b_p3c.hpkia --profile p3c

# 2. (Opcional) Destilar codebooks in-GPU (V12 KD com --train-from automático)
python -m engine.v2_triton distill qwen3_14b_p3c.hpkia --teacher modelo.gguf --out qwen3_14b_p3c_kd50.hpkia --steps 50

# 3. Conversar em streaming no terminal
python -m engine.v2_triton chat qwen3_14b_p3c.hpkia --max-seq auto --temperature 0.0

# 4. Gerar relatório JSON oficial de benchmark
python -m engine.v2_triton bench qwen3_14b_p3c.hpkia --tests speed,prefill,humaneval,gsm8k --out benchmarks/report.json

# 5. Inspecionar cabeçalho binário (CPU-only)
python -m engine.v2_triton inspect qwen3_14b_p3c.hpkia
```

## Testes TDD

```powershell
python -m unittest discover -s tests -t . -v
```
