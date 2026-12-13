# HPKIA v2.1 Node (`Control Plane Go + IPC Worker GPU`)

Módulo separado do núcleo Python/Triton (`../main v2/`) que implementa o **Control Plane em Go** com catálogo **SQLite WAL**, parser binário puro `.hpkia v2.0` e leitor de metadados GGUF em Go puro, resolvedor de blobs locais `ollama://` + downloader resumível `hf://`/`https://`, orquestração de pipeline (`pack`, `distill`, `bench`), supervisor IPC **NDJSON** agnóstico (pronto para troca *drop-in* pelo futuro motor nativo **`v3.0`** em C++/CUDA/HIP) e **Gateway HTTP LAN** compatível com **OpenAI (`/v1/*`)** e **Ollama (`/api/*`)**.

## Compilação e Testes

```powershell
go test -v ./...
go build -o hpkia.exe ./cmd/hpkia
```

## Comandos Principais

```powershell
# 1. Inspecionar cabeçalho binário .hpkia (zero Python)
.\hpkia.exe inspect "..\main llm compressor\qwen3_14b_p3d.hpkia"

# 2. Diagnosticar GPU/WDDM e catálogo SQLite WAL
.\hpkia.exe doctor

# 3. Descobrir e registrar cartuchos *.hpkia existentes
.\hpkia.exe scan --dir "..\main llm compressor"
.\hpkia.exe list

# 4. Ingestão (hf://, https://, ollama:// ou GGUF local)
.\hpkia.exe pull --source "ollama://qwen2.5:3b"
.\hpkia.exe pull --source "hf://unsloth/Qwen3-14B-GGUF:Qwen3-14B-Q4_K_M.gguf"

# 5. Conversão, Destilação V12 KD e Benchmark com histórico no SQLite
.\hpkia.exe pack --source "ollama://qwen2.5:3b" --alias qwen25_3b_p2 --profile p2
.\hpkia.exe distill --src qwen3_14b_p3d --teacher "..\main llm compressor\models\Qwen3-14B-Q4_K_M.gguf" --steps 50
.\hpkia.exe bench --model qwen25_3b_p2 --tests speed,prefill
.\hpkia.exe jobs
.\hpkia.exe benchmarks

# 6. Chat interativo direto no terminal via IPC worker
.\hpkia.exe run --model qwen25_3b_p2

# 7. Servir em localhost ou LAN (OpenAI /v1/* + Ollama /api/*)
.\hpkia.exe serve --addr 127.0.0.1:11435 --scan-dir "..\main llm compressor"

# LAN segura (exige --token ou HPKIA_API_TOKEN)
.\hpkia.exe serve --addr 0.0.0.0:11435 --token "SEU_TOKEN_SECRETO" --allow-cidr "192.168.1.0/24,127.0.0.1/32"

# 8. Executar com o motor nativo v3.0 (Zero-Python / Zero-Triton / CUDAGraph + cuBLAS)
.\hpkia.exe serve --addr 127.0.0.1:11435 --scan-dir "..\main llm compressor" --worker-bin "..\hpkia-v3-native\native_driver\hpkia-worker-v3.exe"
```

> **Worker Nativo (`v3.0` → `v3.2.2`):** o motor nativo em `../hpkia-v3-native/` (100% Go + CUDA nativo) atinge `129,97 tok/s` no `Qwen2.5-3B p2`, `65,83–75,6 tok/s` no `Qwen2.5-7B p2` e `44,1 tok/s` no `Qwen3-14B p3d` na RTX 5060.
