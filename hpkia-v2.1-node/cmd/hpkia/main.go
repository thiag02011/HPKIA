// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"hpkia/internal/adapters/inbound/httpapi"
	"hpkia/internal/adapters/outbound/db"
	"hpkia/internal/adapters/outbound/gpuprobe"
	"hpkia/internal/adapters/outbound/hf"
	"hpkia/internal/adapters/outbound/worker"
	"hpkia/internal/application/usecases"
	"hpkia/internal/domain"
	"hpkia/pkg/hpkiaformat"
)

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(2)
	}

	sub := os.Args[1]
	args := os.Args[2:]
	switch sub {
	case "inspect":
		cmdInspect(args)
	case "doctor":
		cmdDoctor(args)
	case "scan":
		cmdScan(args)
	case "register":
		cmdRegister(args)
	case "list":
		cmdList(args)
	case "pull":
		cmdPull(args)
	case "pack":
		cmdPack(args)
	case "distill":
		cmdDistill(args)
	case "bench":
		cmdBench(args)
	case "jobs":
		cmdJobs(args)
	case "benchmarks":
		cmdBenchmarks(args)
	case "run":
		cmdRun(args)
	case "serve":
		cmdServe(args)
	case "-h", "--help", "help":
		printUsage()
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n", sub)
		printUsage()
		os.Exit(2)
	}
}

func printUsage() {
	fmt.Print(`HPKIA v2.1 Control Plane (Go + IPC GPU Worker — v3.0 Drop-in Ready)

Usage:
  hpkia inspect    <file.hpkia>                  Validate & print pure-binary HPKIA header (zero Python)
  hpkia doctor     [--db path]                   Probe GPU/WDDM VRAM & verify SQLite WAL catalog
  hpkia scan       --dir <folder> [--db path]    Discover and register all *.hpkia cartridges in folder
  hpkia register   --alias <name> --file <path>  Register a single cartridge under an alias
  hpkia list       [--db path]                   List registered cartridges in SQLite catalog
  hpkia pull       --source <uri> [--raw-dir]    Resolve/download hf://, https://, ollama:// or local GGUF
  hpkia pack       --source <uri> [--profile]    Convert GGUF to .hpkia, track job & register in SQLite
  hpkia distill    --src <alias|path> --teacher  Run V12 Codebook KD, track job & register in SQLite
  hpkia bench      --model <alias|path> [flags]  Run v2.0 benchmark suite & persist metrics in SQLite
  hpkia jobs       [--db path] [--limit 20]      Show recent pack/distill optimization jobs
  hpkia benchmarks [--db path] [--limit 20]      Show persisted benchmark history
  hpkia run        --model <alias|path> [flags]  Interactive streaming terminal chat via IPC worker
  hpkia serve      [flags]                       Start OpenAI (/v1/*) + Ollama (/api/*) LAN Gateway
`)
}

func defaultDBPath() string {
	if env := os.Getenv("HPKIA_DB_PATH"); env != "" {
		return env
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "hpkia_catalog.db"
	}
	return filepath.Join(home, ".hpkia", "catalog.db")
}

func defaultV2Dir() string {
	if env := os.Getenv("HPKIA_V2_DIR"); env != "" {
		return env
	}
	sibling := filepath.Join("..", "main v2")
	if st, err := os.Stat(sibling); err == nil && st.IsDir() {
		abs, _ := filepath.Abs(sibling)
		return abs
	}
	return "."
}

func defaultPythonBin() string {
	if env := os.Getenv("HPKIA_PYTHON"); env != "" {
		return env
	}
	venvPy := filepath.Join("..", "main llm compressor", ".venv", "Scripts", "python.exe")
	if _, err := os.Stat(venvPy); err == nil {
		abs, _ := filepath.Abs(venvPy)
		return abs
	}
	return "python"
}

func defaultRawDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return filepath.Join("models", "raw")
	}
	return filepath.Join(home, ".hpkia", "raw")
}

func cmdInspect(args []string) {
	if len(args) < 1 {
		log.Fatal("usage: hpkia inspect <file.hpkia>")
	}
	hdr, err := hpkiaformat.ReadHeader(args[0])
	if err != nil {
		log.Fatalf("inspect failed: %v", err)
	}
	out := map[string]any{
		"file":           args[0],
		"file_size_mb":   fmt.Sprintf("%.2f", float64(hdr.FileSizeBytes)/(1024*1024)),
		"payload_offset": hdr.PayloadOffset,
		"tensor_count":   len(hdr.Index),
		"format_version": hdr.Meta.FormatVersion,
		"arch":           hdr.Meta.Arch,
		"profile":        hdr.Meta.Profile,
		"block_count":    hdr.Meta.BlockCount,
		"dim":            hdr.Meta.Dim,
		"ffn_dim":        hdr.Meta.FFNDim,
		"n_heads":        hdr.Meta.NHeads,
		"n_kv":           hdr.Meta.NKV,
		"head_dim":       hdr.Meta.ResolvedHeadDim(),
		"kd_steps":       hdr.Meta.KDSteps,
		"has_qk_norm":    hdr.Meta.HasQKNorm,
		"expert_count":   hdr.Meta.ExpertCount,
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	_ = enc.Encode(out)
}

func cmdDoctor(args []string) {
	fs := flag.NewFlagSet("doctor", flag.ExitOnError)
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	_ = fs.Parse(args)

	ctx := context.Background()
	hw, err := gpuprobe.New().Inspect(ctx)
	if err != nil {
		log.Fatalf("gpu probe failed: %v", err)
	}
	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()
	_ = store.SaveHardware(ctx, hw)
	carts, _ := store.ListCartridges(ctx)
	jobs, _ := store.ListJobs(ctx, 5)
	benches, _ := store.ListBenchmarks(ctx, 5)

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	_ = enc.Encode(map[string]any{
		"hardware":           hw,
		"db_path":            *dbPath,
		"default_python":     defaultPythonBin(),
		"default_v2_dir":     defaultV2Dir(),
		"registered_models":  len(carts),
		"recent_jobs":        len(jobs),
		"recent_benchmarks":  len(benches),
		"v3_dropin_protocol": "ndjson-stdio-v1",
	})
}

func cmdScan(args []string) {
	fs := flag.NewFlagSet("scan", flag.ExitOnError)
	dir := fs.String("dir", ".", "Directory containing *.hpkia files")
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	_ = fs.Parse(args)

	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()

	svc := usecases.NewNodeService(gpuprobe.New(), nil, store, store)
	arts, err := svc.ScanDirectory(context.Background(), *dir)
	if err != nil {
		log.Fatalf("scan failed: %v", err)
	}
	fmt.Printf("Registered %d cartridge(s) in %s:\n", len(arts), *dbPath)
	for _, a := range arts {
		fmt.Printf("  - %-32s profile=%-8s kd=%d size=%.1f MB\n", a.ModelAlias, a.Profile, a.KDSteps, float64(a.FileSizeBytes)/(1024*1024))
	}
}

func cmdRegister(args []string) {
	fs := flag.NewFlagSet("register", flag.ExitOnError)
	alias := fs.String("alias", "", "Model alias (e.g. qwen3:14b-p3d)")
	file := fs.String("file", "", "Path to .hpkia file")
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	_ = fs.Parse(args)
	if *file == "" {
		log.Fatal("--file is required")
	}

	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()

	svc := usecases.NewNodeService(gpuprobe.New(), nil, store, store)
	art, err := svc.RegisterCartridge(context.Background(), *alias, *file)
	if err != nil {
		log.Fatalf("register failed: %v", err)
	}
	fmt.Printf("Registered %q (%s, %.1f MB) -> %s\n", art.ModelAlias, art.Profile, float64(art.FileSizeBytes)/(1024*1024), art.FilePath)
}

func cmdList(args []string) {
	fs := flag.NewFlagSet("list", flag.ExitOnError)
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	_ = fs.Parse(args)

	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()

	arts, err := store.ListCartridges(context.Background())
	if err != nil {
		log.Fatalf("list failed: %v", err)
	}
	if len(arts) == 0 {
		fmt.Println("No cartridges registered yet. Run: hpkia scan --dir <folder>")
		return
	}
	for _, a := range arts {
		fmt.Printf("%-32s profile=%-8s kd=%-3d size=%7.1f MB  path=%s\n",
			a.ModelAlias, a.Profile, a.KDSteps, float64(a.FileSizeBytes)/(1024*1024), a.FilePath)
	}
}

func cmdPull(args []string) {
	fs := flag.NewFlagSet("pull", flag.ExitOnError)
	source := fs.String("source", "", "Source URI (hf://owner/repo:file.gguf, https://..., ollama://model:tag, or local path)")
	rawDir := fs.String("raw-dir", defaultRawDir(), "Directory to store downloaded GGUFs")
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	_ = fs.Parse(args)
	if *source == "" {
		log.Fatal("--source is required")
	}

	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()

	dl := hf.NewDownloader()
	dl.OnLog = func(msg string) { log.Println(msg) }
	node := usecases.NewNodeService(gpuprobe.New(), nil, store, store)
	pl := usecases.NewPipelineService(node, dl, nil, store, store)

	src, err := pl.PullSource(context.Background(), *source, *rawDir)
	if err != nil {
		log.Fatalf("pull failed: %v", err)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	_ = enc.Encode(src)
}

func cmdPack(args []string) {
	fs := flag.NewFlagSet("pack", flag.ExitOnError)
	source := fs.String("source", "", "Source GGUF path, hf:// URI, or ollama:// URI")
	alias := fs.String("alias", "", "Alias to register in catalog")
	profile := fs.String("profile", "", "Profile (p1..p3d_plus, v11_gptq, moe_asym; empty=auto hardware-aware)")
	outPath := fs.String("out", "", "Output .hpkia path")
	rawDir := fs.String("raw-dir", defaultRawDir(), "Directory for downloaded GGUF sources")
	pythonBin := fs.String("python", defaultPythonBin(), "Python executable")
	v2Dir := fs.String("v2-dir", defaultV2Dir(), "Path to main v2 repository")
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	_ = fs.Parse(args)
	if *source == "" {
		log.Fatal("--source is required")
	}

	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()

	dl := hf.NewDownloader()
	dl.OnLog = func(msg string) { log.Println(msg) }
	node := usecases.NewNodeService(gpuprobe.New(), nil, store, store)
	runner := worker.NewPythonPipelineRunner(*pythonBin, *v2Dir)
	pl := usecases.NewPipelineService(node, dl, runner, store, store)

	art, err := pl.PackCartridge(context.Background(), *source, *alias, domain.CompressionProfile(*profile), *outPath, *rawDir)
	if err != nil {
		log.Fatalf("pack failed: %v", err)
	}
	fmt.Printf("Packed & registered %q (%s, %.1f MB) -> %s\n", art.ModelAlias, art.Profile, float64(art.FileSizeBytes)/(1024*1024), art.FilePath)
}

func cmdDistill(args []string) {
	fs := flag.NewFlagSet("distill", flag.ExitOnError)
	src := fs.String("src", "", "Source .hpkia path or registered alias")
	teacher := fs.String("teacher", "", "Teacher GGUF path, hf:// URI, or ollama:// URI")
	alias := fs.String("alias", "", "Alias for distilled cartridge")
	outPath := fs.String("out", "", "Output distilled .hpkia path")
	steps := fs.Int("steps", 50, "KD steps")
	trainFrom := fs.String("train-from", "auto", "First trainable layer or 'auto'")
	refCache := fs.String("ref-cache", "", "Optional shared teacher FP16 logits cache file")
	rawDir := fs.String("raw-dir", defaultRawDir(), "Directory for downloaded teacher GGUF")
	pythonBin := fs.String("python", defaultPythonBin(), "Python executable")
	v2Dir := fs.String("v2-dir", defaultV2Dir(), "Path to main v2 repository")
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	_ = fs.Parse(args)
	if *src == "" || *teacher == "" {
		log.Fatal("--src and --teacher are required")
	}

	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()

	dl := hf.NewDownloader()
	dl.OnLog = func(msg string) { log.Println(msg) }
	node := usecases.NewNodeService(gpuprobe.New(), nil, store, store)
	runner := worker.NewPythonPipelineRunner(*pythonBin, *v2Dir)
	pl := usecases.NewPipelineService(node, dl, runner, store, store)

	art, err := pl.DistillCartridge(context.Background(), *src, *teacher, *alias, *outPath, *steps, *trainFrom, *refCache, *rawDir)
	if err != nil {
		log.Fatalf("distill failed: %v", err)
	}
	fmt.Printf("Distilled & registered %q (kd=%d, %.1f MB) -> %s\n", art.ModelAlias, art.KDSteps, float64(art.FileSizeBytes)/(1024*1024), art.FilePath)
}

func cmdBench(args []string) {
	fs := flag.NewFlagSet("bench", flag.ExitOnError)
	model := fs.String("model", "", "Model alias or .hpkia path")
	tests := fs.String("tests", "speed,prefill", "Comma-separated tests (speed,prefill,humaneval,gsm8k,ruler8k)")
	heLimit := fs.Int("he-limit", 40, "HumanEval problem count")
	gsmLimit := fs.Int("gsm-limit", 30, "GSM8K problem count")
	maxSeq := fs.String("max-seq", "auto", "Context size or 'auto'")
	outJSON := fs.String("out", "", "Output JSON path")
	pythonBin := fs.String("python", defaultPythonBin(), "Python executable")
	v2Dir := fs.String("v2-dir", defaultV2Dir(), "Path to main v2 repository")
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	_ = fs.Parse(args)
	if *model == "" {
		log.Fatal("--model is required")
	}

	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()

	node := usecases.NewNodeService(gpuprobe.New(), nil, store, store)
	runner := worker.NewPythonPipelineRunner(*pythonBin, *v2Dir)
	pl := usecases.NewPipelineService(node, hf.NewDownloader(), runner, store, store)

	res, err := pl.RunBenchmark(context.Background(), *model, *tests, *heLimit, *gsmLimit, *maxSeq, *outJSON)
	if err != nil {
		log.Fatalf("bench failed: %v", err)
	}
	fmt.Printf("Recorded benchmark %s | prefill=%.1f tok/s | decode=%.2f tok/s | HE=%.2f%% | GSM=%.2f%% | RULER=%.1f%%\n",
		res.ID, res.Prefill512TPS, res.DecodeTPS, res.HumanEvalP1, res.GSM8KEM, res.RULER8KScore)
}

func cmdJobs(args []string) {
	fs := flag.NewFlagSet("jobs", flag.ExitOnError)
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	limit := fs.Int("limit", 20, "Maximum rows to display")
	_ = fs.Parse(args)

	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()

	jobs, err := store.ListJobs(context.Background(), *limit)
	if err != nil {
		log.Fatalf("list jobs failed: %v", err)
	}
	if len(jobs) == 0 {
		fmt.Println("No optimization jobs recorded yet.")
		return
	}
	for _, j := range jobs {
		fmt.Printf("%-24s status=%-9s dur=%6.1fs cartridge=%-22s err=%s\n",
			j.ID, j.Status, j.DurationSec, j.CartridgeID, j.ErrorMessage)
	}
}

func cmdBenchmarks(args []string) {
	fs := flag.NewFlagSet("benchmarks", flag.ExitOnError)
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	limit := fs.Int("limit", 20, "Maximum rows to display")
	_ = fs.Parse(args)

	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()

	list, err := store.ListBenchmarks(context.Background(), *limit)
	if err != nil {
		log.Fatalf("list benchmarks failed: %v", err)
	}
	if len(list) == 0 {
		fmt.Println("No benchmark runs recorded yet.")
		return
	}
	for _, b := range list {
		fmt.Printf("%-24s suite=%-28s prefill=%6.1f decode=%5.2f HE=%5.2f%% GSM=%5.2f%% RULER=%5.1f%%\n",
			b.ID, b.SuiteName, b.Prefill512TPS, b.DecodeTPS, b.HumanEvalP1, b.GSM8KEM, b.RULER8KScore)
	}
}

func cmdRun(args []string) {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	model := fs.String("model", "", "Registered alias or path to .hpkia cartridge")
	maxSeq := fs.Int("max-seq", 0, "Context window override (0=auto)")
	maxTokens := fs.Int("max-tokens", 512, "Max tokens per reply")
	temp := fs.Float64("temperature", 0.0, "Sampling temperature")
	think := fs.String("thinking", "off", "Qwen3 thinking mode: off|on")
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	pythonBin := fs.String("python", defaultPythonBin(), "Python executable for v2.0 Triton worker")
	bridgeScript := fs.String("bridge", filepath.Join("bridge", "pyworker_v2.py"), "Path to pyworker_v2.py")
	workerBin := fs.String("worker-bin", "", "Optional native v3.0 worker binary")
	_ = fs.Parse(args)
	if *model == "" {
		log.Fatal("--model is required")
	}

	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()

	workerCmd := []string{*pythonBin, *bridgeScript}
	if *workerBin != "" {
		workerCmd = []string{*workerBin}
	}
	wk := worker.NewNDJSONWorker(workerCmd, "")
	defer wk.Shutdown(context.Background())

	svc := usecases.NewNodeService(gpuprobe.New(), wk, store, store)
	alias := *model
	if _, statErr := os.Stat(*model); statErr == nil {
		art, err := svc.RegisterCartridge(context.Background(), "", *model)
		if err != nil {
			log.Fatalf("register failed: %v", err)
		}
		alias = art.ModelAlias
	}

	fmt.Printf("[HPKIA v2.1] Loading %q via %v...\n", alias, workerCmd)
	st, err := svc.EnsureLoaded(context.Background(), alias, *maxSeq, "auto", domain.PrefillAuto)
	if err != nil {
		log.Fatalf("load failed: %v", err)
	}
	fmt.Printf("[READY] arch=%s profile=%s max_seq=%d kv=%s prefill=%s free_vram=%dMB engine=%s\n",
		st.Arch, st.Profile, st.MaxSeq, st.KVDType, st.PrefillMode, st.FreeVRAMMB, st.EngineVersion)
	fmt.Println("Type your message (or /reset, /exit):")

	var history []domain.ChatMessage
	sc := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("\n> ")
		if !sc.Scan() {
			break
		}
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		if line == "/exit" || line == "/quit" {
			break
		}
		if line == "/reset" {
			history = nil
			fmt.Println("[history cleared]")
			continue
		}
		history = append(history, domain.ChatMessage{Role: "user", Content: line})
		var reply strings.Builder
		stats, err := svc.GenerateChat(context.Background(), alias, history, domain.GenerationParams{
			MaxTokens:     *maxTokens,
			Temperature:   *temp,
			TopP:          0.95,
			RepeatPenalty: 1.1,
			ThinkingMode:  *think,
		}, *maxSeq, func(tok string) error {
			fmt.Print(tok)
			reply.WriteString(tok)
			return nil
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "\n[error] %v\n", err)
			continue
		}
		history = append(history, domain.ChatMessage{Role: "assistant", Content: reply.String()})
		tps := 0.0
		if stats.EvalNS > 0 {
			tps = float64(stats.CompletionTokens) / (float64(stats.EvalNS) / 1e9)
		}
		fmt.Printf("\n[%d tok | %.2f tok/s | TTFT %.0f ms]\n", stats.CompletionTokens, tps, float64(stats.PrefillNS)/1e6)
	}
}

func cmdServe(args []string) {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	addr := fs.String("addr", "127.0.0.1:11435", "Listen address (use 0.0.0.0:11435 for LAN with --token)")
	dbPath := fs.String("db", defaultDBPath(), "SQLite catalog path")
	scanDir := fs.String("scan-dir", "", "Optional folder of *.hpkia cartridges to auto-scan on startup")
	token := fs.String("token", os.Getenv("HPKIA_API_TOKEN"), "Bearer token required for API calls (mandatory on LAN)")
	allowCIDRs := fs.String("allow-cidr", "", "Optional comma-separated IP/CIDR allowlist (e.g. 192.168.1.0/24,127.0.0.1/32)")
	insecureLAN := fs.Bool("insecure-lan", false, "Allow binding non-loopback without Bearer token (not recommended)")
	pythonBin := fs.String("python", defaultPythonBin(), "Python executable for v2.0 Triton worker")
	bridgeScript := fs.String("bridge", filepath.Join("bridge", "pyworker_v2.py"), "Path to pyworker_v2.py")
	workerBin := fs.String("worker-bin", "", "Optional native v3.0 worker executable (drop-in replacement for Python bridge)")
	maxSeq := fs.Int("max-seq", 0, "Optional default context length override (e.g. 32768 for OpenCode)")
	kvDType := fs.String("kv-dtype", "auto", "Optional default KV-Cache dtype override (auto | bf16 | q8_0 | fp8)")
	_ = fs.Parse(args)

	store, err := db.OpenSQLite(*dbPath)
	if err != nil {
		log.Fatalf("sqlite open failed: %v", err)
	}
	defer store.Close()

	var workerCmd []string
	if *workerBin != "" {
		workerCmd = []string{*workerBin}
	} else {
		workerCmd = []string{*pythonBin, *bridgeScript}
	}
	wk := worker.NewNDJSONWorker(workerCmd, "")
	defer wk.Shutdown(context.Background())

	svc := usecases.NewNodeService(gpuprobe.New(), wk, store, store)
	if *maxSeq > 0 || (*kvDType != "" && *kvDType != "auto") {
		svc.SetRuntimeDefaults(*maxSeq, *kvDType)
	}
	if *scanDir != "" {
		arts, err := svc.ScanDirectory(context.Background(), *scanDir)
		if err != nil {
			log.Printf("[WARN] scan-dir %q failed: %v", *scanDir, err)
		} else {
			log.Printf("[HPKIA v2.1] Auto-registered %d cartridge(s) from %s", len(arts), *scanDir)
		}
	}

	var cidrs []string
	if *allowCIDRs != "" {
		cidrs = strings.Split(*allowCIDRs, ",")
	}
	apiSrv, err := httpapi.NewServer(httpapi.Config{
		ListenAddr:  *addr,
		BearerToken: *token,
		AllowCIDRs:  cidrs,
		InsecureLAN: *insecureLAN,
	}, svc)
	if err != nil {
		log.Fatalf("server init failed: %v", err)
	}

	srv := &http.Server{
		Addr:              *addr,
		Handler:           apiSrv.Handler(),
		ReadHeaderTimeout: 15 * time.Second,
	}

	go func() {
		sigCh := make(chan os.Signal, 1)
		signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
		<-sigCh
		log.Println("[HPKIA v2.1] Shutting down...")
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
		_ = wk.Shutdown(ctx)
	}()

	log.Printf("[HPKIA v2.1] Listening on http://%s (OpenAI /v1/* + Ollama /api/* | worker=%v)", *addr, workerCmd)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("listen failed: %v", err)
	}
}
