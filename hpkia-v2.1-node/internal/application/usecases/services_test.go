// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package usecases

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"hpkia/internal/adapters/outbound/db"
	"hpkia/internal/application/ports"
	"hpkia/internal/domain"
	"hpkia/pkg/hpkiaformat"
)

type stubProbe struct {
	hw domain.HardwareSnapshot
}

func (s stubProbe) Inspect(ctx context.Context) (domain.HardwareSnapshot, error) {
	return s.hw, nil
}

type stubWorker struct {
	loadCalls int
	lastPrompt string
	lastStops  []string
	st         ports.WorkerStatus
	loadErr    error
}

func (w *stubWorker) StartRuntime(ctx context.Context, plan domain.RuntimePlan) (ports.WorkerStatus, error) {
	w.loadCalls++
	if w.loadErr != nil {
		return ports.WorkerStatus{}, w.loadErr
	}
	w.st = ports.WorkerStatus{
		Loaded:        true,
		CartridgePath: plan.CartridgePath,
		Arch:          plan.Arch,
		Profile:       "p3d",
		MaxSeq:        8192,
		KVDType:       "bf16",
		PrefillMode:   domain.PrefillFull,
		FreeVRAMMB:    1400,
		EngineVersion: "stub-v2",
	}
	return w.st, nil
}

func (w *stubWorker) Status(ctx context.Context) (ports.WorkerStatus, error) {
	return w.st, nil
}

func (w *stubWorker) GenerateStream(ctx context.Context, prompt string, params domain.GenerationParams, onToken func(string) error) (domain.GenerationStats, error) {
	w.lastPrompt = prompt
	w.lastStops = params.Stop
	if onToken != nil {
		_ = onToken("ok")
	}
	return domain.GenerationStats{PromptTokens: 4, CompletionTokens: 1}, nil
}

func (w *stubWorker) Shutdown(ctx context.Context) error { return nil }

type stubDownloader struct {
	src domain.ModelSource
	err error
}

func (d stubDownloader) ResolveAndFetch(ctx context.Context, uri string, destDir string) (domain.ModelSource, error) {
	if d.err != nil {
		return domain.ModelSource{}, d.err
	}
	s := d.src
	if s.SourceURI == "" {
		s.SourceURI = uri
	}
	return s, nil
}

type stubPipeline struct {
	packErr    error
	distillErr error
	benchErr   error
	benchJSON  []byte
	lastProf   domain.CompressionProfile
	lastDist   ports.DistillRequest
}

func (p *stubPipeline) RunPack(ctx context.Context, ggufPath string, outHPKIA string, profile domain.CompressionProfile) error {
	p.lastProf = profile
	if p.packErr != nil {
		return p.packErr
	}
	writeTestHPKIAFile(outHPKIA, "qwen3", string(profile), 0)
	return nil
}

func (p *stubPipeline) RunDistill(ctx context.Context, req ports.DistillRequest) error {
	p.lastDist = req
	if p.distillErr != nil {
		return p.distillErr
	}
	writeTestHPKIAFile(req.OutHPKIA, "qwen3", "p3d", req.Steps)
	return nil
}

func (p *stubPipeline) RunBench(ctx context.Context, req ports.BenchRequest) ([]byte, error) {
	if p.benchErr != nil {
		return nil, p.benchErr
	}
	return p.benchJSON, nil
}

func writeTestHPKIAFile(path string, arch string, profile string, kdSteps int) {
	_ = os.MkdirAll(filepath.Dir(path), 0o755)
	raw, _ := json.Marshal(map[string]any{
		"meta": map[string]any{
			"format_version": "2.0",
			"arch":           arch,
			"profile":        profile,
			"block_count":    40,
			"dim":            5120,
			"ffn_dim":        17408,
			"n_heads":        40,
			"n_kv":           8,
			"eps":            1e-6,
			"rope_base":      1000000.0,
			"kd_steps":       kdSteps,
			"head_dim":       128,
		},
		"index": []map[string]any{
			{"name": "w", "kind": "fp8", "rows": 8, "cols": 8, "off": 0, "len": 16},
		},
	})
	var buf []byte
	buf = append(buf, hpkiaformat.Magic...)
	lb := make([]byte, 8)
	binary.LittleEndian.PutUint64(lb, uint64(len(raw)))
	buf = append(buf, lb...)
	buf = append(buf, raw...)
	buf = append(buf, make([]byte, 16)...)
	_ = os.WriteFile(path, buf, 0o644)
}

func TestValidateModelAliasAndMergeStops(t *testing.T) {
	if err := ValidateModelAlias("qwen3:14b-p3d"); err != nil {
		t.Fatalf("expected valid alias, got %v", err)
	}
	for _, bad := range []string{"", "../etc/passwd", "a/b", `a\b`} {
		if err := ValidateModelAlias(bad); err == nil {
			t.Fatalf("expected error for invalid alias %q", bad)
		}
	}
	merged := mergeStops([]string{"<|im_end|>", "", "STOP"}, []string{"STOP", "END"})
	if strings.Join(merged, ",") != "<|im_end|>,STOP,END" {
		t.Fatalf("unexpected merged stops: %v", merged)
	}
}

func TestNodeServiceLifecycle(t *testing.T) {
	store, err := db.OpenSQLite(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	hw := domain.HardwareSnapshot{
		ID: "hw_1", GPUName: "RTX 5060", Vendor: domain.VendorNVIDIA,
		OSDriverMode: "windows_wddm", VRAMTotalMB: 8151, VRAMFreeMB: 7000, VRAMUsableMB: 6650,
	}
	wk := &stubWorker{}
	svc := NewNodeService(stubProbe{hw: hw}, wk, store, store)
	ctx := context.Background()

	dir := t.TempDir()
	goodFile := filepath.Join(dir, "qwen3_14b_p3d.hpkia")
	writeTestHPKIAFile(goodFile, "qwen3", "p3d", 0)
	_ = os.WriteFile(filepath.Join(dir, "corrupt.hpkia"), []byte("bad"), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("ignore"), 0o644)
	_ = os.Mkdir(filepath.Join(dir, "subdir.hpkia"), 0o755)

	// ScanDirectory registers only valid .hpkia
	scanned, err := svc.ScanDirectory(ctx, dir)
	if err != nil || len(scanned) != 1 || scanned[0].ModelAlias != "qwen3_14b_p3d" {
		t.Fatalf("ScanDirectory mismatch: err=%v scanned=%+v", err, scanned)
	}

	// RegisterCartridge rejects invalid profile & path traversal alias
	badProfFile := filepath.Join(dir, "badprof.hpkia")
	writeTestHPKIAFile(badProfFile, "qwen3", "unknown_prof", 0)
	if _, err := svc.RegisterCartridge(ctx, "badprof", badProfFile); err == nil {
		t.Fatal("expected unsupported profile error")
	}
	if _, err := svc.RegisterCartridge(ctx, "../evil", goodFile); err == nil {
		t.Fatal("expected invalid alias error")
	}

	// EnsureLoaded loads once, caches on second call, records session
	st1, err := svc.EnsureLoaded(ctx, "qwen3_14b_p3d", 0, "auto", domain.PrefillAuto)
	if err != nil || !st1.Loaded || wk.loadCalls != 1 {
		t.Fatalf("first EnsureLoaded failed: st=%+v err=%v calls=%d", st1, err, wk.loadCalls)
	}
	if _, err := svc.EnsureLoaded(ctx, "qwen3_14b_p3d", 0, "auto", domain.PrefillAuto); err != nil || wk.loadCalls != 1 {
		t.Fatalf("expected cached model without reload, calls=%d err=%v", wk.loadCalls, err)
	}
	alias, stAct, err := svc.ActiveStatus(ctx)
	if err != nil || alias != "qwen3_14b_p3d" || !stAct.Loaded {
		t.Fatalf("ActiveStatus mismatch: alias=%q st=%+v err=%v", alias, stAct, err)
	}

	// GenerateChat formats qwen3 /no_think + merges stops
	if _, err := svc.GenerateChat(ctx, "qwen3_14b_p3d", []domain.ChatMessage{{Role: "user", Content: "hi"}}, domain.GenerationParams{
		Stop: []string{"CUSTOM_STOP"},
	}, 0, nil); err != nil {
		t.Fatalf("GenerateChat failed: %v", err)
	}
	if !strings.Contains(wk.lastPrompt, "<think>\n\n</think>\n\n") {
		t.Fatalf("expected qwen3 /no_think prompt, got %q", wk.lastPrompt)
	}
	if !strings.Contains(strings.Join(wk.lastStops, ","), "CUSTOM_STOP") {
		t.Fatalf("expected merged CUSTOM_STOP, got %v", wk.lastStops)
	}

	// GenerateRaw passes raw prompt directly
	if _, err := svc.GenerateRaw(ctx, "qwen3_14b_p3d", "RAW_PROMPT", domain.GenerationParams{}, 0, nil); err != nil {
		t.Fatalf("GenerateRaw failed: %v", err)
	}
	if wk.lastPrompt != "RAW_PROMPT" {
		t.Fatalf("expected RAW_PROMPT, got %q", wk.lastPrompt)
	}

	// Missing alias fails
	if _, err := svc.EnsureLoaded(ctx, "does_not_exist", 0, "auto", domain.PrefillAuto); err == nil {
		t.Fatal("expected error for unknown model alias")
	}
}

func TestPipelineServicePackDistillBench(t *testing.T) {
	store, err := db.OpenSQLite(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	hw := domain.HardwareSnapshot{
		ID: "hw_1", GPUName: "RTX 5060", Vendor: domain.VendorNVIDIA,
		OSDriverMode: "windows_wddm", VRAMTotalMB: 8151, VRAMFreeMB: 6200, VRAMUsableMB: 5850,
	}
	node := NewNodeService(stubProbe{hw: hw}, &stubWorker{}, store, store)
	dir := t.TempDir()
	rawGGUF := filepath.Join(dir, "raw", "qwen3_14b.gguf")
	_ = os.MkdirAll(filepath.Dir(rawGGUF), 0o755)
	_ = os.WriteFile(rawGGUF, []byte("mock-gguf"), 0o644)

	dl := stubDownloader{src: domain.ModelSource{
		ID: "src_14b", Arch: "qwen3", BlockCount: 40, HiddenDim: 5120, NKV: 8, HeadDim: 128,
		SHA256: "abc", LocalPath: rawGGUF, SizeBytes: 9000000000,
	}}
	runner := &stubPipeline{
		benchJSON: []byte(`{
			"prefill": {"tps": 917.46},
			"decode": {"tps": 29.03},
			"quality": {"humaneval_pass1": 65.24, "gsm8k_em": 77.0, "ruler8k_score": 100.0}
		}`),
	}
	pl := NewPipelineService(node, dl, runner, store, store)
	ctx := context.Background()

	// 1. PackCartridge with auto profile (6200 MB free -> p3d_plus)
	art, err := pl.PackCartridge(ctx, rawGGUF, "qwen3_auto", "", "", filepath.Join(dir, "raw"))
	if err != nil {
		t.Fatalf("PackCartridge failed: %v", err)
	}
	if runner.lastProf != domain.ProfileP3DPlus || art.Profile != domain.ProfileP3DPlus {
		t.Fatalf("expected auto profile p3d_plus, got runner=%s art=%s", runner.lastProf, art.Profile)
	}

	// 2. PackCartridge failure records failed job
	runner.packErr = errors.New("disk full")
	if _, err := pl.PackCartridge(ctx, rawGGUF, "qwen3_fail", domain.ProfileP3D, filepath.Join(dir, "fail.hpkia"), filepath.Join(dir, "raw")); err == nil {
		t.Fatal("expected pack failure")
	}
	runner.packErr = nil

	// 3. DistillCartridge by alias
	kdArt, err := pl.DistillCartridge(ctx, "qwen3_auto", rawGGUF, "", "", 50, "auto", "", filepath.Join(dir, "raw"))
	if err != nil {
		t.Fatalf("DistillCartridge failed: %v", err)
	}
	if kdArt.KDSteps != 50 || !strings.HasSuffix(kdArt.FilePath, "_kd50.hpkia") {
		t.Fatalf("unexpected distilled artifact: %+v", kdArt)
	}

	// Verify jobs table recorded succeeded + failed + succeeded = 3 jobs
	jobs, err := store.ListJobs(ctx, 10)
	if err != nil || len(jobs) != 3 {
		t.Fatalf("expected 3 jobs recorded, got len=%d err=%v", len(jobs), err)
	}

	// 4. RunBenchmark parses metrics & saves to benchmark_runs
	benchRes, err := pl.RunBenchmark(ctx, "qwen3_auto", "speed,prefill,humaneval,gsm8k,ruler8k", 164, 100, "8192", "")
	if err != nil {
		t.Fatalf("RunBenchmark failed: %v", err)
	}
	if benchRes.Prefill512TPS != 917.46 || benchRes.DecodeTPS != 29.03 || benchRes.HumanEvalP1 != 65.24 || benchRes.GSM8KEM != 77.0 || benchRes.RULER8KScore != 100.0 {
		t.Fatalf("unexpected benchmark parsed metrics: %+v", benchRes)
	}
	savedBenches, err := store.ListBenchmarks(ctx, 10)
	if err != nil || len(savedBenches) != 1 {
		t.Fatalf("expected 1 persisted benchmark, got len=%d err=%v", len(savedBenches), err)
	}
}
