// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package worker

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"hpkia/internal/domain"
)

// TestHelperWorkerProcess acts as a real external NDJSON worker child process.
func TestHelperWorkerProcess(t *testing.T) {
	if os.Getenv("HPKIA_TEST_HELPER_WORKER") != "1" {
		return
	}
	mode := os.Getenv("HPKIA_TEST_HELPER_MODE")
	if mode == "bad_handshake" {
		fmt.Println(`{"ok":false,"type":"error","error":"boot failed"}`)
		os.Exit(0)
	}
	fmt.Println(`{"ok":true,"type":"ready","engine_version":"mock-v3.0-helper"}`)

	sc := bufio.NewScanner(os.Stdin)
	loaded := false
	cartPath := ""
	for sc.Scan() {
		var req map[string]any
		if err := json.Unmarshal(sc.Bytes(), &req); err != nil {
			continue
		}
		cmd, _ := req["cmd"].(string)
		switch cmd {
		case "load":
			p, _ := req["cartridge_path"].(string)
			if strings.Contains(p, "fail_load") {
				fmt.Println(`{"ok":false,"type":"error","error":"simulated OOM"}`)
				continue
			}
			loaded = true
			cartPath = p
			resp := map[string]any{
				"ok":   true,
				"type": "loaded",
				"status": map[string]any{
					"loaded":         true,
					"cartridge_path": cartPath,
					"arch":           "qwen3",
					"profile":        "p3d",
					"max_seq":        8192,
					"kv_dtype":       "bf16",
					"prefill_mode":   "full",
					"free_vram_mb":   1500,
					"engine_version": "mock-v3.0-helper",
				},
			}
			b, _ := json.Marshal(resp)
			fmt.Println(string(b))
		case "status":
			resp := map[string]any{
				"ok":   true,
				"type": "status",
				"status": map[string]any{
					"loaded":         loaded,
					"cartridge_path": cartPath,
					"arch":           "qwen3",
					"profile":        "p3d",
					"max_seq":        8192,
					"kv_dtype":       "bf16",
					"prefill_mode":   "full",
					"free_vram_mb":   1500,
					"engine_version": "mock-v3.0-helper",
				},
			}
			b, _ := json.Marshal(resp)
			fmt.Println(string(b))
		case "generate":
			prompt, _ := req["prompt"].(string)
			if strings.Contains(prompt, "fail_gen") {
				fmt.Println(`{"ok":false,"type":"error","error":"simulated gen error"}`)
				continue
			}
			fmt.Println(`{"ok":true,"type":"token","text":"A"}`)
			fmt.Println(`{"ok":true,"type":"token","text":"B"}`)
			fmt.Println(`{"ok":true,"type":"done","stats":{"prompt_tokens":5,"completion_tokens":2,"prefill_ns":1000,"eval_ns":2000}}`)
		case "shutdown":
			fmt.Println(`{"ok":true,"type":"bye"}`)
			os.Exit(0)
		}
	}
	os.Exit(0)
}

func helperWorkerCmd() []string {
	return []string{os.Args[0], "-test.run=TestHelperWorkerProcess"}
}

func TestNDJSONWorkerFullIPCProtocol(t *testing.T) {
	t.Setenv("HPKIA_TEST_HELPER_WORKER", "1")
	t.Setenv("HPKIA_TEST_HELPER_MODE", "ok")

	w := NewNDJSONWorker(helperWorkerCmd(), "")
	defer w.Shutdown(context.Background())

	// Status before start returns loaded=false
	st0, err := w.Status(context.Background())
	if err != nil || st0.Loaded {
		t.Fatalf("expected unloaded status before start, got st=%+v err=%v", st0, err)
	}

	// Generate before load must fail
	if _, err := w.GenerateStream(context.Background(), "hi", domain.GenerationParams{}, nil); err == nil {
		t.Fatal("expected error generating before load")
	}

	// StartRuntime with auto values
	st, err := w.StartRuntime(context.Background(), domain.RuntimePlan{
		CartridgePath: "qwen3_14b_p3d.hpkia",
		MaxSeq:        0,
		KVDType:       "",
		PrefillMode:   "",
	})
	if err != nil {
		t.Fatalf("StartRuntime failed: %v", err)
	}
	if !st.Loaded || st.MaxSeq != 8192 || st.EngineVersion != "mock-v3.0-helper" {
		t.Fatalf("unexpected status: %+v", st)
	}

	// Status after load
	st2, err := w.Status(context.Background())
	if err != nil || !st2.Loaded || st2.CartridgePath != "qwen3_14b_p3d.hpkia" {
		t.Fatalf("Status after load mismatch: st=%+v err=%v", st2, err)
	}

	// GenerateStream happy path
	var got strings.Builder
	stats, err := w.GenerateStream(context.Background(), "hello", domain.GenerationParams{}, func(tok string) error {
		got.WriteString(tok)
		return nil
	})
	if err != nil {
		t.Fatalf("GenerateStream failed: %v", err)
	}
	if got.String() != "AB" || stats.PromptTokens != 5 || stats.CompletionTokens != 2 {
		t.Fatalf("unexpected stream output=%q stats=%+v", got.String(), stats)
	}

	// Worker error frame during generate
	if _, err := w.GenerateStream(context.Background(), "fail_gen", domain.GenerationParams{}, nil); err == nil || !strings.Contains(err.Error(), "simulated gen error") {
		t.Fatalf("expected simulated gen error, got %v", err)
	}

	// Worker error frame during load
	if _, err := w.StartRuntime(context.Background(), domain.RuntimePlan{CartridgePath: "fail_load.hpkia"}); err == nil || !strings.Contains(err.Error(), "simulated OOM") {
		t.Fatalf("expected simulated OOM, got %v", err)
	}

	// Client callback abort kills worker cleanly
	abortErr := errors.New("client disconnected")
	if _, err := w.GenerateStream(context.Background(), "hello", domain.GenerationParams{}, func(tok string) error {
		return abortErr
	}); !errors.Is(err, abortErr) {
		t.Fatalf("expected client abort error, got %v", err)
	}

	// Shutdown is safe even after kill
	if err := w.Shutdown(context.Background()); err != nil {
		t.Fatalf("Shutdown failed: %v", err)
	}
}

func TestNDJSONWorkerStartupErrors(t *testing.T) {
	// Empty command
	wEmpty := NewNDJSONWorker(nil, "")
	if _, err := wEmpty.StartRuntime(context.Background(), domain.RuntimePlan{}); err == nil {
		t.Fatal("expected error for empty worker command")
	}

	// Cancelled context
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	wCtx := NewNDJSONWorker(helperWorkerCmd(), "")
	if _, err := wCtx.StartRuntime(ctx, domain.RuntimePlan{}); err == nil {
		t.Fatal("expected error for cancelled context")
	}

	// Bad handshake
	t.Setenv("HPKIA_TEST_HELPER_WORKER", "1")
	t.Setenv("HPKIA_TEST_HELPER_MODE", "bad_handshake")
	wBad := NewNDJSONWorker(helperWorkerCmd(), "")
	if _, err := wBad.StartRuntime(context.Background(), domain.RuntimePlan{CartridgePath: "x.hpkia"}); err == nil || !strings.Contains(err.Error(), "handshake") {
		t.Fatalf("expected handshake error, got %v", err)
	}
}

func TestPythonPipelineRunnerDefaultsAndError(t *testing.T) {
	r := NewPythonPipelineRunner("", "")
	if r.PythonBin != "python" {
		t.Fatalf("expected default python bin, got %q", r.PythonBin)
	}
	rBad := NewPythonPipelineRunner(filepath.Join(t.TempDir(), "nonexistent_py_bin"), "")
	if err := rBad.RunPack(context.Background(), "a.gguf", "b.hpkia", domain.ProfileP2); err == nil {
		t.Fatal("expected error for nonexistent python binary in RunPack")
	}
	if err := rBad.RunDistill(context.Background(), structToDistillReq()); err == nil {
		t.Fatal("expected error in RunDistill")
	}
	if _, err := rBad.RunBench(context.Background(), structToBenchReq()); err == nil {
		t.Fatal("expected error in RunBench")
	}
}

func structToDistillReq() (req struct {
	SrcHPKIA    string
	TeacherGGUF string
	OutHPKIA    string
	Steps       int
	TrainFrom   string
	RefCache    string
}) {
	return
}

func structToBenchReq() (req struct {
	CartridgePath string
	Tests         string
	HELimit       int
	GSMLimit      int
	MaxSeq        string
	OutJSONPath   string
}) {
	return
}
