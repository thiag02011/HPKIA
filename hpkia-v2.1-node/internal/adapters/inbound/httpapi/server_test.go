// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"hpkia/internal/adapters/outbound/db"
	"hpkia/internal/application/ports"
	"hpkia/internal/application/usecases"
	"hpkia/internal/domain"
	"hpkia/pkg/hpkiaformat"
)

type fakeProbe struct{}

func (fakeProbe) Inspect(ctx context.Context) (domain.HardwareSnapshot, error) {
	return domain.HardwareSnapshot{
		ID:           "hw_test",
		GPUName:      "Mock RTX 5060",
		Vendor:       domain.VendorNVIDIA,
		OSDriverMode: "windows_wddm",
		VRAMTotalMB:  8124,
		VRAMFreeMB:   7200,
		VRAMUsableMB: 6850,
	}, nil
}

type fakeWorker struct {
	st ports.WorkerStatus
}

func (f *fakeWorker) StartRuntime(ctx context.Context, plan domain.RuntimePlan) (ports.WorkerStatus, error) {
	f.st = ports.WorkerStatus{
		Loaded:        true,
		CartridgePath: plan.CartridgePath,
		Arch:          "qwen3",
		Profile:       "p3d",
		MaxSeq:        8192,
		KVDType:       "bf16",
		PrefillMode:   domain.PrefillFull,
		FreeVRAMMB:    1400,
		EngineVersion: "mock-v3.0-ready",
	}
	return f.st, nil
}

func (f *fakeWorker) Status(ctx context.Context) (ports.WorkerStatus, error) {
	return f.st, nil
}

func (f *fakeWorker) GenerateStream(ctx context.Context, prompt string, params domain.GenerationParams, onToken func(string) error) (domain.GenerationStats, error) {
	for _, tok := range []string{"Hello", " HPKIA", "!"} {
		if err := onToken(tok); err != nil {
			return domain.GenerationStats{}, err
		}
	}
	return domain.GenerationStats{
		PromptTokens:     12,
		CompletionTokens: 3,
		PrefillNS:        5_000_000,
		EvalNS:           30_000_000,
	}, nil
}

func (f *fakeWorker) Shutdown(ctx context.Context) error { return nil }

func writeMockHPKIA(t *testing.T, dir string) string {
	t.Helper()
	path := filepath.Join(dir, "qwen3_14b_p3d.hpkia")
	rawJSON, _ := json.Marshal(map[string]any{
		"meta": map[string]any{
			"format_version": "2.0",
			"arch":           "qwen3",
			"profile":        "p3d",
			"block_count":    40,
			"dim":            5120,
			"ffn_dim":        17408,
			"n_heads":        40,
			"n_kv":           8,
			"eps":            1e-6,
			"rope_base":      1000000.0,
			"kd_steps":       0,
			"head_dim":       128,
		},
		"index": []map[string]any{
			{"name": "blk.0.attn_q.weight.pk", "kind": "rvq_g8_l3", "rows": 16, "cols": 16, "off": 0, "len": 16},
		},
	})
	var buf []byte
	buf = append(buf, hpkiaformat.Magic...)
	lb := make([]byte, 8)
	binary.LittleEndian.PutUint64(lb, uint64(len(rawJSON)))
	buf = append(buf, lb...)
	buf = append(buf, rawJSON...)
	buf = append(buf, make([]byte, 16)...)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestHelpersLoopbackAndParseStops(t *testing.T) {
	for _, lo := range []string{"127.0.0.1:11435", "localhost:8080", "[::1]:8080"} {
		if !isLoopbackAddr(lo) {
			t.Fatalf("expected loopback true for %q", lo)
		}
	}
	for _, lan := range []string{"0.0.0.0:11435", "192.168.1.10:11435"} {
		if isLoopbackAddr(lan) {
			t.Fatalf("expected loopback false for %q", lan)
		}
	}

	if got := parseStops("END"); len(got) != 1 || got[0] != "END" {
		t.Fatalf("parseStops string failed: %v", got)
	}
	if got := parseStops([]any{"A", "", "B", 123}); strings.Join(got, ",") != "A,B" {
		t.Fatalf("parseStops slice failed: %v", got)
	}
	if got := parseStops(nil); got != nil {
		t.Fatalf("parseStops nil failed: %v", got)
	}
}

func TestNewServerValidation(t *testing.T) {
	store, err := db.OpenSQLite(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	svc := usecases.NewNodeService(fakeProbe{}, &fakeWorker{}, store, store)

	if _, err := NewServer(Config{ListenAddr: "0.0.0.0:11435"}, svc); err == nil {
		t.Fatal("expected error when binding 0.0.0.0 without bearer token")
	}
	if _, err := NewServer(Config{ListenAddr: "0.0.0.0:11435", InsecureLAN: true}, svc); err != nil {
		t.Fatalf("expected insecure-lan override to succeed: %v", err)
	}
	if _, err := NewServer(Config{ListenAddr: "127.0.0.1:11435", AllowCIDRs: []string{"bad-cidr"}}, svc); err == nil {
		t.Fatal("expected error for invalid CIDR")
	}
}

func TestAllOpenAIAndOllamaEndpointsAndSecurity(t *testing.T) {
	store, err := db.OpenSQLite(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	svc := usecases.NewNodeService(fakeProbe{}, &fakeWorker{}, store, store)
	cartPath := writeMockHPKIA(t, t.TempDir())
	if _, err := svc.RegisterCartridge(context.Background(), "qwen3:14b-p3d", cartPath); err != nil {
		t.Fatalf("RegisterCartridge failed: %v", err)
	}

	srv, err := NewServer(Config{
		ListenAddr:  "0.0.0.0:11435",
		BearerToken: "secret-token",
		AllowCIDRs:  []string{"192.168.1.0/24", "127.0.0.1/32"},
	}, svc)
	if err != nil {
		t.Fatal(err)
	}
	handler := srv.Handler()

	doReq := func(method, path, body, token, remote string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(method, path, bytes.NewBufferString(body))
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		if remote != "" {
			req.RemoteAddr = remote
		} else {
			req.RemoteAddr = "127.0.0.1:54321"
		}
		handler.ServeHTTP(rec, req)
		return rec
	}

	// 1. /healthz bypasses auth & CIDR
	if rec := doReq(http.MethodGet, "/healthz", "", "", "10.0.0.5:1234"); rec.Code != http.StatusOK {
		t.Fatalf("/healthz expected 200, got %d", rec.Code)
	}

	// 2. CIDR rejection -> 403
	if rec := doReq(http.MethodGet, "/v1/models", "", "secret-token", "10.0.0.5:1234"); rec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for disallowed IP, got %d", rec.Code)
	}

	// 3. Missing/wrong Bearer token -> 401
	if rec := doReq(http.MethodGet, "/v1/models", "", "", "192.168.1.42:9999"); rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rec.Code)
	}

	// 4. GET /v1/models (allowed CIDR + valid token)
	rec := doReq(http.MethodGet, "/v1/models", "", "secret-token", "192.168.1.42:9999")
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"qwen3:14b-p3d"`) {
		t.Fatalf("/v1/models unexpected: code=%d body=%s", rec.Code, rec.Body.String())
	}

	// 5. POST /v1/chat/completions non-streaming + bad json + path traversal
	rec = doReq(http.MethodPost, "/v1/chat/completions", `{"model":"qwen3:14b-p3d","messages":[{"role":"user","content":"hi"}],"stream":false}`, "secret-token", "")
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"Hello HPKIA!"`) {
		t.Fatalf("chat non-stream failed: code=%d body=%s", rec.Code, rec.Body.String())
	}
	if rec := doReq(http.MethodPost, "/v1/chat/completions", `{bad`, "secret-token", ""); rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for bad json, got %d", rec.Code)
	}
	if rec := doReq(http.MethodPost, "/v1/chat/completions", `{"model":"../etc/passwd","messages":[]}`, "secret-token", ""); rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for path traversal model, got %d", rec.Code)
	}

	// 6. POST /v1/chat/completions streaming SSE
	rec = doReq(http.MethodPost, "/v1/chat/completions", `{"model":"qwen3:14b-p3d","messages":[{"role":"user","content":"hi"}],"stream":true}`, "secret-token", "")
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "data: [DONE]") || !strings.Contains(rec.Body.String(), `"content":"Hello"`) {
		t.Fatalf("chat SSE failed: code=%d body=%s", rec.Code, rec.Body.String())
	}

	// 7. POST /v1/completions (non-streaming & streaming SSE)
	rec = doReq(http.MethodPost, "/v1/completions", `{"model":"qwen3:14b-p3d","prompt":"hello","stream":false}`, "secret-token", "")
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"text":"Hello HPKIA!"`) {
		t.Fatalf("completions non-stream failed: code=%d body=%s", rec.Code, rec.Body.String())
	}
	rec = doReq(http.MethodPost, "/v1/completions", `{"model":"qwen3:14b-p3d","prompt":"hello","stream":true}`, "secret-token", "")
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "data: [DONE]") {
		t.Fatalf("completions SSE failed: code=%d body=%s", rec.Code, rec.Body.String())
	}

	// 8. Ollama /api/tags, /api/ps, /api/show (found + 404)
	if rec := doReq(http.MethodGet, "/api/tags", "", "secret-token", ""); rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "qwen3:14b-p3d") {
		t.Fatalf("/api/tags failed: %d %s", rec.Code, rec.Body.String())
	}
	if rec := doReq(http.MethodGet, "/api/ps", "", "secret-token", ""); rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"100% GPU"`) {
		t.Fatalf("/api/ps failed: %d %s", rec.Code, rec.Body.String())
	}
	if rec := doReq(http.MethodPost, "/api/show", `{"model":"qwen3:14b-p3d"}`, "secret-token", ""); rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"p3d"`) {
		t.Fatalf("/api/show found failed: %d %s", rec.Code, rec.Body.String())
	}
	if rec := doReq(http.MethodPost, "/api/show", `{"name":"missing"}`, "secret-token", ""); rec.Code != http.StatusNotFound {
		t.Fatalf("/api/show missing expected 404, got %d", rec.Code)
	}

	// 9. Ollama /api/chat (streaming & non-streaming)
	rec = doReq(http.MethodPost, "/api/chat", `{"model":"qwen3:14b-p3d","messages":[{"role":"user","content":"hi"}],"stream":false,"think":true}`, "secret-token", "")
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"content":"Hello HPKIA!"`) {
		t.Fatalf("/api/chat non-stream failed: %d %s", rec.Code, rec.Body.String())
	}
	rec = doReq(http.MethodPost, "/api/chat", `{"model":"qwen3:14b-p3d","messages":[{"role":"user","content":"hi"}],"stream":true}`, "secret-token", "")
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"done":true`) {
		t.Fatalf("/api/chat stream failed: %d %s", rec.Code, rec.Body.String())
	}

	// 10. Ollama /api/generate (raw stream + non-raw non-stream)
	rec = doReq(http.MethodPost, "/api/generate", `{"model":"qwen3:14b-p3d","prompt":"hi","raw":true,"stream":true}`, "secret-token", "")
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"response":"Hello"`) || !strings.Contains(rec.Body.String(), `"done":true`) {
		t.Fatalf("/api/generate stream failed: %d %s", rec.Code, rec.Body.String())
	}
	rec = doReq(http.MethodPost, "/api/generate", `{"model":"qwen3:14b-p3d","prompt":"hi","raw":false,"stream":false}`, "secret-token", "")
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"response":"Hello HPKIA!"`) {
		t.Fatalf("/api/generate non-stream failed: %d %s", rec.Code, rec.Body.String())
	}
}
