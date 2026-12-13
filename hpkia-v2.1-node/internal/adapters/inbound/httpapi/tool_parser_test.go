// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"hpkia/internal/adapters/outbound/db"
	"hpkia/internal/application/ports"
	"hpkia/internal/application/usecases"
	"hpkia/internal/domain"
)

type toolCallMockWorker struct {
	tokens     []string
	lastPrompt string
	lastPlan   domain.RuntimePlan
}

func (w *toolCallMockWorker) StartRuntime(ctx context.Context, plan domain.RuntimePlan) (ports.WorkerStatus, error) {
	w.lastPlan = plan
	return ports.WorkerStatus{
		Loaded:        true,
		CartridgePath: plan.CartridgePath,
		Arch:          "qwen2",
		Profile:       "p2",
		MaxSeq:        plan.MaxSeq,
		KVDType:       plan.KVDType,
		PrefillMode:   plan.PrefillMode,
		FreeVRAMMB:    1200,
		EngineVersion: "v3.0-native-cuda",
	}, nil
}

func (w *toolCallMockWorker) GenerateStream(ctx context.Context, prompt string, params domain.GenerationParams, onToken func(tok string) error) (domain.GenerationStats, error) {
	w.lastPrompt = prompt
	for _, tok := range w.tokens {
		if err := onToken(tok); err != nil {
			return domain.GenerationStats{}, err
		}
	}
	return domain.GenerationStats{PromptTokens: 42, CompletionTokens: len(w.tokens)}, nil
}

func (w *toolCallMockWorker) Status(ctx context.Context) (ports.WorkerStatus, error) {
	return ports.WorkerStatus{Loaded: true, Arch: "qwen2"}, nil
}
func (w *toolCallMockWorker) Unload(ctx context.Context) error   { return nil }
func (w *toolCallMockWorker) Shutdown(ctx context.Context) error { return nil }

func TestToolCallStreamParserSplitTokens(t *testing.T) {
	p := newToolCallStreamParser("test")
	chunks := []string{"Let me check. ", "<to", "ol_call>", "\n{\"name\":\"read\",", "\"arguments\":{\"path\":\"a.go\"}}\n", "</tool_", "call>"}
	var text strings.Builder
	var calls []domain.ToolCall
	for _, c := range chunks {
		if err := p.Feed(c, func(s string) error {
			text.WriteString(s)
			return nil
		}, func(_ int, tc domain.ToolCall) error {
			calls = append(calls, tc)
			return nil
		}); err != nil {
			t.Fatalf("Feed(%q): %v", c, err)
		}
	}
	if err := p.Flush(func(s string) error {
		text.WriteString(s)
		return nil
	}, func(_ int, tc domain.ToolCall) error {
		calls = append(calls, tc)
		return nil
	}); err != nil {
		t.Fatalf("Flush: %v", err)
	}
	if text.String() != "Let me check. " {
		t.Fatalf("text = %q, want %q", text.String(), "Let me check. ")
	}
	if len(calls) != 1 || calls[0].Function.Name != "read" || calls[0].Function.Arguments != `{"path":"a.go"}` {
		t.Fatalf("unexpected tool calls: %+v", calls)
	}
}

func TestOpenAIChatCompletionsOpenCodeToolCallsSSEAndNonStream(t *testing.T) {
	store, err := db.OpenSQLite(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	wk := &toolCallMockWorker{
		tokens: []string{"Checking file.\n", "<tool", "_call>\n", `{"name":"read","arguments":{"path":"README.md"}}`, "\n</tool_call>"},
	}
	svc := usecases.NewNodeService(fakeProbe{}, wk, store, store)
	svc.SetRuntimeDefaults(32768, "fp8")
	cartPath := writeMockHPKIA(t, t.TempDir())
	if _, err := svc.RegisterCartridge(context.Background(), "qwen2.5-7b-p2", cartPath); err != nil {
		t.Fatalf("RegisterCartridge failed: %v", err)
	}

	srv, err := NewServer(Config{ListenAddr: "127.0.0.1:11435"}, svc)
	if err != nil {
		t.Fatal(err)
	}
	handler := srv.Handler()

	reqBody := `{
		"model": "qwen2.5-7b-p2",
		"stream": true,
		"stream_options": {"include_usage": true},
		"messages": [
			{"role": "developer", "content": "You are a coding assistant."},
			{"role": "user", "content": "Read README.md"}
		],
		"tools": [
			{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object"}}}
		]
	}`
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(reqBody))
	req.RemoteAddr = "127.0.0.1:12345"
	handler.ServeHTTP(rec, req)

	body := rec.Body.String()
	if rec.Code != http.StatusOK {
		t.Fatalf("SSE status=%d body=%s", rec.Code, body)
	}
	for _, want := range []string{
		`"role":"assistant"`,
		`"content":"Checking file.\n"`,
		`"tool_calls":[`,
		`"name":"read"`,
		`"finish_reason":"tool_calls"`,
		`"prompt_tokens":42`,
		"data: [DONE]",
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("SSE body missing %q\nbody:\n%s", want, body)
		}
	}
	if !strings.Contains(wk.lastPrompt, "<|im_start|>system\nYou are a coding assistant.") || !strings.Contains(wk.lastPrompt, "<tools>") {
		t.Fatalf("prompt missing developer->system or <tools>:\n%s", wk.lastPrompt)
	}
	if wk.lastPlan.MaxSeq != 32768 || wk.lastPlan.KVDType != "fp8" {
		t.Fatalf("expected runtime defaults 32768/fp8, got %+v", wk.lastPlan)
	}

	// Non-streaming tool call check
	nonStreamBody := strings.Replace(reqBody, `"stream": true`, `"stream": false`, 1)
	rec2 := httptest.NewRecorder()
	req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(nonStreamBody))
	req2.RemoteAddr = "127.0.0.1:12345"
	handler.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("non-stream status=%d body=%s", rec2.Code, rec2.Body.String())
	}
	var resp struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content   string            `json:"content"`
				ToolCalls []domain.ToolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rec2.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode non-stream resp: %v", err)
	}
	if len(resp.Choices) != 1 || resp.Choices[0].FinishReason != "tool_calls" || len(resp.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("unexpected non-stream tool_calls resp: %+v", resp)
	}
}
