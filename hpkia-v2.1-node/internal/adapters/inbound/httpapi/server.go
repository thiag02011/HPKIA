// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"crypto/subtle"
	"encoding/json"
	"fmt"
	"log"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"

	"hpkia/internal/application/usecases"
	"hpkia/internal/domain"
)

type Config struct {
	ListenAddr   string
	BearerToken  string
	AllowCIDRs   []string
	InsecureLAN  bool
}

type Server struct {
	cfg      Config
	svc      *usecases.NodeService
	networks []*net.IPNet
	mux      *http.ServeMux
}

func NewServer(cfg Config, svc *usecases.NodeService) (*Server, error) {
	if !isLoopbackAddr(cfg.ListenAddr) && cfg.BearerToken == "" && !cfg.InsecureLAN {
		return nil, fmt.Errorf("refusing to bind LAN address %q without BearerToken (set --token / HPKIA_API_TOKEN or --insecure-lan)", cfg.ListenAddr)
	}
	var nets []*net.IPNet
	for _, c := range cfg.AllowCIDRs {
		c = strings.TrimSpace(c)
		if c == "" {
			continue
		}
		_, ipNet, err := net.ParseCIDR(c)
		if err != nil {
			return nil, fmt.Errorf("invalid allow-cidr %q: %w", c, err)
		}
		nets = append(nets, ipNet)
	}

	s := &Server{
		cfg:      cfg,
		svc:      svc,
		networks: nets,
		mux:      http.NewServeMux(),
	}
	s.routes()
	return s, nil
}

func (s *Server) Handler() http.Handler {
	return s.securityMiddleware(s.mux)
}

func (s *Server) routes() {
	s.mux.HandleFunc("GET /healthz", s.handleHealth)

	// OpenAI v1 compatible endpoints
	s.mux.HandleFunc("GET /v1/models", s.handleOpenAIModels)
	s.mux.HandleFunc("POST /v1/chat/completions", s.handleOpenAIChatCompletions)
	s.mux.HandleFunc("POST /v1/completions", s.handleOpenAICompletions)

	// Ollama compatible endpoints
	s.mux.HandleFunc("GET /api/tags", s.handleOllamaTags)
	s.mux.HandleFunc("GET /api/ps", s.handleOllamaPS)
	s.mux.HandleFunc("POST /api/show", s.handleOllamaShow)
	s.mux.HandleFunc("POST /api/chat", s.handleOllamaChat)
	s.mux.HandleFunc("POST /api/generate", s.handleOllamaGenerate)
}

func (s *Server) securityMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/healthz" {
			next.ServeHTTP(w, r)
			return
		}
		if len(s.networks) > 0 {
			host, _, err := net.SplitHostPort(r.RemoteAddr)
			if err != nil {
				host = r.RemoteAddr
			}
			ip := net.ParseIP(host)
			allowed := false
			for _, n := range s.networks {
				if ip != nil && n.Contains(ip) {
					allowed = true
					break
				}
			}
			if !allowed {
				writeJSONError(w, http.StatusForbidden, "client IP not allowed by CIDR policy")
				return
			}
		}
		if s.cfg.BearerToken != "" {
			auth := r.Header.Get("Authorization")
			want := "Bearer " + s.cfg.BearerToken
			if subtle.ConstantTimeCompare([]byte(auth), []byte(want)) != 1 {
				writeJSONError(w, http.StatusUnauthorized, "missing or invalid Bearer token")
				return
			}
		}
		next.ServeHTTP(w, r)
	})
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	alias, st, _ := s.svc.ActiveStatus(r.Context())
	writeJSON(w, http.StatusOK, map[string]any{
		"status":       "ok",
		"active_model": alias,
		"worker":       st,
	})
}

// ---------------------------------------------------------------------------
// OpenAI v1 Endpoints
// ---------------------------------------------------------------------------

func (s *Server) handleOpenAIModels(w http.ResponseWriter, r *http.Request) {
	list, err := s.svc.ListCartridges(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	data := make([]map[string]any, 0, len(list))
	for _, c := range list {
		data = append(data, map[string]any{
			"id":       c.ModelAlias,
			"object":   "model",
			"created":  c.CreatedAt.Unix(),
			"owned_by": "hpkia",
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   data,
	})
}

type openAIChatReq struct {
	Model               string               `json:"model"`
	Messages            []domain.ChatMessage `json:"messages"`
	Stream              bool                 `json:"stream"`
	MaxTokens           int                  `json:"max_tokens"`
	MaxCompletionTokens int                  `json:"max_completion_tokens"`
	Temperature         float64              `json:"temperature"`
	TopP                float64              `json:"top_p"`
	Stop                any                  `json:"stop"`
	RepeatPenalty       float64              `json:"repetition_penalty"`
	ThinkingMode        string               `json:"thinking_mode"`
	Tools               []json.RawMessage    `json:"tools"`
	ToolChoice          any                  `json:"tool_choice"`
	StreamOptions       *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
}

func (s *Server) handleOpenAIChatCompletions(w http.ResponseWriter, r *http.Request) {
	var req openAIChatReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid json body: "+err.Error())
		return
	}
	if err := usecases.ValidateModelAlias(req.Model); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = req.MaxCompletionTokens
	}
	if maxTok <= 0 {
		maxTok = 4096
	}
	params := domain.GenerationParams{
		MaxTokens:     maxTok,
		Temperature:   req.Temperature,
		TopP:          req.TopP,
		RepeatPenalty: req.RepeatPenalty,
		Stop:          parseStops(req.Stop),
		ThinkingMode:  req.ThinkingMode,
		Tools:         req.Tools,
	}
	nowNano := time.Now().UnixNano()
	id := fmt.Sprintf("chatcmpl-%d", nowNano)
	idSuffix := fmt.Sprintf("%d", nowNano)
	created := time.Now().Unix()

	if req.Stream {
		flusher, ok := w.(http.Flusher)
		if !ok {
			writeJSONError(w, http.StatusInternalServerError, "streaming unsupported")
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")

		var writeMu sync.Mutex
		emitChunk := func(delta map[string]any, finishReason any) error {
			chunk := map[string]any{
				"id":      id,
				"object":  "chat.completion.chunk",
				"created": created,
				"model":   req.Model,
				"choices": []map[string]any{{
					"index":         0,
					"delta":         delta,
					"finish_reason": finishReason,
				}},
			}
			b, _ := json.Marshal(chunk)
			writeMu.Lock()
			_, wErr := fmt.Fprintf(w, "data: %s\n\n", b)
			flusher.Flush()
			writeMu.Unlock()
			return wErr
		}

		// Emit initial assistant role chunk as expected by @ai-sdk/openai-compatible / OpenCode.
		if err := emitChunk(map[string]any{"role": "assistant"}, nil); err != nil {
			return
		}

		// Keep SSE connection alive during long prefills (e.g. 8K-16K prompts taking >30s).
		hbStop := make(chan struct{})
		hbDone := make(chan struct{})
		go func() {
			defer close(hbDone)
			ticker := time.NewTicker(5 * time.Second)
			defer ticker.Stop()
			for {
				select {
				case <-hbStop:
					return
				case <-r.Context().Done():
					return
				case <-ticker.C:
					writeMu.Lock()
					_, _ = fmt.Fprint(w, ": keepalive\n\n")
					flusher.Flush()
					writeMu.Unlock()
				}
			}
		}()

		parser := newToolCallStreamParser(idSuffix)
		onText := func(txt string) error {
			return emitChunk(map[string]any{"content": txt}, nil)
		}
		onToolCall := func(idx int, tc domain.ToolCall) error {
			return emitChunk(map[string]any{
				"tool_calls": []map[string]any{{
					"index": idx,
					"id":    tc.ID,
					"type":  tc.Type,
					"function": map[string]any{
						"name":      tc.Function.Name,
						"arguments": tc.Function.Arguments,
					},
				}},
			}, nil)
		}

		stats, err := s.svc.GenerateChat(r.Context(), req.Model, req.Messages, params, 0, func(tok string) error {
			return parser.Feed(tok, onText, onToolCall)
		})
		close(hbStop)
		<-hbDone
		if err != nil {
			log.Printf("[HTTP ERROR] /v1/chat/completions stream failed: %v", err)
			errPayload, _ := json.Marshal(map[string]any{"error": map[string]any{"message": err.Error(), "type": "server_error"}})
			writeMu.Lock()
			_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", errPayload)
			flusher.Flush()
			writeMu.Unlock()
			return
		}
		if err := parser.Flush(onText, onToolCall); err != nil {
			return
		}

		finishReason := "stop"
		if parser.HasToolCalls() {
			finishReason = "tool_calls"
		}
		endChunk := map[string]any{
			"id":      id,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   req.Model,
			"choices": []map[string]any{{
				"index":         0,
				"delta":         map[string]any{},
				"finish_reason": finishReason,
			}},
		}
		if req.StreamOptions != nil && req.StreamOptions.IncludeUsage {
			endChunk["usage"] = map[string]any{
				"prompt_tokens":     stats.PromptTokens,
				"completion_tokens": stats.CompletionTokens,
				"total_tokens":      stats.PromptTokens + stats.CompletionTokens,
			}
		}
		b, _ := json.Marshal(endChunk)
		writeMu.Lock()
		fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", b)
		flusher.Flush()
		writeMu.Unlock()
		return
	}

	var sb strings.Builder
	stats, err := s.svc.GenerateChat(r.Context(), req.Model, req.Messages, params, 0, func(tok string) error {
		sb.WriteString(tok)
		return nil
	})
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	msgText, toolCalls := extractToolCalls(sb.String(), idSuffix)
	msgObj := map[string]any{"role": "assistant", "content": msgText}
	finishReason := "stop"
	if len(toolCalls) > 0 {
		msgObj["tool_calls"] = toolCalls
		if msgText == "" {
			msgObj["content"] = nil
		}
		finishReason = "tool_calls"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id":      id,
		"object":  "chat.completion",
		"created": created,
		"model":   req.Model,
		"choices": []map[string]any{{
			"index":         0,
			"message":       msgObj,
			"finish_reason": finishReason,
		}},
		"usage": map[string]any{
			"prompt_tokens":     stats.PromptTokens,
			"completion_tokens": stats.CompletionTokens,
			"total_tokens":      stats.PromptTokens + stats.CompletionTokens,
		},
	})
}

type openAICompletionReq struct {
	Model         string  `json:"model"`
	Prompt        string  `json:"prompt"`
	Stream        bool    `json:"stream"`
	MaxTokens     int     `json:"max_tokens"`
	Temperature   float64 `json:"temperature"`
	TopP          float64 `json:"top_p"`
	Stop          any     `json:"stop"`
	RepeatPenalty float64 `json:"repetition_penalty"`
}

func (s *Server) handleOpenAICompletions(w http.ResponseWriter, r *http.Request) {
	var req openAICompletionReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid json body: "+err.Error())
		return
	}
	if err := usecases.ValidateModelAlias(req.Model); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	params := domain.GenerationParams{
		MaxTokens:     req.MaxTokens,
		Temperature:   req.Temperature,
		TopP:          req.TopP,
		RepeatPenalty: req.RepeatPenalty,
		Stop:          parseStops(req.Stop),
	}
	id := fmt.Sprintf("cmpl-%d", time.Now().UnixNano())
	created := time.Now().Unix()

	if req.Stream {
		flusher, ok := w.(http.Flusher)
		if !ok {
			writeJSONError(w, http.StatusInternalServerError, "streaming unsupported")
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")

		_, err := s.svc.GenerateRaw(r.Context(), req.Model, req.Prompt, params, 0, func(tok string) error {
			chunk := map[string]any{
				"id":      id,
				"object":  "text_completion",
				"created": created,
				"model":   req.Model,
				"choices": []map[string]any{{
					"index":         0,
					"text":          tok,
					"finish_reason": nil,
				}},
			}
			b, _ := json.Marshal(chunk)
			_, wErr := fmt.Fprintf(w, "data: %s\n\n", b)
			flusher.Flush()
			return wErr
		})
		if err != nil {
			return
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
		return
	}

	var sb strings.Builder
	stats, err := s.svc.GenerateRaw(r.Context(), req.Model, req.Prompt, params, 0, func(tok string) error {
		sb.WriteString(tok)
		return nil
	})
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id":      id,
		"object":  "text_completion",
		"created": created,
		"model":   req.Model,
		"choices": []map[string]any{{
			"index":         0,
			"text":          sb.String(),
			"finish_reason": "stop",
		}},
		"usage": map[string]any{
			"prompt_tokens":     stats.PromptTokens,
			"completion_tokens": stats.CompletionTokens,
			"total_tokens":      stats.PromptTokens + stats.CompletionTokens,
		},
	})
}

// ---------------------------------------------------------------------------
// Ollama Compatible Endpoints
// ---------------------------------------------------------------------------

func (s *Server) handleOllamaTags(w http.ResponseWriter, r *http.Request) {
	list, err := s.svc.ListCartridges(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	models := make([]map[string]any, 0, len(list))
	for _, c := range list {
		models = append(models, map[string]any{
			"name":        c.ModelAlias,
			"model":       c.ModelAlias,
			"modified_at": c.CreatedAt.UTC().Format(time.RFC3339),
			"size":        c.FileSizeBytes,
			"digest":      c.SHA256,
			"details": map[string]any{
				"format":             "hpkia-v" + c.FormatVersion,
				"quantization_level": string(c.Profile),
			},
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"models": models})
}

func (s *Server) handleOllamaPS(w http.ResponseWriter, r *http.Request) {
	alias, st, _ := s.svc.ActiveStatus(r.Context())
	models := []map[string]any{}
	if st.Loaded && alias != "" {
		models = append(models, map[string]any{
			"name":      alias,
			"model":     alias,
			"context":   st.MaxSeq,
			"kv_dtype":  st.KVDType,
			"prefill":   st.PrefillMode,
			"engine":    st.EngineVersion,
			"processor": "100% GPU",
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"models": models})
}

func (s *Server) handleOllamaShow(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Name  string `json:"name"`
		Model string `json:"model"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	alias := req.Model
	if alias == "" {
		alias = req.Name
	}
	list, err := s.svc.ListCartridges(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	for _, c := range list {
		if c.ModelAlias == alias {
			writeJSON(w, http.StatusOK, map[string]any{
				"modelfile": fmt.Sprintf("FROM %s", c.FilePath),
				"details": map[string]any{
					"format":             "hpkia-v" + c.FormatVersion,
					"quantization_level": string(c.Profile),
					"kd_steps":           c.KDSteps,
				},
			})
			return
		}
	}
	writeJSONError(w, http.StatusNotFound, "model not found")
}

type ollamaOptions struct {
	Temperature   float64  `json:"temperature"`
	TopP          float64  `json:"top_p"`
	TopK          int      `json:"top_k"`
	RepeatPenalty float64  `json:"repeat_penalty"`
	NumPredict    int      `json:"num_predict"`
	NumCtx        int      `json:"num_ctx"`
	Stop          []string `json:"stop"`
}

func (s *Server) handleOllamaChat(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Model    string               `json:"model"`
		Messages []domain.ChatMessage `json:"messages"`
		Stream   *bool                `json:"stream"`
		Think    *bool                `json:"think"`
		Options  ollamaOptions        `json:"options"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	stream := true
	if req.Stream != nil {
		stream = *req.Stream
	}
	tm := "off"
	if req.Think != nil && *req.Think {
		tm = "on"
	}
	params := domain.GenerationParams{
		MaxTokens:     req.Options.NumPredict,
		Temperature:   req.Options.Temperature,
		TopP:          req.Options.TopP,
		TopK:          req.Options.TopK,
		RepeatPenalty: req.Options.RepeatPenalty,
		Stop:          req.Options.Stop,
		ThinkingMode:  tm,
	}

	if stream {
		flusher, ok := w.(http.Flusher)
		if !ok {
			writeJSONError(w, http.StatusInternalServerError, "streaming unsupported")
			return
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		stats, err := s.svc.GenerateChat(r.Context(), req.Model, req.Messages, params, req.Options.NumCtx, func(tok string) error {
			b, _ := json.Marshal(map[string]any{
				"model":      req.Model,
				"created_at": time.Now().UTC().Format(time.RFC3339Nano),
				"message":    map[string]any{"role": "assistant", "content": tok},
				"done":       false,
			})
			_, wErr := w.Write(append(b, '\n'))
			flusher.Flush()
			return wErr
		})
		if err != nil {
			return
		}
		b, _ := json.Marshal(map[string]any{
			"model":                req.Model,
			"created_at":           time.Now().UTC().Format(time.RFC3339Nano),
			"message":              map[string]any{"role": "assistant", "content": ""},
			"done":                 true,
			"prompt_eval_count":    stats.PromptTokens,
			"prompt_eval_duration": stats.PrefillNS,
			"eval_count":           stats.CompletionTokens,
			"eval_duration":        stats.EvalNS,
		})
		_, _ = w.Write(append(b, '\n'))
		flusher.Flush()
		return
	}

	var sb strings.Builder
	stats, err := s.svc.GenerateChat(r.Context(), req.Model, req.Messages, params, req.Options.NumCtx, func(tok string) error {
		sb.WriteString(tok)
		return nil
	})
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"model":                req.Model,
		"created_at":           time.Now().UTC().Format(time.RFC3339Nano),
		"message":              map[string]any{"role": "assistant", "content": sb.String()},
		"done":                 true,
		"prompt_eval_count":    stats.PromptTokens,
		"prompt_eval_duration": stats.PrefillNS,
		"eval_count":           stats.CompletionTokens,
		"eval_duration":        stats.EvalNS,
	})
}

func (s *Server) handleOllamaGenerate(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Model   string        `json:"model"`
		Prompt  string        `json:"prompt"`
		Raw     bool          `json:"raw"`
		Stream  *bool         `json:"stream"`
		Think   *bool         `json:"think"`
		Options ollamaOptions `json:"options"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	stream := true
	if req.Stream != nil {
		stream = *req.Stream
	}
	tm := "off"
	if req.Think != nil && *req.Think {
		tm = "on"
	}
	params := domain.GenerationParams{
		MaxTokens:     req.Options.NumPredict,
		Temperature:   req.Options.Temperature,
		TopP:          req.Options.TopP,
		TopK:          req.Options.TopK,
		RepeatPenalty: req.Options.RepeatPenalty,
		Stop:          req.Options.Stop,
		ThinkingMode:  tm,
	}

	run := func(onToken func(string) error) (domain.GenerationStats, error) {
		if req.Raw {
			return s.svc.GenerateRaw(r.Context(), req.Model, req.Prompt, params, req.Options.NumCtx, onToken)
		}
		msgs := []domain.ChatMessage{{Role: "user", Content: req.Prompt}}
		return s.svc.GenerateChat(r.Context(), req.Model, msgs, params, req.Options.NumCtx, onToken)
	}

	if stream {
		flusher, ok := w.(http.Flusher)
		if !ok {
			writeJSONError(w, http.StatusInternalServerError, "streaming unsupported")
			return
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		stats, err := run(func(tok string) error {
			b, _ := json.Marshal(map[string]any{
				"model":      req.Model,
				"created_at": time.Now().UTC().Format(time.RFC3339Nano),
				"response":   tok,
				"done":       false,
			})
			_, wErr := w.Write(append(b, '\n'))
			flusher.Flush()
			return wErr
		})
		if err != nil {
			return
		}
		b, _ := json.Marshal(map[string]any{
			"model":                req.Model,
			"created_at":           time.Now().UTC().Format(time.RFC3339Nano),
			"response":             "",
			"done":                 true,
			"prompt_eval_count":    stats.PromptTokens,
			"prompt_eval_duration": stats.PrefillNS,
			"eval_count":           stats.CompletionTokens,
			"eval_duration":        stats.EvalNS,
		})
		_, _ = w.Write(append(b, '\n'))
		flusher.Flush()
		return
	}

	var sb strings.Builder
	stats, err := run(func(tok string) error {
		sb.WriteString(tok)
		return nil
	})
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"model":                req.Model,
		"created_at":           time.Now().UTC().Format(time.RFC3339Nano),
		"response":             sb.String(),
		"done":                 true,
		"prompt_eval_count":    stats.PromptTokens,
		"prompt_eval_duration": stats.PrefillNS,
		"eval_count":           stats.CompletionTokens,
		"eval_duration":        stats.EvalNS,
	})
}

func parseStops(v any) []string {
	switch t := v.(type) {
	case string:
		if t != "" {
			return []string{t}
		}
	case []any:
		out := make([]string, 0, len(t))
		for _, item := range t {
			if s, ok := item.(string); ok && s != "" {
				out = append(out, s)
			}
		}
		return out
	}
	return nil
}

func isLoopbackAddr(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		host = addr
	}
	host = strings.TrimSpace(host)
	if host == "localhost" || host == "127.0.0.1" || host == "::1" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func writeJSON(w http.ResponseWriter, code int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeJSONError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    "hpkia_error",
		},
	})
}
