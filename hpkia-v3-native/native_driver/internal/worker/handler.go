// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package worker

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
)

// GPUBackend abstracts the native CUDA/HIP driver for mockable tests.
type GPUBackend interface {
	DeviceInfo() (name string, freeMB int, totalMB int, err error)
	CompileAndLoadCU(cuSource string, name string) (uintptr, error)
	UnloadModule(mod uintptr)
	Close()
}

type GenStats struct {
	PromptTokens     int   `json:"prompt_tokens"`
	CompletionTokens int   `json:"completion_tokens"`
	PrefillNS        int64 `json:"prefill_ns"`
	EvalNS           int64 `json:"eval_ns"`
	DraftTokens      int   `json:"draft_tokens,omitempty"`
	AcceptedTokens   int   `json:"accepted_tokens,omitempty"`
}

// SpeculativeEngine is an optional extension implemented by engines that support
// lossless draft+target speculative decoding on the same GPU.
type SpeculativeEngine interface {
	LoadDraft(path string, maxSeqReq int, kvDTypeReq string) error
	UnloadDraft()
	DraftLoaded() bool
	DraftPath() string
	SetLMHeadVocab(spec float64) (int, error)
	SetDraftLMHeadVocab(spec float64) (int, error)
	ActiveLMHeadVocab() int
	ActiveDraftLMHeadVocab() int
	GenerateStreamSpeculative(
		prompt string,
		maxTokens int,
		temp, topP float64,
		topK int,
		repPen float64,
		specK int,
		stops []string,
		onToken func(string) error,
	) (GenStats, error)
}

// InferenceEngine abstracts the full native dense/MoE GPU engine so `ServeIO`
// supports live zero-Python inference AND 100% mockable unit tests.
type InferenceEngine interface {
	Load(path string, maxSeqReq int, kvDTypeReq string) error
	Unload()
	IsLoaded() bool
	CartPath() string
	Arch() string
	Profile() string
	MaxSeq() int
	KVFP8() bool
	FreeVRAMMB() int
	GenerateStream(
		prompt string,
		maxTokens int,
		temp, topP float64,
		topK int,
		repPen float64,
		stops []string,
		onToken func(string) error,
	) (GenStats, error)
}

type HPKIAHeader struct {
	Meta struct {
		FormatVersion string `json:"format_version"`
		Arch          string `json:"arch"`
		Profile       string `json:"profile"`
		BlockCount    int    `json:"block_count"`
		Dim           int    `json:"dim"`
		NKV           int    `json:"n_kv"`
		HeadDim       *int   `json:"head_dim"`
	} `json:"meta"`
	Index []struct {
		Name string `json:"name"`
		Kind string `json:"kind"`
		Off  int64  `json:"off"`
		Len  int64  `json:"len"`
	} `json:"index"`
}

func ReadHPKIAHeader(path string) (*HPKIAHeader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var prefix [13]byte
	if _, err := io.ReadFull(f, prefix[:]); err != nil {
		return nil, err
	}
	if !bytes.Equal(prefix[:5], []byte("HPKIA")) {
		return nil, fmt.Errorf("invalid HPKIA magic")
	}
	hlen := binary.LittleEndian.Uint64(prefix[5:13])
	if hlen == 0 || hlen > 256*1024*1024 {
		return nil, fmt.Errorf("invalid header length: %d", hlen)
	}
	raw := make([]byte, hlen)
	if _, err := io.ReadFull(f, raw); err != nil {
		return nil, err
	}
	var hdr HPKIAHeader
	if err := json.Unmarshal(raw, &hdr); err != nil {
		return nil, err
	}
	return &hdr, nil
}

func InlineKernelSource(rootDir, cuRel string) (string, error) {
	compat, err := os.ReadFile(filepath.Join(rootDir, "include", "hpkia", "compat_gpu.cuh"))
	if err != nil {
		return "", err
	}
	cu, err := os.ReadFile(filepath.Join(rootDir, cuRel))
	if err != nil {
		return "", err
	}
	prelude := "typedef signed char int8_t;\ntypedef unsigned char uint8_t;\ntypedef unsigned short uint16_t;\ntypedef unsigned int uint32_t;\ntypedef int int32_t;\ntypedef unsigned long long uint64_t;\ntypedef unsigned long long size_t;\n"
	cClean := prelude + strings.ReplaceAll(string(compat), "#include <stdint.h>", "")
	return strings.ReplaceAll(string(cu), `#include "hpkia/compat_gpu.cuh"`, cClean), nil
}

type Server struct {
	gpu      GPUBackend
	engine   InferenceEngine
	modules  []uintptr
	loaded   bool
	cartPath string
	arch     string
	profile  string
	maxSeq   int
	kvDType  string
}

func NewServer(gpu GPUBackend) *Server {
	return &Server{
		gpu:     gpu,
		maxSeq:  8192,
		kvDType: "bf16",
	}
}

func NewServerWithEngine(engine InferenceEngine) *Server {
	return &Server{
		engine:  engine,
		maxSeq:  8192,
		kvDType: "bf16",
	}
}

func (s *Server) CompileAllKernels(v3Root string) error {
	rels := []string{
		filepath.Join("src", "kernels", "fwht128_rmsnorm.cu"),
		filepath.Join("src", "kernels", "rvq_gemv_24bit.cu"),
		filepath.Join("src", "kernels", "paged_flash_decode.cu"),
	}
	for _, rel := range rels {
		src, err := InlineKernelSource(v3Root, rel)
		if err != nil {
			s.UnloadAll()
			return fmt.Errorf("read kernel %s: %w", rel, err)
		}
		mod, err := s.gpu.CompileAndLoadCU(src, filepath.Base(rel))
		if err != nil {
			s.UnloadAll()
			return fmt.Errorf("compile %s: %w", rel, err)
		}
		s.modules = append(s.modules, mod)
	}
	return nil
}

func (s *Server) UnloadAll() {
	if s.gpu != nil {
		for _, m := range s.modules {
			s.gpu.UnloadModule(m)
		}
	}
	s.modules = nil
}

func (s *Server) statusMap() map[string]any {
	if s.engine != nil {
		kv := "bf16"
		if kvProv, ok := s.engine.(interface{ KVDType() string }); ok {
			kv = kvProv.KVDType()
		} else if s.engine.KVFP8() {
			kv = "fp8"
		}
		prefillMode := "full"
		cudaGraph := false
		maxPrefillBatch := 0
		if tel, ok := s.engine.(interface {
			PrefillMode() string
			CUDAGraphActive() bool
			MaxPrefillBatch() int
		}); ok {
			prefillMode = tel.PrefillMode()
			cudaGraph = tel.CUDAGraphActive()
			maxPrefillBatch = tel.MaxPrefillBatch()
		}
		m := map[string]any{
			"loaded":            s.engine.IsLoaded(),
			"cartridge_path":    s.engine.CartPath(),
			"arch":              s.engine.Arch(),
			"profile":           s.engine.Profile(),
			"max_seq":           s.engine.MaxSeq(),
			"kv_dtype":          kv,
			"prefill_mode":      prefillMode,
			"prefill_batch_max": maxPrefillBatch,
			"cuda_graph":        cudaGraph,
			"free_vram_mb":      s.engine.FreeVRAMMB(),
			"engine_version":    "v3.2-native-cuda",
		}
		if specEng, ok := s.engine.(SpeculativeEngine); ok {
			m["lmhead_vocab"] = specEng.ActiveLMHeadVocab()
			m["draft_loaded"] = specEng.DraftLoaded()
			if specEng.DraftLoaded() {
				m["draft_cartridge_path"] = specEng.DraftPath()
				m["draft_lmhead_vocab"] = specEng.ActiveDraftLMHeadVocab()
			}
		}
		return m
	}
	_, freeMB, _, _ := s.gpu.DeviceInfo()
	return map[string]any{
		"loaded":         s.loaded,
		"cartridge_path": s.cartPath,
		"arch":           s.arch,
		"profile":        s.profile,
		"max_seq":        s.maxSeq,
		"kv_dtype":       s.kvDType,
		"prefill_mode":   "full",
		"free_vram_mb":   freeMB,
		"engine_version": "v3.0-native-cuda",
	}
}

var errGenCancelled = errors.New("generation cancelled")

func (s *Server) ServeIO(in io.Reader, out io.Writer) error {
	emit := func(v any) {
		b, _ := json.Marshal(v)
		_, _ = fmt.Fprintln(out, string(b))
	}
	emit(map[string]any{"ok": true, "type": "ready", "engine_version": "v3.0-native-cuda"})

	type inItem struct {
		req     map[string]any
		parseEr error
	}
	cmdCh := make(chan inItem, 16)
	scanErrCh := make(chan error, 1)
	var generating atomic.Bool
	var cancelGen atomic.Bool

	go func() {
		defer close(cmdCh)
		sc := bufio.NewScanner(in)
		sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
		for sc.Scan() {
			line := strings.TrimSpace(strings.TrimPrefix(sc.Text(), "\ufeff"))
			if line == "" {
				continue
			}
			var req map[string]any
			if err := json.Unmarshal([]byte(line), &req); err != nil {
				cmdCh <- inItem{parseEr: err}
				continue
			}
			if cmd, _ := req["cmd"].(string); strings.EqualFold(cmd, "cancel") {
				if generating.Load() {
					cancelGen.Store(true)
				}
				continue
			}
			cmdCh <- inItem{req: req}
		}
		scanErrCh <- sc.Err()
	}()

	for item := range cmdCh {
		if item.parseEr != nil {
			emit(map[string]any{"ok": false, "type": "error", "error": item.parseEr.Error()})
			continue
		}
		req := item.req
		reqID, _ := req["req_id"].(string)
		withReqID := func(m map[string]any) map[string]any {
			if reqID != "" {
				m["req_id"] = reqID
			}
			return m
		}

		cmd, _ := req["cmd"].(string)
		switch strings.ToLower(cmd) {
		case "load":
			p, _ := req["cartridge_path"].(string)
			maxSeqReq := 0
			if f, ok := req["max_seq"].(float64); ok && f > 0 {
				maxSeqReq = int(f)
			}
			kvReq, _ := req["kv_dtype"].(string)
			draftPath, _ := req["draft_cartridge_path"].(string)
			draftKV, _ := req["draft_kv_dtype"].(string)
			if draftKV == "" {
				draftKV = kvReq
			}
			lmVocab, _ := req["lmhead_vocab"].(float64)
			draftLMVocab, _ := req["draft_lmhead_vocab"].(float64)

			if s.engine != nil {
				if specEng, ok := s.engine.(SpeculativeEngine); ok {
					specEng.UnloadDraft()
				}
				if err := s.engine.Load(p, maxSeqReq, kvReq); err != nil {
					emit(withReqID(map[string]any{"ok": false, "type": "error", "error": err.Error()}))
					continue
				}
				if lmVocab > 0 {
					if specEng, ok := s.engine.(SpeculativeEngine); ok {
						if _, err := specEng.SetLMHeadVocab(lmVocab); err != nil {
							emit(withReqID(map[string]any{"ok": false, "type": "error", "error": err.Error()}))
							continue
						}
					}
				}
				if draftPath != "" {
					specEng, ok := s.engine.(SpeculativeEngine)
					if !ok {
						emit(withReqID(map[string]any{"ok": false, "type": "error", "error": "engine does not support speculative draft"}))
						continue
					}
					if err := specEng.LoadDraft(draftPath, maxSeqReq, draftKV); err != nil {
						emit(withReqID(map[string]any{"ok": false, "type": "error", "error": "draft load failed: " + err.Error()}))
						continue
					}
					if draftLMVocab > 0 {
						if _, err := specEng.SetDraftLMHeadVocab(draftLMVocab); err != nil {
							emit(withReqID(map[string]any{"ok": false, "type": "error", "error": "draft lmhead_vocab: " + err.Error()}))
							continue
						}
					}
				}
				emit(withReqID(map[string]any{"ok": true, "type": "loaded", "status": s.statusMap()}))
				continue
			}

			hdr, err := ReadHPKIAHeader(p)
			if err != nil {
				emit(withReqID(map[string]any{"ok": false, "type": "error", "error": err.Error()}))
				continue
			}
			s.loaded = true
			s.cartPath, s.arch, s.profile = p, hdr.Meta.Arch, hdr.Meta.Profile
			emit(withReqID(map[string]any{"ok": true, "type": "loaded", "status": s.statusMap()}))

		case "status":
			emit(withReqID(map[string]any{"ok": true, "type": "status", "status": s.statusMap()}))

		case "generate":
			if s.engine == nil {
				emit(withReqID(map[string]any{"ok": false, "type": "error", "error": "inference engine not attached"}))
				continue
			}
			prompt, _ := req["prompt"].(string)
			maxTok := 512
			if f, ok := req["max_tokens"].(float64); ok && f > 0 {
				maxTok = int(f)
			}
			temp, _ := req["temperature"].(float64)
			topP := 0.95
			if f, ok := req["top_p"].(float64); ok && f > 0 {
				topP = f
			}
			topK := 0
			if f, ok := req["top_k"].(float64); ok && f > 0 {
				topK = int(f)
			}
			repPen := 1.0
			if f, ok := req["repeat_penalty"].(float64); ok && f > 0 {
				repPen = f
			}
			var stops []string
			if rawStops, ok := req["stop"].([]any); ok {
				for _, item := range rawStops {
					if sv, ok := item.(string); ok && sv != "" {
						stops = append(stops, sv)
					}
				}
			}

			specK := -1
			if f, ok := req["spec_k"].(float64); ok {
				specK = int(f)
			}

			cancelGen.Store(false)
			generating.Store(true)
			tokCb := func(tok string) error {
				if cancelGen.Load() {
					return errGenCancelled
				}
				emit(withReqID(map[string]any{"ok": true, "type": "token", "text": tok}))
				return nil
			}
			var stats GenStats
			var err error
			if specEng, ok := s.engine.(SpeculativeEngine); ok && specEng.DraftLoaded() && specK != 0 {
				kUse := specK
				if kUse < 0 {
					kUse = 5
				}
				stats, err = specEng.GenerateStreamSpeculative(prompt, maxTok, temp, topP, topK, repPen, kUse, stops, tokCb)
			} else {
				stats, err = s.engine.GenerateStream(prompt, maxTok, temp, topP, topK, repPen, stops, tokCb)
			}
			generating.Store(false)
			if errors.Is(err, errGenCancelled) {
				emit(withReqID(map[string]any{"ok": true, "type": "done", "cancelled": true, "stats": stats}))
				continue
			}
			if err != nil {
				emit(withReqID(map[string]any{"ok": false, "type": "error", "error": err.Error()}))
				continue
			}
			emit(withReqID(map[string]any{"ok": true, "type": "done", "stats": stats}))

		case "unload":
			if s.engine != nil {
				s.engine.Unload()
			} else {
				s.loaded, s.cartPath, s.arch, s.profile = false, "", "", ""
			}
			emit(withReqID(map[string]any{"ok": true, "type": "unloaded", "status": s.statusMap()}))

		case "shutdown":
			if s.engine != nil {
				s.engine.Unload()
			}
			emit(withReqID(map[string]any{"ok": true, "type": "bye"}))
			return nil

		default:
			emit(withReqID(map[string]any{
				"ok": false, "type": "error",
				"error": fmt.Sprintf("unsupported or pending command %q", cmd),
			}))
		}
	}
	return <-scanErrCh
}
