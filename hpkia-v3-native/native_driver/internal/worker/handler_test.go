// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package worker

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type mockGPUBackend struct {
	name          string
	freeMB        int
	totalMB       int
	failOnKernel  string
	compiledNames []string
	unloadedMods  []uintptr
	nextHandle    uintptr
	closed        bool
}

func (m *mockGPUBackend) DeviceInfo() (string, int, int, error) {
	return m.name, m.freeMB, m.totalMB, nil
}

func (m *mockGPUBackend) CompileAndLoadCU(cuSource string, name string) (uintptr, error) {
	m.compiledNames = append(m.compiledNames, name)
	if m.failOnKernel != "" && name == m.failOnKernel {
		return 0, errors.New("mock nvrtc compile failure")
	}
	m.nextHandle++
	return m.nextHandle, nil
}

func (m *mockGPUBackend) UnloadModule(mod uintptr) {
	m.unloadedMods = append(m.unloadedMods, mod)
}

func (m *mockGPUBackend) Close() { m.closed = true }

func writeMockCartridge(t *testing.T, dir string, arch, profile string) string {
	t.Helper()
	p := filepath.Join(dir, "mock.hpkia")
	raw, _ := json.Marshal(map[string]any{
		"meta": map[string]any{
			"format_version": "2.0",
			"arch":           arch,
			"profile":        profile,
			"block_count":    40,
			"dim":            5120,
			"n_kv":           8,
			"head_dim":       128,
		},
		"index": []map[string]any{
			{"name": "blk.0.attn_q.weight.i0", "kind": "rvq_g8_l3", "off": 0, "len": 16},
		},
	})
	var buf []byte
	buf = append(buf, []byte("HPKIA")...)
	lb := make([]byte, 8)
	binary.LittleEndian.PutUint64(lb, uint64(len(raw)))
	buf = append(buf, lb...)
	buf = append(buf, raw...)
	buf = append(buf, make([]byte, 16)...)
	if err := os.WriteFile(p, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func writeFakeV3Root(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	_ = os.MkdirAll(filepath.Join(root, "include", "hpkia"), 0o755)
	_ = os.MkdirAll(filepath.Join(root, "src", "kernels"), 0o755)
	_ = os.WriteFile(filepath.Join(root, "include", "hpkia", "compat_gpu.cuh"), []byte("#include <stdint.h>\n// compat\n"), 0o644)
	for _, fn := range []string{"fwht128_rmsnorm.cu", "rvq_gemv_24bit.cu", "paged_flash_decode.cu"} {
		_ = os.WriteFile(filepath.Join(root, "src", "kernels", fn), []byte("#include \"hpkia/compat_gpu.cuh\"\nextern \"C\" __global__ void k(){}\n"), 0o644)
	}
	return root
}

func TestReadHPKIAHeaderValidAndErrors(t *testing.T) {
	dir := t.TempDir()
	good := writeMockCartridge(t, dir, "qwen3", "p3d_plus")
	hdr, err := ReadHPKIAHeader(good)
	if err != nil || hdr.Meta.Arch != "qwen3" || hdr.Meta.Profile != "p3d_plus" {
		t.Fatalf("valid ReadHPKIAHeader failed: err=%v hdr=%+v", err, hdr)
	}

	// Missing file
	if _, err := ReadHPKIAHeader(filepath.Join(dir, "missing.hpkia")); err == nil {
		t.Fatal("expected error for missing file")
	}
	// Bad magic
	bad := filepath.Join(dir, "bad.hpkia")
	_ = os.WriteFile(bad, []byte("GGUF1234567890123"), 0o644)
	if _, err := ReadHPKIAHeader(bad); err == nil || !strings.Contains(err.Error(), "magic") {
		t.Fatalf("expected magic error, got %v", err)
	}
	// Zero header len
	zero := filepath.Join(dir, "zero.hpkia")
	_ = os.WriteFile(zero, append([]byte("HPKIA"), make([]byte, 8)...), 0o644)
	if _, err := ReadHPKIAHeader(zero); err == nil {
		t.Fatal("expected error for zero header length")
	}
	// Corrupt JSON
	corrupt := filepath.Join(dir, "corrupt.hpkia")
	lb := make([]byte, 8)
	binary.LittleEndian.PutUint64(lb, 4)
	_ = os.WriteFile(corrupt, append(append([]byte("HPKIA"), lb...), []byte("{bad")...), 0o644)
	if _, err := ReadHPKIAHeader(corrupt); err == nil {
		t.Fatal("expected error for corrupt JSON")
	}
}

func TestInlineKernelSourceAndCompileAllKernels(t *testing.T) {
	root := writeFakeV3Root(t)

	src, err := InlineKernelSource(root, filepath.Join("src", "kernels", "rvq_gemv_24bit.cu"))
	if err != nil {
		t.Fatalf("InlineKernelSource failed: %v", err)
	}
	if strings.Contains(src, `#include "hpkia/compat_gpu.cuh"`) || !strings.Contains(src, "typedef unsigned char uint8_t;") {
		t.Fatalf("unexpected inlined kernel source: %q", src)
	}
	if _, err := InlineKernelSource(root, "src/kernels/nope.cu"); err == nil {
		t.Fatal("expected error for missing kernel file")
	}

	// Happy path compiles all 3 kernels
	gpu := &mockGPUBackend{name: "Mock RTX 5060", freeMB: 7031, totalMB: 8151}
	srv := NewServer(gpu)
	if err := srv.CompileAllKernels(root); err != nil {
		t.Fatalf("CompileAllKernels failed: %v", err)
	}
	if len(gpu.compiledNames) != 3 {
		t.Fatalf("expected 3 compiled kernels, got %v", gpu.compiledNames)
	}
	srv.UnloadAll()
	if len(gpu.unloadedMods) != 3 {
		t.Fatalf("expected 3 unloaded modules, got %d", len(gpu.unloadedMods))
	}

	// Failure on 2nd kernel must roll back (unload 1st module)
	gpuFail := &mockGPUBackend{failOnKernel: "rvq_gemv_24bit.cu"}
	srvFail := NewServer(gpuFail)
	if err := srvFail.CompileAllKernels(root); err == nil {
		t.Fatal("expected compile failure on 2nd kernel")
	}
	if len(gpuFail.unloadedMods) != 1 {
		t.Fatalf("expected rollback of 1st module on compile failure, got unloaded=%d", len(gpuFail.unloadedMods))
	}

	// Missing root directory triggers read error
	if err := NewServer(&mockGPUBackend{}).CompileAllKernels(t.TempDir()); err == nil {
		t.Fatal("expected read kernel error for empty root")
	}
}

func TestServeIONDJSONProtocolWithMocks(t *testing.T) {
	dir := t.TempDir()
	cart := writeMockCartridge(t, dir, "qwen3", "p3d_plus")
	gpu := &mockGPUBackend{name: "Mock RTX 5060", freeMB: 7031, totalMB: 8151}
	srv := NewServer(gpu)

	cartJSON, _ := json.Marshal(cart)
	input := strings.Join([]string{
		"",
		"\ufeff" + `{"cmd":"status","req_id":"r0"}`,
		`{not-valid-json`,
		`{"cmd":"load","cartridge_path":"missing.hpkia","req_id":"r1"}`,
		`{"cmd":"load","cartridge_path":` + string(cartJSON) + `,"req_id":"r2"}`,
		`{"cmd":"status","req_id":"r3"}`,
		`{"cmd":"unknown_op","req_id":"r4"}`,
		`{"cmd":"unload","req_id":"r5"}`,
		`{"cmd":"shutdown","req_id":"r6"}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.ServeIO(strings.NewReader(input), &out); err != nil {
		t.Fatalf("ServeIO failed: %v", err)
	}

	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 9 {
		t.Fatalf("expected 9 response frames, got %d:\n%s", len(lines), out.String())
	}

	parse := func(line string) map[string]any {
		var m map[string]any
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatalf("invalid json frame %q: %v", line, err)
		}
		return m
	}

	f0 := parse(lines[0]) // ready
	if f0["type"] != "ready" || f0["engine_version"] != "v3.0-native-cuda" {
		t.Fatalf("unexpected ready frame: %v", f0)
	}
	f1 := parse(lines[1]) // BOM-prefixed status (unloaded)
	if f1["type"] != "status" || f1["req_id"] != "r0" || f1["status"].(map[string]any)["loaded"] != false {
		t.Fatalf("unexpected r0 status: %v", f1)
	}
	f2 := parse(lines[2]) // malformed JSON error
	if f2["ok"] != false || f2["type"] != "error" {
		t.Fatalf("expected malformed json error frame, got %v", f2)
	}
	f3 := parse(lines[3]) // load missing error
	if f3["ok"] != false || f3["req_id"] != "r1" {
		t.Fatalf("expected missing load error, got %v", f3)
	}
	f4 := parse(lines[4]) // load valid
	st4 := f4["status"].(map[string]any)
	if f4["type"] != "loaded" || f4["req_id"] != "r2" || st4["arch"] != "qwen3" || st4["profile"] != "p3d_plus" || int(st4["free_vram_mb"].(float64)) != 7031 {
		t.Fatalf("unexpected loaded frame: %v", f4)
	}
	f5 := parse(lines[5]) // status loaded
	if f5["req_id"] != "r3" || f5["status"].(map[string]any)["loaded"] != true {
		t.Fatalf("unexpected loaded status: %v", f5)
	}
	f6 := parse(lines[6]) // unknown op
	if f6["ok"] != false || f6["req_id"] != "r4" {
		t.Fatalf("expected unknown op error, got %v", f6)
	}
	f7 := parse(lines[7]) // unload
	if f7["type"] != "unloaded" || f7["req_id"] != "r5" || f7["status"].(map[string]any)["loaded"] != false {
		t.Fatalf("unexpected unload frame: %v", f7)
	}
	f8 := parse(lines[8]) // shutdown
	if f8["type"] != "bye" || f8["req_id"] != "r6" {
		t.Fatalf("unexpected shutdown frame: %v", f8)
	}
}

type mockInferenceEngine struct {
	loaded      bool
	cartPath    string
	arch        string
	profile     string
	maxSeq      int
	kvFP8       bool
	kvDType     string
	freeVRAMMB  int
	prefillMode string
	cudaGraph   bool
	batchMax    int
	failLoad    bool
	failGen     bool
}

func (m *mockInferenceEngine) Load(path string, maxSeqReq int, kvDTypeReq string) error {
	if m.failLoad {
		return errors.New("mock load failed")
	}
	m.loaded = true
	m.cartPath = path
	if maxSeqReq > 0 {
		m.maxSeq = maxSeqReq
	}
	if kvDTypeReq == "fp8" {
		m.kvFP8 = true
		m.kvDType = "fp8"
	} else if kvDTypeReq == "q8_0" || kvDTypeReq == "int8" {
		m.kvFP8 = false
		m.kvDType = "q8_0"
	} else if kvDTypeReq == "bf16" {
		m.kvFP8 = false
		m.kvDType = "bf16"
	}
	return nil
}
func (m *mockInferenceEngine) Unload()               { m.loaded = false; m.cartPath = "" }
func (m *mockInferenceEngine) IsLoaded() bool        { return m.loaded }
func (m *mockInferenceEngine) CartPath() string      { return m.cartPath }
func (m *mockInferenceEngine) Arch() string          { return m.arch }
func (m *mockInferenceEngine) Profile() string       { return m.profile }
func (m *mockInferenceEngine) MaxSeq() int           { return m.maxSeq }
func (m *mockInferenceEngine) KVFP8() bool           { return m.kvFP8 }
func (m *mockInferenceEngine) KVDType() string {
	if m.kvDType != "" {
		return m.kvDType
	}
	if m.kvFP8 {
		return "fp8"
	}
	return "bf16"
}
func (m *mockInferenceEngine) FreeVRAMMB() int       { return m.freeVRAMMB }
func (m *mockInferenceEngine) PrefillMode() string   { return m.prefillMode }
func (m *mockInferenceEngine) CUDAGraphActive() bool { return m.cudaGraph }
func (m *mockInferenceEngine) MaxPrefillBatch() int  { return m.batchMax }
func (m *mockInferenceEngine) GenerateStream(
	prompt string, maxTokens int, temp, topP float64, topK int, repPen float64, stops []string, onToken func(string) error,
) (GenStats, error) {
	if m.failGen {
		return GenStats{}, errors.New("mock generate failed")
	}
	for _, tok := range []string{"39", "1"} {
		if err := onToken(tok); err != nil {
			return GenStats{}, err
		}
	}
	return GenStats{PromptTokens: 12, CompletionTokens: 2, PrefillNS: 1000, EvalNS: 2000}, nil
}

func TestServeIOWithInferenceEngineTelemetryAndStreaming(t *testing.T) {
	eng := &mockInferenceEngine{
		arch: "qwen3", profile: "p3d", maxSeq: 8192, kvFP8: false,
		freeVRAMMB: 658, prefillMode: "chunk2048", cudaGraph: true, batchMax: 512,
	}
	srv := NewServerWithEngine(eng)
	input := strings.Join([]string{
		`{"cmd":"load","cartridge_path":"qwen3.hpkia","max_seq":4096,"kv_dtype":"fp8","req_id":"l1"}`,
		`{"cmd":"generate","prompt":"17*23","max_tokens":16,"temperature":0.2,"top_p":0.9,"top_k":40,"repeat_penalty":1.1,"stop":["END"],"req_id":"g1"}`,
		`{"cmd":"unload","req_id":"u1"}`,
		`{"cmd":"shutdown","req_id":"s1"}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.ServeIO(strings.NewReader(input), &out); err != nil {
		t.Fatalf("ServeIO: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	// ready, loaded, token("39"), token("1"), done, unloaded, bye = 7 lines
	if len(lines) != 7 {
		t.Fatalf("expected 7 frames, got %d:\n%s", len(lines), out.String())
	}
	if !strings.Contains(lines[1], `"cuda_graph":true`) || !strings.Contains(lines[1], `"prefill_mode":"chunk2048"`) || !strings.Contains(lines[1], `"prefill_batch_max":512`) {
		t.Fatalf("missing v3 telemetry in loaded status: %s", lines[1])
	}
	if !strings.Contains(lines[4], `"type":"done"`) || !strings.Contains(lines[4], `"completion_tokens":2`) {
		t.Fatalf("unexpected done frame: %s", lines[4])
	}

	// Verify q8_0 kv_dtype propagation in loaded status
	var outQ8 bytes.Buffer
	_ = NewServerWithEngine(eng).ServeIO(strings.NewReader(`{"cmd":"load","cartridge_path":"qwen2.hpkia","max_seq":32768,"kv_dtype":"q8_0","req_id":"lq8"}`+"\n"), &outQ8)
	if !strings.Contains(outQ8.String(), `"kv_dtype":"q8_0"`) {
		t.Fatalf("expected kv_dtype q8_0 in loaded status, got %s", outQ8.String())
	}

	// Error paths: generate without engine, load failure, generate failure
	var outNoEng bytes.Buffer
	_ = NewServer(&mockGPUBackend{}).ServeIO(strings.NewReader(`{"cmd":"generate","req_id":"x"}`+"\n"), &outNoEng)
	if !strings.Contains(outNoEng.String(), "inference engine not attached") {
		t.Fatalf("expected error without engine, got %s", outNoEng.String())
	}

	eng.failLoad, eng.failGen = true, true
	var outErr bytes.Buffer
	_ = NewServerWithEngine(eng).ServeIO(strings.NewReader(`{"cmd":"load","req_id":"e1"}`+"\n"+`{"cmd":"generate","req_id":"e2"}`+"\n"), &outErr)
	if !strings.Contains(outErr.String(), "mock load failed") || !strings.Contains(outErr.String(), "mock generate failed") {
		t.Fatalf("expected load & generate error frames, got %s", outErr.String())
	}
}
