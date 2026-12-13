// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package runtime

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unsafe"

	"hpkia-v3-driver/native_driver/internal/cuda"
)

type mockCuBLAS struct {
	setStreamCalls int
	gemmCalls      int
	closed         bool
	failGemm       bool
}

func (m *mockCuBLAS) SetStream(stream uintptr) error {
	m.setStreamCalls++
	return nil
}

func (m *mockCuBLAS) GemmRowMajorBF16(
	S, N, K int32,
	dX cuda.DevPtr, ldX int32,
	dW cuda.DevPtr, ldW int32,
	dY cuda.DevPtr, ldY int32,
	outBF16 bool,
) error {
	m.gemmCalls++
	if m.failGemm {
		return errors.New("mock cublasGemmEx error")
	}
	return nil
}

func (m *mockCuBLAS) Close() { m.closed = true }

type mockDriver struct {
	freeMB       int
	totalMB      int
	nextPtr      uint64
	liveAllocs   map[cuda.DevPtr]uint64
	allocCount   int
	failAllocAt  int // >0 fails on Nth Alloc
	misalignNext bool

	mods         map[uintptr]string
	nextMod      uintptr
	nextFn       uintptr
	liveStreams  int
	liveEvents   int
	liveGraphs   int
	liveExecs    int
	graphLaunches int
	kernelLaunches int

	failCapture  bool
	failInst     bool
	failCuBLAS   bool
	cublasInst   *mockCuBLAS

	// Simulated GPU return values for sampleNext
	argmaxSeq   []int32
	argmaxIdx   int
	logitsValue []float32
}

func newMockDriver(freeMB int) *mockDriver {
	return &mockDriver{
		freeMB:     freeMB,
		totalMB:    8151,
		nextPtr:    0x10000,
		liveAllocs: make(map[cuda.DevPtr]uint64),
		mods:       make(map[uintptr]string),
		nextMod:    1,
		nextFn:     100,
	}
}

func (m *mockDriver) DeviceInfo() (string, int, int, error) {
	return "Mock RTX 5060", m.freeMB, m.totalMB, nil
}

func (m *mockDriver) Alloc(nbytes uint64) (cuda.DevPtr, error) {
	m.allocCount++
	if m.failAllocAt > 0 && m.allocCount == m.failAllocAt {
		return 0, errors.New("CUDA_ERROR_OUT_OF_MEMORY")
	}
	var ptr cuda.DevPtr
	if m.misalignNext {
		m.misalignNext = false
		ptr = cuda.DevPtr(m.nextPtr + 8)
		m.nextPtr += ((nbytes + 255) &^ 255) + 256
	} else {
		ptr = cuda.DevPtr(m.nextPtr)
		m.nextPtr += ((nbytes + 255) &^ 255)
		if m.nextPtr == uint64(ptr) {
			m.nextPtr += 256
		}
	}
	m.liveAllocs[ptr] = nbytes
	return ptr, nil
}

func (m *mockDriver) Free(ptr cuda.DevPtr) {
	delete(m.liveAllocs, ptr)
}

func (m *mockDriver) MemcpyHtoD(dst cuda.DevPtr, src []byte) error { return nil }
func (m *mockDriver) MemcpyHtoDAsync(dst cuda.DevPtr, src []byte, stream uintptr) error {
	return nil
}

func (m *mockDriver) MemcpyDtoHAsync(dst []byte, src cuda.DevPtr, stream uintptr) error {
	if len(dst) >= 4 && len(dst) <= 32 && len(dst)%4 == 0 && len(m.argmaxSeq) > 0 && len(m.logitsValue) == 0 {
		for off := 0; off < len(dst); off += 4 {
			id := m.argmaxSeq[m.argmaxIdx%len(m.argmaxSeq)]
			m.argmaxIdx++
			binary.LittleEndian.PutUint32(dst[off:], uint32(id))
		}
		return nil
	}
	if len(dst) >= 4 && len(m.logitsValue) > 0 {
		for i := 0; i < len(m.logitsValue) && (i+1)*4 <= len(dst); i++ {
			binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(m.logitsValue[i]))
		}
	}
	return nil
}

func (m *mockDriver) CompileAndLoadCU(cuSource string, name string) (uintptr, error) {
	id := m.nextMod
	m.nextMod++
	m.mods[id] = name
	return id, nil
}

func (m *mockDriver) UnloadModule(mod uintptr) { delete(m.mods, mod) }

func (m *mockDriver) GetFunction(mod uintptr, name string) (uintptr, error) {
	fn := m.nextFn
	m.nextFn++
	return fn, nil
}

func (m *mockDriver) FuncNumRegs(fn uintptr) (int, error)    { return 48, nil }
func (m *mockDriver) FuncLocalBytes(fn uintptr) (int, error) { return 0, nil }

func (m *mockDriver) LaunchOnStream(
	fn uintptr, stream uintptr,
	gridX, gridY, gridZ uint32,
	blockX, blockY, blockZ uint32,
	smemBytes uint32, params []unsafe.Pointer,
) error {
	m.kernelLaunches++
	return nil
}

func (m *mockDriver) CreateStream() (uintptr, error) {
	m.liveStreams++
	return uintptr(10 + m.liveStreams), nil
}
func (m *mockDriver) DestroyStream(stream uintptr) {
	if stream != 0 {
		m.liveStreams--
	}
}
func (m *mockDriver) StreamSync(stream uintptr) error { return nil }

func (m *mockDriver) CreateEvent() (uintptr, error) {
	m.liveEvents++
	return uintptr(200 + m.liveEvents), nil
}
func (m *mockDriver) DestroyEvent(ev uintptr) {
	if ev != 0 {
		m.liveEvents--
	}
}
func (m *mockDriver) EventRecord(ev, stream uintptr) error     { return nil }
func (m *mockDriver) StreamWaitEvent(stream, ev uintptr) error { return nil }

func (m *mockDriver) BeginCapture(stream uintptr) error {
	if m.failCapture {
		return errors.New("mock BeginCapture failed")
	}
	return nil
}
func (m *mockDriver) EndCapture(stream uintptr) (uintptr, error) {
	m.liveGraphs++
	return uintptr(300 + m.liveGraphs), nil
}
func (m *mockDriver) GraphInstantiate(graph uintptr) (uintptr, error) {
	if m.failInst {
		return 0, errors.New("mock GraphInstantiate failed")
	}
	m.liveExecs++
	return uintptr(400 + m.liveExecs), nil
}
func (m *mockDriver) GraphLaunch(graphExec uintptr, stream uintptr) error {
	m.graphLaunches++
	return nil
}
func (m *mockDriver) GraphExecDestroy(graphExec uintptr) {
	if graphExec != 0 {
		m.liveExecs--
	}
}
func (m *mockDriver) GraphDestroy(graph uintptr) {
	if graph != 0 {
		m.liveGraphs--
	}
}

func (m *mockDriver) NewCuBLASAPI() (CuBLASAPI, error) {
	if m.failCuBLAS {
		return nil, errors.New("cublas64_12.dll unavailable")
	}
	m.cublasInst = &mockCuBLAS{}
	return m.cublasInst, nil
}

// buildSyntheticHPKIA builds a real binary .hpkia cartridge on disk with tiny dimensions (dim=128, ffn=128)
// supporting any combination of arch (qwen2/qwen3/llama), weight kinds, QK-Norm, biases, and tied/untied lm_head.
func buildSyntheticHPKIA(t *testing.T, dir, fname, arch, profile, attnKind, ffnKind, downKind, lmKind string, withBiases, withQKNorm bool) string {
	t.Helper()
	const (
		dim    = 128
		ffn    = 128
		nHeads = 2
		nKV    = 2
		hd     = 64
		vocab  = 8
		blocks = 2
	)
	var payload bytes.Buffer
	var index []IndexEntry
	addBlob := func(name, kind string, rows, cols int, data []byte) {
		off := int64(payload.Len())
		payload.Write(data)
		index = append(index, IndexEntry{Name: name, Kind: kind, Rows: rows, Cols: cols, Off: off, Len: int64(len(data))})
	}
	addLinear := func(base, kind string, rows, cols int) {
		switch kind {
		case "fp8":
			addBlob(base+".w", "fp8", rows, cols, make([]byte, rows*cols))
			addBlob(base+".s", "fp8", 1, 1, make([]byte, 4)) // scalar scale
		case "fp8_row":
			addBlob(base+".w", "fp8", rows, cols, make([]byte, rows*cols))
			addBlob(base+".s", "fp8", rows, 1, make([]byte, rows*4)) // per-row scale
		case "rvq_g4_l2", "rvq_g4_l3":
			st := 2
			if kind == "rvq_g4_l3" {
				st = 3
			}
			for s := 0; s < st; s++ {
				addBlob(base+".i"+string(rune('0'+s)), kind, rows, cols, make([]byte, rows*(cols/4)))
				addBlob(base+".t"+string(rune('0'+s)), kind, 256, 4, make([]byte, 256*8))
			}
			addBlob(base+".rblk", kind, rows, cols/128, make([]byte, rows*(cols/128)*2))
			addBlob(base+".sk", kind, cols, 1, make([]byte, cols*2))
		case "rvq_g8_l2", "rvq_g8_l3", "rvq_g8_l4":
			st := int(kind[len(kind)-1] - '0')
			for s := 0; s < st; s++ {
				addBlob(base+".i"+string(rune('0'+s)), kind, rows, cols, make([]byte, rows*(cols/8)))
				addBlob(base+".tl"+string(rune('0'+s)), kind, 256, 4, make([]byte, 256*8))
				addBlob(base+".th"+string(rune('0'+s)), kind, 256, 4, make([]byte, 256*8))
			}
			addBlob(base+".rblk", kind, rows, cols/128, make([]byte, rows*(cols/128)*2))
			addBlob(base+".sk", kind, cols, 1, make([]byte, cols*2))
		}
	}

	// token_embd.weight in bf16
	addBlob("token_embd.weight", "bf16", vocab, dim, make([]byte, vocab*dim*2))
	addBlob("output_norm.weight", "f32", dim, 1, make([]byte, dim*4))
	if lmKind != "" {
		addLinear("output.weight", lmKind, vocab, dim)
	}
	for b := 0; b < blocks; b++ {
		p := "blk." + string(rune('0'+b))
		addBlob(p+".attn_norm.weight", "f32", dim, 1, make([]byte, dim*4))
		addBlob(p+".ffn_norm.weight", "f32", dim, 1, make([]byte, dim*4))
		if withQKNorm {
			addBlob(p+".attn_q_norm.weight", "f32", hd, 1, make([]byte, hd*4))
			addBlob(p+".attn_k_norm.weight", "f32", hd, 1, make([]byte, hd*4))
		}
		if withBiases {
			addBlob(p+".attn_q.bias", "f32", nHeads*hd, 1, make([]byte, nHeads*hd*4))
			addBlob(p+".attn_k.bias", "f32", nKV*hd, 1, make([]byte, nKV*hd*4))
			addBlob(p+".attn_v.bias", "f32", nKV*hd, 1, make([]byte, nKV*hd*4))
		}
		addLinear(p+".attn_q.weight", attnKind, nHeads*hd, dim)
		addLinear(p+".attn_k.weight", attnKind, nKV*hd, dim)
		addLinear(p+".attn_v.weight", attnKind, nKV*hd, dim)
		addLinear(p+".attn_output.weight", attnKind, dim, nHeads*hd)
		addLinear(p+".ffn_gate.weight", ffnKind, ffn, dim)
		addLinear(p+".ffn_up.weight", ffnKind, ffn, dim)
		addLinear(p+".ffn_down.weight", downKind, dim, ffn)
	}

	hdVal := hd
	eosVal := 7
	hdr := FullHeader{
		Meta: FullMeta{
			FormatVersion: "2.0",
			Arch:          arch,
			Profile:       profile,
			BlockCount:    blocks,
			Dim:           dim,
			FFNDim:        ffn,
			NHeads:        nHeads,
			NKV:           nKV,
			Eps:           1e-6,
			RopeBase:      10000.0,
			HeadDim:       &hdVal,
			EOSTokenID:    &eosVal,
			Tokens:        []string{"<pad>", "hello", "Ġ", "ÃĹ", "world", "STOP", "Ã©", "<|im_end|>"},
			Merges:        nil,
		},
		Index: index,
	}
	rawHdr, err := json.Marshal(hdr)
	if err != nil {
		t.Fatalf("marshal hdr: %v", err)
	}
	var out bytes.Buffer
	out.WriteString("HPKIA")
	var hlen [8]byte
	binary.LittleEndian.PutUint64(hlen[:], uint64(len(rawHdr)))
	out.Write(hlen[:])
	out.Write(rawHdr)
	out.Write(payload.Bytes())

	path := filepath.Join(dir, fname)
	if err := os.WriteFile(path, out.Bytes(), 0644); err != nil {
		t.Fatalf("write hpkia: %v", err)
	}
	return path
}

func v3RepoRoot(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("..", "..", ".."))
	if err != nil {
		t.Fatalf("abs root: %v", err)
	}
	return root
}

func TestDenseEngineCorruptAndMalformedCartridges(t *testing.T) {
	drv := newMockDriver(6000)
	eng, err := NewDenseEngineWithDriver(drv, v3RepoRoot(t))
	if err != nil {
		t.Fatalf("NewDenseEngineWithDriver: %v", err)
	}
	defer eng.Close()

	dir := t.TempDir()
	writeRaw := func(name string, data []byte) string {
		p := filepath.Join(dir, name)
		_ = os.WriteFile(p, data, 0644)
		return p
	}
	writeWithHdr := func(name string, hdrJSON string, payload []byte) string {
		var b bytes.Buffer
		b.WriteString("HPKIA")
		var l [8]byte
		binary.LittleEndian.PutUint64(l[:], uint64(len(hdrJSON)))
		b.Write(l[:])
		b.WriteString(hdrJSON)
		b.Write(payload)
		return writeRaw(name, b.Bytes())
	}

	cases := []struct {
		name    string
		path    string
		wantSub string
	}{
		{"missing_file", filepath.Join(dir, "nope.hpkia"), "open cartridge"},
		{"empty_file", writeRaw("empty.hpkia", nil), "read header prefix"},
		{"bad_magic", writeRaw("badmagic.hpkia", []byte("NOTHP12345678")), "invalid HPKIA magic"},
		{"zero_hlen", writeRaw("zeroh.hpkia", append([]byte("HPKIA"), make([]byte, 8)...)), "invalid header length"},
		{"huge_hlen", func() string {
			buf := append([]byte("HPKIA"), make([]byte, 8)...)
			binary.LittleEndian.PutUint64(buf[5:], 500*1024*1024)
			return writeRaw("hugeh.hpkia", buf)
		}(), "invalid header length"},
		{"truncated_hdr", func() string {
			buf := append([]byte("HPKIA"), make([]byte, 8)...)
			binary.LittleEndian.PutUint64(buf[5:], 100)
			buf = append(buf, []byte(`{"meta":`)...)
			return writeRaw("trunch.hpkia", buf)
		}(), "read header json"},
		{"invalid_json", writeWithHdr("badjson.hpkia", "{broken", nil), "parse header"},
		{"qwen2moe_unsupported", writeWithHdr("moe.hpkia", `{"meta":{"arch":"qwen2moe","block_count":1,"dim":128,"ffn_dim":128,"n_heads":2,"n_kv":2}}`, nil), "qwen2moe"},
		{"invalid_geometry", writeWithHdr("badgeom.hpkia", `{"meta":{"arch":"qwen2","block_count":1,"dim":100,"ffn_dim":128,"n_heads":2,"n_kv":2}}`, nil), "invalid model geometry"},
		{"negative_index_off", writeWithHdr("negoff.hpkia", `{"meta":{"arch":"qwen2","block_count":1,"dim":128,"ffn_dim":128,"n_heads":2,"n_kv":2},"index":[{"name":"token_embd.weight","kind":"bf16","rows":2,"cols":128,"off":-5,"len":10}]}`, nil), "corrupt index entry"},
		{"missing_token_embd", writeWithHdr("noemb.hpkia", `{"meta":{"arch":"qwen2","block_count":1,"dim":128,"ffn_dim":128,"n_heads":2,"n_kv":2},"index":[]}`, nil), "missing tensor"},
		{"truncated_payload", writeWithHdr("truncpay.hpkia", `{"meta":{"arch":"qwen2","block_count":1,"dim":128,"ffn_dim":128,"n_heads":2,"n_kv":2},"index":[{"name":"token_embd.weight","kind":"bf16","rows":2,"cols":128,"off":0,"len":512}]}`, make([]byte, 16)), "read \"token_embd.weight\""},
		{"missing_output_norm", writeWithHdr("nooutnorm.hpkia", `{"meta":{"arch":"qwen2","block_count":1,"dim":128,"ffn_dim":128,"n_heads":2,"n_kv":2},"index":[{"name":"token_embd.weight","kind":"bf16","rows":2,"cols":128,"off":0,"len":512}]}`, make([]byte, 512)), "output_norm.weight"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := eng.Load(tc.path, 0, "")
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("Load(%s) err=%v, want substring %q", tc.name, err, tc.wantSub)
			}
			if eng.IsLoaded() {
				t.Fatalf("engine must not remain loaded after error")
			}
			if len(drv.liveAllocs) != 0 {
				t.Fatalf("VRAM leak after failed Load(%s): %d allocs left", tc.name, len(drv.liveAllocs))
			}
		})
	}

	// GenerateStream before Load must fail cleanly
	if _, err := eng.GenerateStream("hello", 8, 0, 0.95, 0, 1.0, nil, nil); err == nil {
		t.Fatalf("expected error calling GenerateStream when unloaded")
	}
}

func TestDenseEngineAlignment16BAndOOMRollback(t *testing.T) {
	drv := newMockDriver(6000)
	eng, err := NewDenseEngineWithDriver(drv, v3RepoRoot(t))
	if err != nil {
		t.Fatalf("NewDenseEngineWithDriver: %v", err)
	}
	defer eng.Close()

	// Odd sizes must be padded to multiples of 16 bytes
	for _, sz := range []int{0, 1, 5, 15, 17, 1023} {
		p, err := eng.uploadBytes(make([]byte, sz))
		if err != nil {
			t.Fatalf("uploadBytes(%d): %v", sz, err)
		}
		if p&15 != 0 {
			t.Fatalf("ptr 0x%x not 16-byte aligned", p)
		}
		if drv.liveAllocs[p]%16 != 0 {
			t.Fatalf("alloc size %d not 16-byte aligned", drv.liveAllocs[p])
		}
	}
	eng.Unload()
	if len(drv.liveAllocs) != 0 {
		t.Fatalf("expected 0 live allocs after Unload, got %d", len(drv.liveAllocs))
	}

	// Misaligned pointer from driver must be rejected & freed immediately
	drv.misalignNext = true
	if _, err := eng.gpuAlloc(32); err == nil || !strings.Contains(err.Error(), "16-byte aligned") {
		t.Fatalf("expected 16-byte alignment error, got %v", err)
	}
	if len(drv.liveAllocs) != 0 {
		t.Fatalf("misaligned pointer was not freed")
	}

	// Mid-Load OOM must roll back ALL partial GPU allocations cleanly
	cart := buildSyntheticHPKIA(t, t.TempDir(), "oom.hpkia", "qwen2", "p2", "fp8", "rvq_g4_l2", "rvq_g4_l3", "", true, false)
	drv.allocCount = 0
	drv.failAllocAt = 10
	if err := eng.Load(cart, 256, "bf16"); err == nil || !strings.Contains(err.Error(), "OUT_OF_MEMORY") {
		t.Fatalf("expected OOM error, got %v", err)
	}
	if len(drv.liveAllocs) != 0 {
		t.Fatalf("VRAM leak after OOM during Load: %d allocs left", len(drv.liveAllocs))
	}
}

func TestDenseEngineFullLifecycleAllProfilesAndStreaming(t *testing.T) {
	dir := t.TempDir()
	cartP2 := buildSyntheticHPKIA(t, dir, "p2.hpkia", "qwen2", "p2", "fp8", "rvq_g4_l2", "rvq_g4_l3", "", true, false)
	cartP3D := buildSyntheticHPKIA(t, dir, "p3d.hpkia", "qwen3", "p3d_plus", "rvq_g8_l3", "rvq_g8_l2", "rvq_g8_l3", "rvq_g8_l3", false, true)
	cartP3C := buildSyntheticHPKIA(t, dir, "p3c.hpkia", "llama", "p3c", "fp8_row", "rvq_g8_l2", "rvq_g8_l4", "rvq_g8_l4", false, false)

	// 1. High VRAM -> full prefill + CUDAGraph + UTF-8 multi-byte & stop sequence streaming
	drv := newMockDriver(6000)
	drv.argmaxSeq = []int32{1, 2, 3, 6, 5, 4} // "hello", " ", "×", "é", "STOP", "world"
	eng, err := NewDenseEngineWithDriver(drv, v3RepoRoot(t))
	if err != nil {
		t.Fatalf("NewDenseEngineWithDriver: %v", err)
	}
	defer eng.Close()

	if err := eng.Load(cartP2, 0, ""); err != nil {
		t.Fatalf("Load p2: %v", err)
	}
	if !eng.IsLoaded() || eng.Arch() != "qwen2" || eng.Profile() != "p2" || eng.KVFP8() {
		t.Fatalf("unexpected p2 status: loaded=%v arch=%s profile=%s kvFP8=%v", eng.IsLoaded(), eng.Arch(), eng.Profile(), eng.KVFP8())
	}
	if !eng.CUDAGraphActive() || eng.PrefillMode() != "full" || eng.MaxPrefillBatch() != 512 {
		t.Fatalf("expected CUDAGraph + full/512, got graph=%v mode=%s batch=%d", eng.CUDAGraphActive(), eng.PrefillMode(), eng.MaxPrefillBatch())
	}

	var streamed strings.Builder
	stats, err := eng.GenerateStream("hello hello hello hello hello", 16, 0.0, 0.95, 0, 1.0, []string{"STOP"}, func(tok string) error {
		streamed.WriteString(tok)
		return nil
	})
	if err != nil {
		t.Fatalf("GenerateStream p2: %v", err)
	}
	if streamed.String() != "hello ×é" {
		t.Fatalf("streamed text = %q, want %q", streamed.String(), "hello ×é")
	}
	if stats.PromptTokens < 4 || drv.cublasInst.gemmCalls == 0 || drv.graphLaunches == 0 {
		t.Fatalf("expected batched cuBLAS prefill + CUDAGraph decode, got prompt=%d gemms=%d graphs=%d", stats.PromptTokens, drv.cublasInst.gemmCalls, drv.graphLaunches)
	}

	// 2. Qwen3 p3d_plus with sampling (temp > 0, topK, topP, repPen) + CUDAGraph capture failure graceful fallback
	drv.failCapture = true
	drv.logitsValue = []float32{-1.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5, -5.0}
	if err := eng.Load(cartP3D, 512, "fp8"); err != nil {
		t.Fatalf("Load p3d: %v", err)
	}
	if eng.CUDAGraphActive() || !eng.KVFP8() || eng.MaxSeq() != 512 {
		t.Fatalf("expected fallback graph=false, kvFP8=true, maxSeq=512; got %v/%v/%d", eng.CUDAGraphActive(), eng.KVFP8(), eng.MaxSeq())
	}
	if _, err := eng.GenerateStream("hello", 4, 0.7, 0.9, 4, 1.2, nil, nil); err != nil {
		t.Fatalf("GenerateStream sampled p3d: %v", err)
	}

	// 3. Llama p3c with tight VRAM (50 MB free) -> auto KV negotiates q8_0 + lazy cuBLAS skipped -> prefillMode = "token"
	drv.failCapture = false
	drv.freeMB = 50
	drv.argmaxSeq = []int32{1, 7} // "hello", EOS
	if err := eng.Load(cartP3C, 0, ""); err != nil {
		t.Fatalf("Load p3c tight VRAM: %v", err)
	}
	if eng.PrefillMode() != "token" || eng.MaxPrefillBatch() != 0 {
		t.Fatalf("expected token prefill mode on tight VRAM, got %s/%d", eng.PrefillMode(), eng.MaxPrefillBatch())
	}
	if eng.KVDType() != "q8_0" || eng.KVFP8() || len(eng.kScale) != 2 || eng.kScale[0] == 0 || eng.vScale[0] == 0 {
		t.Fatalf("expected auto tight-VRAM KV=q8_0 with allocated scale buffers, got dtype=%s kvFP8=%v kScale=%v vScale=%v",
			eng.KVDType(), eng.KVFP8(), eng.kScale, eng.vScale)
	}
	if _, err := eng.GenerateStream("hello world hello world", 8, 0.0, 0.95, 0, 1.0, nil, nil); err != nil {
		t.Fatalf("GenerateStream p3c token mode: %v", err)
	}

	// 3b. Explicit q8_0 and int8 alias on Qwen2 p2 with batched prefill + CUDAGraph decode
	drv.freeMB = 6000
	drv.argmaxSeq = []int32{1, 7}
	for _, reqDType := range []string{"q8_0", "int8", "q8"} {
		if err := eng.Load(cartP2, 512, reqDType); err != nil {
			t.Fatalf("Load p2 (%s): %v", reqDType, err)
		}
		if eng.KVDType() != "q8_0" || eng.KVFP8() || eng.MaxSeq() != 512 {
			t.Fatalf("Load p2 (%s): got dtype=%s kvFP8=%v maxSeq=%d", reqDType, eng.KVDType(), eng.KVFP8(), eng.MaxSeq())
		}
		if len(eng.kScale) != 2 || eng.kScale[0] == 0 || len(eng.vScale) != 2 || eng.vScale[0] == 0 {
			t.Fatalf("Load p2 (%s): expected non-zero kScale/vScale", reqDType)
		}
		if _, err := eng.GenerateStream("hello hello hello", 4, 0.0, 0.95, 0, 1.0, nil, nil); err != nil {
			t.Fatalf("GenerateStream p2 (%s): %v", reqDType, err)
		}
	}

	// 4. cuBLAS init failure -> graceful rollback to token mode
	drv.freeMB = 6000
	drv.failCuBLAS = true
	if err := eng.Load(cartP3C, 256, "fp8"); err != nil {
		t.Fatalf("Load p3c without cublas: %v", err)
	}
	if eng.PrefillMode() != "token" {
		t.Fatalf("expected fallback to token mode when cublas fails, got %s", eng.PrefillMode())
	}

	eng.Close()
	if len(drv.liveAllocs) != 0 || drv.liveStreams != 0 || drv.liveEvents != 0 || drv.liveGraphs != 0 || drv.liveExecs != 0 || len(drv.mods) != 0 {
		t.Fatalf("resource leak after Close: allocs=%d streams=%d events=%d graphs=%d execs=%d mods=%d",
			len(drv.liveAllocs), drv.liveStreams, drv.liveEvents, drv.liveGraphs, drv.liveExecs, len(drv.mods))
	}
}

func TestDenseEngineAuditFixes_MistralHeadDimNaNSampling(t *testing.T) {
	dir := t.TempDir()
	drv := newMockDriver(6000)
	eng, err := NewDenseEngineWithDriver(drv, v3RepoRoot(t))
	if err != nil {
		t.Fatalf("NewDenseEngineWithDriver: %v", err)
	}
	defer eng.Close()

	// 1. Mistral must enable interleaved RoPE (same as Llama / GGUF standard)
	cartMistral := buildSyntheticHPKIA(t, dir, "mistral.hpkia", "mistral", "p3c", "fp8", "rvq_g8_l2", "rvq_g8_l3", "", false, false)
	if err := eng.Load(cartMistral, 256, "bf16"); err != nil {
		t.Fatalf("Load mistral: %v", err)
	}
	if eng.ropeInterleaved != 1 {
		t.Fatalf("mistral ropeInterleaved = %d, want 1", eng.ropeInterleaved)
	}

	// 2. NaN / +Inf / -Inf logits must be sanitized in temp > 0 sampling (never bias to token 0)
	drv.logitsValue = []float32{
		float32(math.NaN()),
		float32(math.Inf(1)),
		float32(math.Inf(-1)),
		10.0, // only strong valid finite token
		-50.0,
		-50.0,
		-50.0,
		-50.0,
	}
	for i := 0; i < 16; i++ {
		tok, err := eng.sampleNext(0.7, 0.95, 4, 1.0, nil)
		if err != nil {
			t.Fatalf("sampleNext with NaN/Inf logits failed: %v", err)
		}
		if tok != 3 {
			t.Fatalf("sampleNext with NaN/Inf logits returned tok=%d, want 3", tok)
		}
	}

	// 3. head_dim = 256 must be rejected cleanly before GPU kernel launch
	badPath := filepath.Join(dir, "bad_hd256.hpkia")
	hd256 := 256
	eosVal := 7
	embData := make([]byte, 8*256*2)
	badHdr := FullHeader{
		Meta: FullMeta{
			FormatVersion: "2.0", Arch: "qwen2", Profile: "p2",
			BlockCount: 1, Dim: 256, FFNDim: 256, NHeads: 1, NKV: 1,
			Eps: 1e-6, RopeBase: 10000.0, HeadDim: &hd256, EOSTokenID: &eosVal,
			Tokens: []string{"<pad>", "hello", "Ġ", "ÃĹ", "world", "STOP", "Ã©", "<|im_end|>"},
		},
		Index: []IndexEntry{
			{Name: "token_embd.weight", Kind: "bf16", Rows: 8, Cols: 256, Off: 0, Len: int64(len(embData))},
		},
	}
	rawHdr, _ := json.Marshal(badHdr)
	var buf bytes.Buffer
	buf.WriteString("HPKIA")
	var hlen [8]byte
	binary.LittleEndian.PutUint64(hlen[:], uint64(len(rawHdr)))
	buf.Write(hlen[:])
	buf.Write(rawHdr)
	buf.Write(embData)
	_ = os.WriteFile(badPath, buf.Bytes(), 0644)

	if err := eng.Load(badPath, 256, "bf16"); err == nil || !strings.Contains(err.Error(), "unsupported head_dim") {
		t.Fatalf("expected unsupported head_dim error for head_dim=256, got %v", err)
	}

	// 4. Embedded .cu/.cuh fallback must work when v3Root has no kernel files on disk
	engEmbed, err := NewDenseEngineWithDriver(drv, t.TempDir())
	if err != nil {
		t.Fatalf("NewDenseEngineWithDriver embedded fallback failed: %v", err)
	}
	engEmbed.Close()
}
