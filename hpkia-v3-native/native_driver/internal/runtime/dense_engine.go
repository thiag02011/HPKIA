// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package runtime

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unicode/utf8"
	"unsafe"

	hpkia "hpkia-v3-driver"
	"hpkia-v3-driver/native_driver/internal/bpe"
	"hpkia-v3-driver/native_driver/internal/cuda"
	"hpkia-v3-driver/native_driver/internal/embd"
)

type FullMeta struct {
	FormatVersion string   `json:"format_version"`
	Arch          string   `json:"arch"`
	Profile       string   `json:"profile"`
	BlockCount    int      `json:"block_count"`
	Dim           int      `json:"dim"`
	FFNDim        int      `json:"ffn_dim"`
	NHeads        int      `json:"n_heads"`
	NKV           int      `json:"n_kv"`
	Eps           float64  `json:"eps"`
	RopeBase      float64  `json:"rope_base"`
	KDSteps       int      `json:"kd_steps"`
	HeadDim       *int     `json:"head_dim"`
	EOSTokenID    *int     `json:"eos_token_id"`
	Tokens        []string `json:"tokens"`
	Merges        []string `json:"merges"`
}

type IndexEntry struct {
	Name string `json:"name"`
	Kind string `json:"kind"`
	Rows int    `json:"rows"`
	Cols int    `json:"cols"`
	Off  int64  `json:"off"`
	Len  int64  `json:"len"`
}

type FullHeader struct {
	Meta  FullMeta     `json:"meta"`
	Index []IndexEntry `json:"index"`
}

type linWeight struct {
	Kind          string // "fp8", "rvq_g4_l2", "rvq_g4_l3", "rvq_g8_l2", "rvq_g8_l3", "rvq_g8_l4"
	Rows          int
	Cols          int
	Stages        int
	ScaleIsScalar int32
	WFP8          cuda.DevPtr
	SFP8          cuda.DevPtr
	Idx           [4]cuda.DevPtr
	TL            [4]cuda.DevPtr
	TH            [4]cuda.DevPtr
	Rblk          cuda.DevPtr
	Sk            cuda.DevPtr
}

type layerWeights struct {
	AttnNorm cuda.DevPtr
	FFNNorm  cuda.DevPtr
	QNorm    cuda.DevPtr
	KNorm    cuda.DevPtr
	BQ       cuda.DevPtr
	BK       cuda.DevPtr
	BV       cuda.DevPtr
	Q        *linWeight
	K        *linWeight
	V        *linWeight
	O        *linWeight
	Gate     *linWeight
	Up       *linWeight
	Down     *linWeight
}

type Kernels struct {
	mods                []uintptr
	fnFusedRMSFWHT      uintptr
	fnFusedAddRMSFWHT   uintptr
	fnFusedAddRMS       uintptr
	fnFusedSiLUMulFWHT  uintptr
	fnRMSNorm           uintptr
	fnFWHTOnly          uintptr
	fnRVQG8L3           uintptr
	fnRVQG8L2           uintptr
	fnRVQG8L4           uintptr
	fnRVQG4             uintptr
	fnFP8GEMV           uintptr
	fnFP8GEMMSmall      uintptr
	fnRVQG4GEMMSmall    uintptr
	fnRVQG8GEMMSmall    uintptr
	fnFP8LMHeadIndexed  uintptr
	fnQKVRoPEKV         uintptr
	fnGQADecode         uintptr
	fnAddRes            uintptr
	fnSiLUMul           uintptr
	fnArgmax            uintptr
	fnDequantRVQG8      uintptr
	fnDequantRVQG4      uintptr
	fnDequantFP8        uintptr
	fnFusedRMSFWHTBatch uintptr
	fnRMSNormBatch      uintptr
	fnQKVRoPEKVBatch    uintptr
	fnCausalGQAPrefill  uintptr
}

type GenStats struct {
	PromptTokens     int
	CompletionTokens int
	PrefillNS        int64
	EvalNS           int64
	DraftTokens      int
	AcceptedTokens   int
}

type DenseEngine struct {
	drv           DriverAPI
	cublas        CuBLASAPI
	decodeStream  uintptr
	dequantStream uintptr
	evDequantDone [2]uintptr
	evGemmDone    [2]uintptr
	dbBusy        [2]bool
	dbCursor      int
	kernels       Kernels

	loaded          bool
	cartPath        string
	meta            FullMeta
	tok             *bpe.Tokenizer
	eosIDs          map[int32]bool
	emb             embd.Table
	vocabSize       int
	headDim         int
	qDim            int
	maxSeq          int
	kvMode          int32 // 0=bf16, 1=fp8, 2=q8_0
	attnNeedsFWHT   bool
	ropeInterleaved int32

	// CUDAGraph state for M=1 decode
	decodeGraph     uintptr
	decodeGraphExec uintptr
	cudaGraphActive bool
	smallGraphS     int
	smallGraph      uintptr
	smallGraphExec  uintptr

	// Batched Prefill (cuBLAS Tensor Core + optional 2-stream double-buffering) state
	prefillMode      string // "full", "chunk1024_db", "chunk512_db", "chunk512", "token"
	prefillChunkRows int
	maxPrefillS      int
	doubleBuf        bool

	allAllocs  []cuda.DevPtr
	layers     []layerWeights
	outputNorm cuda.DevPtr
	lmHead     *linWeight

	kCache   []cuda.DevPtr
	vCache   []cuda.DevPtr
	kScale   []cuda.DevPtr
	vScale   []cuda.DevPtr
	dRopeCos cuda.DevPtr
	dRopeSin cuda.DevPtr

	// Reusable M=1 activation buffers
	dPos    cuda.DevPtr
	dXIn    cuda.DevPtr
	dHNorm  cuda.DevPtr
	dXRotD  cuda.DevPtr
	dXRotQ  cuda.DevPtr
	dXRotF  cuda.DevPtr
	dQB     cuda.DevPtr
	dKB     cuda.DevPtr
	dVB     cuda.DevPtr
	dQBF16  cuda.DevPtr
	dAOBF16 cuda.DevPtr
	dOB     cuda.DevPtr
	dGB     cuda.DevPtr
	dUB     cuda.DevPtr
	dFFNMid cuda.DevPtr
	dDB     cuda.DevPtr
	dLogits      cuda.DevPtr
	dArgmax      cuda.DevPtr
	dLogitsBatch cuda.DevPtr
	dArgmaxBatch cuda.DevPtr

	// Reusable batched prefill buffers (allocated adaptively based on free VRAM)
	dWScratch    [2]cuda.DevPtr
	dXBatch      cuda.DevPtr
	dXRotBatch   cuda.DevPtr
	dQBatch      cuda.DevPtr
	dKBatch      cuda.DevPtr
	dVBatch      cuda.DevPtr
	dQBF16Batch  cuda.DevPtr
	dAOBF16Batch cuda.DevPtr
	dGBatch      cuda.DevPtr // also reused for dOBatch & dDBatch
	dUBatch      cuda.DevPtr
	dFFNMidBatch cuda.DevPtr

	posBuf        [4]byte
	hostRowF32    []float32
	hostRowBF16   []byte
	hostBatchBF16 []byte
	hostLogits    []byte
	repSeenStamp  []uint32
	repStamp      uint32
	sampleCands   []sampleCand

	activeVocabBase   int
	activeVocabCap    int
	activeVocabActual int
	activeIDs         []int32
	activeIDBytes     []byte
	dActiveIDs        cuda.DevPtr
}

type sampleCand struct {
	id int32
	v  float64
	p  float64
}

func inlineCU(rootDir, cuRel string) (string, error) {
	var compat []byte
	var err error
	if rootDir != "" {
		compat, err = os.ReadFile(filepath.Join(rootDir, "include", "hpkia", "compat_gpu.cuh"))
	}
	if rootDir == "" || err != nil {
		compat, err = hpkia.EmbeddedKernels.ReadFile("include/hpkia/compat_gpu.cuh")
		if err != nil {
			return "", err
		}
	}
	var cu []byte
	if rootDir != "" {
		cu, err = os.ReadFile(filepath.Join(rootDir, cuRel))
	}
	if rootDir == "" || err != nil {
		cu, err = hpkia.EmbeddedKernels.ReadFile(filepath.ToSlash(cuRel))
		if err != nil {
			return "", err
		}
	}
	prelude := "typedef signed char int8_t;\ntypedef unsigned char uint8_t;\ntypedef unsigned short uint16_t;\ntypedef unsigned int uint32_t;\ntypedef int int32_t;\ntypedef unsigned long long uint64_t;\ntypedef unsigned long long size_t;\n"
	cClean := prelude + strings.ReplaceAll(string(compat), "#include <stdint.h>", "")
	return strings.ReplaceAll(string(cu), `#include "hpkia/compat_gpu.cuh"`, cClean), nil
}

func NewDenseEngine(drv *cuda.NativeDriver, v3Root string) (*DenseEngine, error) {
	return NewDenseEngineWithDriver(nativeDriverAdapter{drv}, v3Root)
}

func NewDenseEngineWithDriver(drv DriverAPI, v3Root string) (*DenseEngine, error) {
	e := &DenseEngine{drv: drv, prefillMode: "token"}
	loadMod := func(rel string) (uintptr, error) {
		src, err := inlineCU(v3Root, rel)
		if err != nil {
			return 0, err
		}
		mod, err := drv.CompileAndLoadCU(src, filepath.Base(rel))
		if err != nil {
			return 0, err
		}
		e.kernels.mods = append(e.kernels.mods, mod)
		return mod, nil
	}

	mFWHT, err := loadMod(filepath.Join("src", "kernels", "fwht128_rmsnorm.cu"))
	if err != nil {
		e.Close()
		return nil, err
	}
	mRVQ, err := loadMod(filepath.Join("src", "kernels", "rvq_gemv_24bit.cu"))
	if err != nil {
		e.Close()
		return nil, err
	}
	mExtra, err := loadMod(filepath.Join("src", "kernels", "rvq_extra_gemv.cu"))
	if err != nil {
		e.Close()
		return nil, err
	}
	mOps, err := loadMod(filepath.Join("src", "kernels", "transformer_ops.cu"))
	if err != nil {
		e.Close()
		return nil, err
	}
	mPrefill, err := loadMod(filepath.Join("src", "kernels", "prefill_ops.cu"))
	if err != nil {
		e.Close()
		return nil, err
	}

	mustFn := func(mod uintptr, name string) uintptr {
		if err != nil {
			return 0
		}
		var fn uintptr
		fn, err = drv.GetFunction(mod, name)
		return fn
	}
	e.kernels.fnFusedRMSFWHT = mustFn(mFWHT, "hpkia_v3_fused_rmsnorm_fwht128")
	e.kernels.fnFusedAddRMSFWHT = mustFn(mFWHT, "hpkia_v3_fused_add_rmsnorm_fwht128")
	e.kernels.fnFusedAddRMS = mustFn(mFWHT, "hpkia_v3_fused_add_rmsnorm")
	e.kernels.fnFusedSiLUMulFWHT = mustFn(mFWHT, "hpkia_v3_fused_silu_mul_fwht128")
	e.kernels.fnRVQG8L3 = mustFn(mRVQ, "hpkia_v3_rvq_g8_l3_24bit_gemv")
	e.kernels.fnRVQG8L2 = mustFn(mRVQ, "hpkia_v3_rvq_g8_l2_16bit_gemv")
	e.kernels.fnRVQG8L4 = mustFn(mExtra, "hpkia_v3_rvq_g8_l4_gemv")
	e.kernels.fnRVQG4 = mustFn(mExtra, "hpkia_v3_rvq_g4_gemv")
	e.kernels.fnFP8GEMV = mustFn(mExtra, "hpkia_v3_fp8_gemv")
	e.kernels.fnFP8GEMMSmall = mustFn(mExtra, "hpkia_v3_fp8_gemm_small")
	e.kernels.fnRVQG4GEMMSmall = mustFn(mExtra, "hpkia_v3_rvq_g4_gemm_small")
	e.kernels.fnRVQG8GEMMSmall = mustFn(mExtra, "hpkia_v3_rvq_g8_gemm_small")
	e.kernels.fnFP8LMHeadIndexed = mustFn(mExtra, "hpkia_v3_fp8_lmhead_indexed")
	e.kernels.fnRMSNorm = mustFn(mOps, "hpkia_v3_rmsnorm")
	e.kernels.fnFWHTOnly = mustFn(mOps, "hpkia_v3_fwht128_only")
	e.kernels.fnQKVRoPEKV = mustFn(mOps, "hpkia_v3_qkv_rope_kv_write")
	e.kernels.fnGQADecode = mustFn(mOps, "hpkia_v3_gqa_decode_fast")
	e.kernels.fnAddRes = mustFn(mOps, "hpkia_v3_add_residual_bf16")
	e.kernels.fnSiLUMul = mustFn(mOps, "hpkia_v3_silu_mul_bf16")
	e.kernels.fnArgmax = mustFn(mOps, "hpkia_v3_argmax_f32")
	e.kernels.fnDequantRVQG8 = mustFn(mPrefill, "hpkia_v3_dequant_rvq_g8_bf16")
	e.kernels.fnDequantRVQG4 = mustFn(mPrefill, "hpkia_v3_dequant_rvq_g4_bf16")
	e.kernels.fnDequantFP8 = mustFn(mPrefill, "hpkia_v3_dequant_fp8_bf16")
	e.kernels.fnFusedRMSFWHTBatch = mustFn(mPrefill, "hpkia_v3_fused_rmsnorm_fwht128_batch")
	e.kernels.fnRMSNormBatch = mustFn(mPrefill, "hpkia_v3_rmsnorm_batch")
	e.kernels.fnQKVRoPEKVBatch = mustFn(mPrefill, "hpkia_v3_qkv_rope_kv_write_batch")
	e.kernels.fnCausalGQAPrefill = mustFn(mPrefill, "hpkia_v3_causal_gqa_prefill")
	if err != nil {
		e.Close()
		return nil, err
	}

	if st, sErr := drv.CreateStream(); sErr == nil {
		e.decodeStream = st
	}
	if st, sErr := drv.CreateStream(); sErr == nil {
		e.dequantStream = st
	}
	for i := 0; i < 2; i++ {
		if ev, eErr := drv.CreateEvent(); eErr == nil {
			e.evDequantDone[i] = ev
		}
		if ev, eErr := drv.CreateEvent(); eErr == nil {
			e.evGemmDone[i] = ev
		}
	}
	return e, nil
}

// KernelAuditStats holds per-thread register count and local-memory spill bytes.
type KernelAuditStats struct {
	Regs       int
	LocalBytes int
}

// KernelRegReport returns per-thread register counts and local-memory spill for all GEMV/fused kernels.
func (e *DenseEngine) KernelRegReport() map[string]KernelAuditStats {
	named := map[string]uintptr{
		"rvq_g8_l3":       e.kernels.fnRVQG8L3,
		"rvq_g8_l2":       e.kernels.fnRVQG8L2,
		"rvq_g8_l4":       e.kernels.fnRVQG8L4,
		"rvq_g4":          e.kernels.fnRVQG4,
		"fp8_gemv":        e.kernels.fnFP8GEMV,
		"add_rms_fwht":    e.kernels.fnFusedAddRMSFWHT,
		"silu_mul_fwht":   e.kernels.fnFusedSiLUMulFWHT,
		"gqa_decode_fast": e.kernels.fnGQADecode,
	}
	out := make(map[string]KernelAuditStats, len(named))
	for k, fn := range named {
		if r, err := e.drv.FuncNumRegs(fn); err == nil {
			lb, _ := e.drv.FuncLocalBytes(fn)
			out[k] = KernelAuditStats{Regs: r, LocalBytes: lb}
		}
	}
	return out
}

// gpuAlloc enforces strict 16-byte size rounding and base-pointer alignment for uint4 vector loads.
func (e *DenseEngine) gpuAlloc(nbytes uint64) (cuda.DevPtr, error) {
	aligned := (nbytes + 15) &^ 15
	if aligned == 0 {
		aligned = 16
	}
	p, err := e.drv.Alloc(aligned)
	if err != nil {
		return 0, err
	}
	if p&15 != 0 {
		e.drv.Free(p)
		return 0, fmt.Errorf("CUDA allocation 0x%x is not 16-byte aligned", p)
	}
	e.allAllocs = append(e.allAllocs, p)
	return p, nil
}

func (e *DenseEngine) uploadBytes(raw []byte) (cuda.DevPtr, error) {
	alignedLen := (len(raw) + 15) &^ 15
	if alignedLen == 0 {
		alignedLen = 16
	}
	p, err := e.gpuAlloc(uint64(alignedLen))
	if err != nil {
		return 0, err
	}
	if len(raw) == alignedLen {
		if err := e.drv.MemcpyHtoD(p, raw); err != nil {
			return 0, err
		}
		return p, nil
	}
	padded := make([]byte, alignedLen)
	copy(padded, raw)
	if err := e.drv.MemcpyHtoD(p, padded); err != nil {
		return 0, err
	}
	return p, nil
}

func (e *DenseEngine) destroyGraph() {
	if e.decodeGraphExec != 0 {
		e.drv.GraphExecDestroy(e.decodeGraphExec)
		e.decodeGraphExec = 0
	}
	if e.decodeGraph != 0 {
		e.drv.GraphDestroy(e.decodeGraph)
		e.decodeGraph = 0
	}
	if e.smallGraphExec != 0 {
		e.drv.GraphExecDestroy(e.smallGraphExec)
		e.smallGraphExec = 0
	}
	if e.smallGraph != 0 {
		e.drv.GraphDestroy(e.smallGraph)
		e.smallGraph = 0
	}
	e.smallGraphS = 0
	e.cudaGraphActive = false
}

func (e *DenseEngine) Unload() {
	if e.decodeStream != 0 {
		_ = e.drv.StreamSync(e.decodeStream)
	}
	if e.dequantStream != 0 {
		_ = e.drv.StreamSync(e.dequantStream)
	}
	e.destroyGraph()
	if e.cublas != nil {
		e.cublas.Close()
		e.cublas = nil
	}
	for _, p := range e.allAllocs {
		e.drv.Free(p)
	}
	e.allAllocs = nil
	e.layers = nil
	e.kCache = nil
	e.vCache = nil
	e.kScale = nil
	e.vScale = nil
	e.dRopeCos = 0
	e.dRopeSin = 0
	e.dActiveIDs = 0
	e.dLogitsBatch = 0
	e.dArgmaxBatch = 0
	e.activeVocabBase, e.activeVocabCap, e.activeVocabActual = 0, 0, 0
	e.activeIDs, e.activeIDBytes = nil, nil
	e.lmHead = nil
	e.emb = embd.Table{}
	e.loaded = false
	e.cartPath = ""
	e.prefillMode = "token"
	e.prefillChunkRows = 0
	e.maxPrefillS = 0
	e.doubleBuf = false
	e.dWScratch = [2]cuda.DevPtr{}
	e.dbBusy = [2]bool{}
	e.dbCursor = 0
	e.hostBatchBF16 = nil
}

func (e *DenseEngine) Close() {
	e.Unload()
	for i := 0; i < 2; i++ {
		if e.evDequantDone[i] != 0 {
			e.drv.DestroyEvent(e.evDequantDone[i])
			e.evDequantDone[i] = 0
		}
		if e.evGemmDone[i] != 0 {
			e.drv.DestroyEvent(e.evGemmDone[i])
			e.evGemmDone[i] = 0
		}
	}
	if e.dequantStream != 0 {
		e.drv.DestroyStream(e.dequantStream)
		e.dequantStream = 0
	}
	if e.decodeStream != 0 {
		e.drv.DestroyStream(e.decodeStream)
		e.decodeStream = 0
	}
	for _, m := range e.kernels.mods {
		e.drv.UnloadModule(m)
	}
	e.kernels.mods = nil
}

const (
	kvModeBF16 int32 = 0
	kvModeFP8  int32 = 1
	kvModeQ8_0 int32 = 2
)

func (e *DenseEngine) IsLoaded() bool  { return e.loaded }
func (e *DenseEngine) CartPath() string { return e.cartPath }
func (e *DenseEngine) Arch() string    { return e.meta.Arch }
func (e *DenseEngine) Profile() string { return e.meta.Profile }
func (e *DenseEngine) MaxSeq() int     { return e.maxSeq }
func (e *DenseEngine) KVFP8() bool     { return e.kvMode == kvModeFP8 }
func (e *DenseEngine) KVDType() string {
	switch e.kvMode {
	case kvModeFP8:
		return "fp8"
	case kvModeQ8_0:
		return "q8_0"
	default:
		return "bf16"
	}
}
func (e *DenseEngine) PrefillMode() string   { return e.prefillMode }
func (e *DenseEngine) CUDAGraphActive() bool { return e.cudaGraphActive }
func (e *DenseEngine) MaxPrefillBatch() int  { return e.maxPrefillS }
func (e *DenseEngine) FreeVRAMMB() int {
	_, freeMB, _, _ := e.drv.DeviceInfo()
	return freeMB
}

func (e *DenseEngine) Load(path string, maxSeqReq int, kvDTypeReq string) (retErr error) {
	e.Unload()
	defer func() {
		if retErr != nil {
			e.Unload()
		}
	}()

	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open cartridge: %w", err)
	}
	defer f.Close()

	var prefix [13]byte
	if _, err := io.ReadFull(f, prefix[:]); err != nil {
		return fmt.Errorf("read header prefix: %w", err)
	}
	if !bytes.Equal(prefix[:5], []byte("HPKIA")) {
		return fmt.Errorf("invalid HPKIA magic")
	}
	hlen := binary.LittleEndian.Uint64(prefix[5:13])
	if hlen == 0 || hlen > 256*1024*1024 {
		return fmt.Errorf("invalid header length: %d", hlen)
	}
	rawHdr := make([]byte, hlen)
	if _, err := io.ReadFull(f, rawHdr); err != nil {
		return fmt.Errorf("read header json: %w", err)
	}
	var hdr FullHeader
	if err := json.Unmarshal(rawHdr, &hdr); err != nil {
		return fmt.Errorf("parse header: %w", err)
	}
	if hdr.Meta.Arch == "qwen2moe" {
		return fmt.Errorf("qwen2moe is not yet wired in DenseEngine")
	}
	if hdr.Meta.BlockCount <= 0 || hdr.Meta.Dim <= 0 || hdr.Meta.Dim%128 != 0 ||
		hdr.Meta.FFNDim <= 0 || hdr.Meta.FFNDim%128 != 0 ||
		hdr.Meta.NHeads <= 0 || hdr.Meta.NKV <= 0 || hdr.Meta.NHeads%hdr.Meta.NKV != 0 {
		return fmt.Errorf("invalid model geometry in header: blocks=%d dim=%d ffn=%d heads=%d kv=%d",
			hdr.Meta.BlockCount, hdr.Meta.Dim, hdr.Meta.FFNDim, hdr.Meta.NHeads, hdr.Meta.NKV)
	}
	hdrHeadDim := hdr.Meta.Dim / hdr.Meta.NHeads
	if hdr.Meta.HeadDim != nil && *hdr.Meta.HeadDim > 0 {
		hdrHeadDim = *hdr.Meta.HeadDim
	}
	if hdrHeadDim != 64 && hdrHeadDim != 128 {
		return fmt.Errorf("unsupported head_dim=%d (native GQA kernels support 64 or 128)", hdrHeadDim)
	}
	payloadOff := int64(13) + int64(hlen)
	idxMap := make(map[string]IndexEntry, len(hdr.Index))
	for _, entry := range hdr.Index {
		if entry.Off < 0 || entry.Len < 0 {
			return fmt.Errorf("corrupt index entry %q: off=%d len=%d", entry.Name, entry.Off, entry.Len)
		}
		idxMap[entry.Name] = entry
	}

	readBlob := func(name string) ([]byte, IndexEntry, error) {
		ent, ok := idxMap[name]
		if !ok {
			return nil, IndexEntry{}, fmt.Errorf("missing tensor %q", name)
		}
		buf := make([]byte, ent.Len)
		if _, err := f.ReadAt(buf, payloadOff+ent.Off); err != nil {
			return nil, ent, fmt.Errorf("read %q: %w", name, err)
		}
		return buf, ent, nil
	}

	// 1. Keep raw token_embd.weight in CPU RAM for fast single-row dequant (<5 us)
	embRaw, embEnt, err := readBlob("token_embd.weight")
	if err != nil {
		return err
	}
	e.emb = embd.Table{Kind: embEnt.Kind, Rows: embEnt.Rows, Cols: embEnt.Cols, Raw: embRaw}
	e.vocabSize = embEnt.Rows

	// 2. Upload all norms, biases, and quantized linear weights directly to VRAM (16-byte aligned!)
	norms := make(map[string]cuda.DevPtr)
	objs := make(map[string]*linWeight)
	seen := make(map[string]bool)

	for _, ent := range hdr.Index {
		if ent.Name == "token_embd.weight" {
			continue
		}
		if ent.Kind == "f32" {
			raw, _, err := readBlob(ent.Name)
			if err != nil {
				return err
			}
			p, err := e.uploadBytes(raw)
			if err != nil {
				return err
			}
			norms[ent.Name] = p
			continue
		}

		dot := strings.LastIndex(ent.Name, ".")
		if dot <= 0 {
			continue
		}
		base := ent.Name[:dot]
		if seen[base] {
			continue
		}
		seen[base] = true

		switch ent.Kind {
		case "fp8":
			wRaw, wEnt, err := readBlob(base + ".w")
			if err != nil {
				return err
			}
			sRaw, _, err := readBlob(base + ".s")
			if err != nil {
				return err
			}
			wp, err := e.uploadBytes(wRaw)
			if err != nil {
				return err
			}
			sp, err := e.uploadBytes(sRaw)
			if err != nil {
				return err
			}
			isScalar := int32(0)
			if len(sRaw) == 4 {
				isScalar = 1
			}
			objs[base] = &linWeight{Kind: "fp8", Rows: wEnt.Rows, Cols: wEnt.Cols, ScaleIsScalar: isScalar, WFP8: wp, SFP8: sp}

		case "rvq_g4_l2", "rvq_g4_l3":
			st := 2
			if ent.Kind == "rvq_g4_l3" {
				st = 3
			}
			lw := &linWeight{Kind: ent.Kind, Rows: ent.Rows, Cols: ent.Cols, Stages: st}
			for s := 0; s < st; s++ {
				ir, _, err := readBlob(fmt.Sprintf("%s.i%d", base, s))
				if err != nil {
					return err
				}
				tr, _, err := readBlob(fmt.Sprintf("%s.t%d", base, s))
				if err != nil {
					return err
				}
				if lw.Idx[s], err = e.uploadBytes(ir); err != nil {
					return err
				}
				if lw.TL[s], err = e.uploadBytes(tr); err != nil {
					return err
				}
			}
			rbr, _, err := readBlob(base + ".rblk")
			if err != nil {
				return err
			}
			skr, _, err := readBlob(base + ".sk")
			if err != nil {
				return err
			}
			if lw.Rblk, err = e.uploadBytes(rbr); err != nil {
				return err
			}
			if lw.Sk, err = e.uploadBytes(skr); err != nil {
				return err
			}
			objs[base] = lw

		case "rvq_g8_l2", "rvq_g8_l3", "rvq_g8_l4":
			st := int(ent.Kind[len(ent.Kind)-1] - '0')
			lw := &linWeight{Kind: ent.Kind, Rows: ent.Rows, Cols: ent.Cols, Stages: st}
			for s := 0; s < st; s++ {
				ir, _, err := readBlob(fmt.Sprintf("%s.i%d", base, s))
				if err != nil {
					return err
				}
				tlr, _, err := readBlob(fmt.Sprintf("%s.tl%d", base, s))
				if err != nil {
					return err
				}
				thr, _, err := readBlob(fmt.Sprintf("%s.th%d", base, s))
				if err != nil {
					return err
				}
				if lw.Idx[s], err = e.uploadBytes(ir); err != nil {
					return err
				}
				if lw.TL[s], err = e.uploadBytes(tlr); err != nil {
					return err
				}
				if lw.TH[s], err = e.uploadBytes(thr); err != nil {
					return err
				}
			}
			rbr, _, err := readBlob(base + ".rblk")
			if err != nil {
				return err
			}
			skr, _, err := readBlob(base + ".sk")
			if err != nil {
				return err
			}
			if lw.Rblk, err = e.uploadBytes(rbr); err != nil {
				return err
			}
			if lw.Sk, err = e.uploadBytes(skr); err != nil {
				return err
			}
			objs[base] = lw
		}
	}

	// 3. Tied lm_head fallback when output.weight is omitted
	if lm, ok := objs["output.weight"]; ok {
		e.lmHead = lm
	} else {
		wFP8, sFP8, err := e.emb.QuantizeToFP8()
		if err != nil {
			return fmt.Errorf("quantize tied lm_head: %w", err)
		}
		wp, err := e.uploadBytes(wFP8)
		if err != nil {
			return err
		}
		sp, err := e.uploadBytes(sFP8)
		if err != nil {
			return err
		}
		e.lmHead = &linWeight{Kind: "fp8", Rows: e.emb.Rows, Cols: e.emb.Cols, ScaleIsScalar: 0, WFP8: wp, SFP8: sp}
	}

	e.meta = hdr.Meta
	e.outputNorm = norms["output_norm.weight"]
	if e.outputNorm == 0 {
		return fmt.Errorf("missing tensor \"output_norm.weight\"")
	}
	q0 := objs["blk.0.attn_q.weight"]
	if q0 == nil {
		return fmt.Errorf("missing tensor \"blk.0.attn_q.weight\"")
	}
	if e.meta.HeadDim != nil && *e.meta.HeadDim > 0 {
		e.headDim = *e.meta.HeadDim
	} else {
		e.headDim = q0.Rows / e.meta.NHeads
	}
	if e.headDim != 64 && e.headDim != 128 {
		return fmt.Errorf("unsupported head_dim %d (supported: 64 or 128)", e.headDim)
	}
	e.qDim = e.meta.NHeads * e.headDim
	e.attnNeedsFWHT = q0.Kind != "fp8"
	if e.meta.Arch == "llama" || e.meta.Arch == "mistral" {
		e.ropeInterleaved = 1
	} else {
		e.ropeInterleaved = 0
	}

	e.layers = make([]layerWeights, e.meta.BlockCount)
	maxLinRows := 0
	maxLinCols := 0
	trackShape := func(w *linWeight) {
		if w == nil {
			return
		}
		if w.Rows > maxLinRows {
			maxLinRows = w.Rows
		}
		if w.Cols > maxLinCols {
			maxLinCols = w.Cols
		}
	}
	for i := 0; i < e.meta.BlockCount; i++ {
		p := fmt.Sprintf("blk.%d", i)
		lw := layerWeights{
			AttnNorm: norms[p+".attn_norm.weight"],
			FFNNorm:  norms[p+".ffn_norm.weight"],
			QNorm:    norms[p+".attn_q_norm.weight"],
			KNorm:    norms[p+".attn_k_norm.weight"],
			BQ:       norms[p+".attn_q.bias"],
			BK:       norms[p+".attn_k.bias"],
			BV:       norms[p+".attn_v.bias"],
			Q:        objs[p+".attn_q.weight"],
			K:        objs[p+".attn_k.weight"],
			V:        objs[p+".attn_v.weight"],
			O:        objs[p+".attn_output.weight"],
			Gate:     objs[p+".ffn_gate.weight"],
			Up:       objs[p+".ffn_up.weight"],
			Down:     objs[p+".ffn_down.weight"],
		}
		if lw.AttnNorm == 0 || lw.FFNNorm == 0 || lw.Q == nil || lw.K == nil || lw.V == nil || lw.O == nil || lw.Gate == nil || lw.Up == nil || lw.Down == nil {
			return fmt.Errorf("incomplete weights in layer %s", p)
		}
		e.layers[i] = lw
		trackShape(lw.Q)
		trackShape(lw.K)
		trackShape(lw.V)
		trackShape(lw.O)
		trackShape(lw.Gate)
		trackShape(lw.Up)
		trackShape(lw.Down)
	}

	// 4. Negotiate KV dtype & max_seq using REAL post-weight VRAM (now with 414-839 MB extra headroom!)
	_, freeAfterMB, _, _ := e.drv.DeviceInfo()
	kvReq := strings.ToLower(strings.TrimSpace(kvDTypeReq))
	switch kvReq {
	case "fp8":
		e.kvMode = kvModeFP8
	case "q8_0", "q8", "int8":
		e.kvMode = kvModeQ8_0
	case "bf16":
		e.kvMode = kvModeBF16
	default:
		seqChk := maxSeqReq
		if seqChk <= 0 {
			seqChk = 8192
		}
		kvBF16MB := (2 * e.meta.BlockCount * e.meta.NKV * e.headDim * 2 * seqChk) / (1024 * 1024)
		if freeAfterMB >= 2000 && (freeAfterMB-kvBF16MB-350) >= 400 {
			e.kvMode = kvModeBF16
		} else {
			// Use Q8_0 (INT8 + per-head/per-token FP32 scale) by default when VRAM is tight
			// so models without QK-Norm (e.g. Qwen2.5) never suffer FP8 E4M3 outlier saturation.
			e.kvMode = kvModeQ8_0
		}
	}

	bytesPerElem := 2
	scaleBytesPerTok := 0
	if e.kvMode == kvModeFP8 {
		bytesPerElem = 1
	} else if e.kvMode == kvModeQ8_0 {
		bytesPerElem = 1
		scaleBytesPerTok = 2 * e.meta.BlockCount * e.meta.NKV * 4
	}
	if maxSeqReq > 0 {
		e.maxSeq = maxSeqReq
	} else {
		kvBytesPerTok := 2*e.meta.BlockCount*e.meta.NKV*e.headDim*bytesPerElem + scaleBytesPerTok
		availBytes := int64(freeAfterMB-350) * 1024 * 1024
		if availBytes < 0 {
			availBytes = 0
		}
		maxPoss := int(availBytes / int64(kvBytesPerTok))
		e.maxSeq = 256
		for _, cand := range []int{8192, 4096, 2048, 1024, 512, 256} {
			if maxPoss >= cand {
				e.maxSeq = cand
				break
			}
		}
	}

	// 5. Allocate per-layer KV-Cache (+ FP32 scale buffers for Q8_0) + precomputed RoPE cos/sin LUT
	layerKVBytes := uint64(e.meta.NKV) * uint64(e.maxSeq) * uint64(e.headDim) * uint64(bytesPerElem)
	layerScaleBytes := uint64(e.meta.NKV) * uint64(e.maxSeq) * 4
	e.kCache = make([]cuda.DevPtr, e.meta.BlockCount)
	e.vCache = make([]cuda.DevPtr, e.meta.BlockCount)
	e.kScale = make([]cuda.DevPtr, e.meta.BlockCount)
	e.vScale = make([]cuda.DevPtr, e.meta.BlockCount)
	for i := 0; i < e.meta.BlockCount; i++ {
		if e.kCache[i], err = e.gpuAlloc(layerKVBytes); err != nil {
			return err
		}
		if e.vCache[i], err = e.gpuAlloc(layerKVBytes); err != nil {
			return err
		}
		if e.kvMode == kvModeQ8_0 {
			if e.kScale[i], err = e.gpuAlloc(layerScaleBytes); err != nil {
				return err
			}
			if e.vScale[i], err = e.gpuAlloc(layerScaleBytes); err != nil {
				return err
			}
		}
	}

	// Precompute RoPE [maxSeq, headDim/2] cos/sin LUT once on load (zero powf/cosf/sinf on GPU!)
	halfHD := e.headDim / 2
	ropeElems := e.maxSeq * halfHD
	cosBytes := make([]byte, ropeElems*4)
	sinBytes := make([]byte, ropeElems*4)
	freqs := make([]float64, halfHD)
	for k := 0; k < halfHD; k++ {
		freqs[k] = 1.0 / math.Pow(e.meta.RopeBase, float64(2*k)/float64(e.headDim))
	}
	for pos := 0; pos < e.maxSeq; pos++ {
		pf := float64(pos)
		rowOff := pos * halfHD
		for k := 0; k < halfHD; k++ {
			ang := pf * freqs[k]
			binary.LittleEndian.PutUint32(cosBytes[(rowOff+k)*4:], math.Float32bits(float32(math.Cos(ang))))
			binary.LittleEndian.PutUint32(sinBytes[(rowOff+k)*4:], math.Float32bits(float32(math.Sin(ang))))
		}
	}
	if e.dRopeCos, err = e.uploadBytes(cosBytes); err != nil {
		return err
	}
	if e.dRopeSin, err = e.uploadBytes(sinBytes); err != nil {
		return err
	}

	alloc := func(nbytes uint64) cuda.DevPtr {
		if err != nil {
			return 0
		}
		var p cuda.DevPtr
		p, err = e.gpuAlloc(nbytes)
		return p
	}
	e.dPos = alloc(4)
	e.dXIn = alloc(uint64(e.meta.Dim) * 2)
	e.dHNorm = alloc(uint64(e.meta.Dim) * 2)
	e.dXRotD = alloc(uint64(e.meta.Dim) * 2)
	e.dXRotQ = alloc(uint64(e.qDim) * 2)
	e.dXRotF = alloc(uint64(e.meta.FFNDim) * 2)
	e.dQB = alloc(uint64(e.qDim) * 4)
	e.dKB = alloc(uint64(e.meta.NKV*e.headDim) * 4)
	e.dVB = alloc(uint64(e.meta.NKV*e.headDim) * 4)
	e.dQBF16 = alloc(uint64(e.qDim) * 2)
	e.dAOBF16 = alloc(uint64(e.qDim) * 2)
	e.dOB = alloc(uint64(e.meta.Dim) * 4)
	e.dGB = alloc(uint64(e.meta.FFNDim) * 4)
	e.dUB = alloc(uint64(e.meta.FFNDim) * 4)
	e.dFFNMid = alloc(uint64(e.meta.FFNDim) * 2)
	e.dDB = alloc(uint64(e.meta.Dim) * 4)
	e.dLogits = alloc(uint64(e.vocabSize) * 4)
	e.dArgmax = alloc(4)
	if err != nil {
		return err
	}

	e.hostRowF32 = make([]float32, e.meta.Dim)
	e.hostRowBF16 = make([]byte, e.meta.Dim*2)
	e.hostLogits = make([]byte, e.vocabSize*4)

	// 6. Capture M=1 Decode CUDAGraph (with fused AddRes+RMS+FWHT & SiLU+FWHT!)
	if e.decodeStream != 0 {
		e.captureDecodeGraph()
	}

	// 7. Adaptive Batched Prefill workspace via lazy cublas64_12.dll (Full vs Double-Buffered Chunk1024/512)
	e.setupBatchedPrefill(maxLinRows, maxLinCols)

	e.tok = bpe.New(hdr.Meta.Tokens, hdr.Meta.Merges)
	extraEOS := -1
	if hdr.Meta.EOSTokenID != nil {
		extraEOS = *hdr.Meta.EOSTokenID
	}
	e.eosIDs = e.tok.EOSIDs(extraEOS)
	e.cartPath = path
	e.loaded = true
	return nil
}

func (e *DenseEngine) captureDecodeGraph() {
	var zeroPos [4]byte
	_ = e.drv.MemcpyHtoDAsync(e.dPos, zeroPos[:], e.decodeStream)
	_ = e.drv.MemcpyHtoDAsync(e.dXIn, e.hostRowBF16, e.decodeStream)
	if err := e.forwardDeviceOnStream(e.decodeStream, true, true); err != nil {
		return
	}
	if err := e.drv.StreamSync(e.decodeStream); err != nil {
		return
	}

	if err := e.drv.BeginCapture(e.decodeStream); err != nil {
		return
	}
	if err := e.forwardDeviceOnStream(e.decodeStream, true, true); err != nil {
		_, _ = e.drv.EndCapture(e.decodeStream)
		return
	}
	g, err := e.drv.EndCapture(e.decodeStream)
	if err != nil {
		return
	}
	exec, err := e.drv.GraphInstantiate(g)
	if err != nil {
		e.drv.GraphDestroy(g)
		return
	}
	e.decodeGraph = g
	e.decodeGraphExec = exec
	e.cudaGraphActive = true
}

func (e *DenseEngine) setupBatchedPrefill(maxLinRows, maxLinCols int) {
	if maxLinRows == 0 || maxLinCols == 0 {
		e.prefillMode = "token"
		return
	}

	_, freeMB, _, _ := e.drv.DeviceInfo()
	kvDim := e.meta.NKV * e.headDim
	maxDimQF := e.meta.Dim
	if e.qDim > maxDimQF {
		maxDimQF = e.qDim
	}
	if e.meta.FFNDim > maxDimQF {
		maxDimQF = e.meta.FFNDim
	}
	maxFfnDim := e.meta.FFNDim
	if e.meta.Dim > maxFfnDim {
		maxFfnDim = e.meta.Dim
	}

	actBytesPerTok := uint64(e.meta.Dim*2 + maxDimQF*2 + e.qDim*4 + kvDim*4 + kvDim*4 + e.qDim*2 + e.qDim*2 + maxFfnDim*4 + e.meta.FFNDim*4 + e.meta.FFNDim*2)
	fullWBytes := uint64(maxLinRows) * uint64(maxLinCols) * 2
	mkChunk := func(rows int) (int, uint64) {
		if maxLinRows < rows {
			rows = maxLinRows
		}
		return rows, uint64(rows) * uint64(maxLinCols) * 2
	}
	c2048, w2048 := mkChunk(2048)
	c1024, w1024 := mkChunk(1024)
	c512, w512 := mkChunk(512)

	type plan struct {
		mode      string
		chunkRows int
		wBytes    uint64
		doubleBuf bool
		maxS      int
		minFreeMB int
	}
	// Prefer full when abundant headroom, else chunk2048 (saturates Blackwell Tensor Cores better than smaller chunks!)
	plans := []plan{
		{"full", 0, fullWBytes, false, 512, 260},
		{"full", 0, fullWBytes, false, 256, 240},
		{"chunk2048", c2048, w2048, false, 512, 220},
		{"chunk1024", c1024, w1024, false, 512, 220},
		{"chunk512", c512, w512, false, 512, 220},
		{"chunk2048", c2048, w2048, false, 256, 200},
		{"chunk1024", c1024, w1024, false, 256, 200},
		{"chunk512", c512, w512, false, 256, 200},
		{"chunk512", c512, w512, false, 128, 200},
		{"chunk512", c512, w512, false, 64, 200},
	}

	var chosen *plan
	for i := range plans {
		p := &plans[i]
		scratchTotal := p.wBytes
		if p.doubleBuf {
			scratchTotal *= 2
		}
		needMB := int((scratchTotal + uint64(p.maxS)*actBytesPerTok + 1024*1024 - 1) / (1024 * 1024))
		if freeMB-needMB >= p.minFreeMB {
			chosen = p
			break
		}
	}
	if chosen == nil {
		e.prefillMode = "token"
		return
	}

	S := uint64(chosen.maxS)
	startAllocIdx := len(e.allAllocs)
	var err error
	alloc := func(nbytes uint64) cuda.DevPtr {
		if err != nil {
			return 0
		}
		var p cuda.DevPtr
		p, err = e.gpuAlloc(nbytes)
		return p
	}

	e.dWScratch[0] = alloc(chosen.wBytes)
	if chosen.doubleBuf {
		e.dWScratch[1] = alloc(chosen.wBytes)
	}
	e.dXBatch = alloc(S * uint64(e.meta.Dim) * 2)
	e.dXRotBatch = alloc(S * uint64(maxDimQF) * 2)
	e.dQBatch = alloc(S * uint64(e.qDim) * 4)
	e.dKBatch = alloc(S * uint64(kvDim) * 4)
	e.dVBatch = alloc(S * uint64(kvDim) * 4)
	e.dQBF16Batch = alloc(S * uint64(e.qDim) * 2)
	e.dAOBF16Batch = alloc(S * uint64(e.qDim) * 2)
	e.dGBatch = alloc(S * uint64(maxFfnDim) * 4)
	e.dUBatch = alloc(S * uint64(e.meta.FFNDim) * 4)
	e.dFFNMidBatch = alloc(S * uint64(e.meta.FFNDim) * 2)

	var cb CuBLASAPI
	if err == nil {
		cb, err = e.drv.NewCuBLASAPI()
	}
	if err == nil && e.decodeStream != 0 {
		err = cb.SetStream(e.decodeStream)
	}

	if err != nil {
		if cb != nil {
			cb.Close()
		}
		for i := startAllocIdx; i < len(e.allAllocs); i++ {
			e.drv.Free(e.allAllocs[i])
		}
		e.allAllocs = e.allAllocs[:startAllocIdx]
		e.dWScratch = [2]cuda.DevPtr{}
		e.prefillMode = "token"
		e.maxPrefillS = 0
		e.doubleBuf = false
		return
	}

	e.cublas = cb
	e.prefillMode = chosen.mode
	e.prefillChunkRows = chosen.chunkRows
	e.maxPrefillS = chosen.maxS
	e.doubleBuf = chosen.doubleBuf
	e.hostBatchBF16 = make([]byte, chosen.maxS*e.meta.Dim*2)
}

func (e *DenseEngine) runLinOnStream(stream uintptr, w *linWeight, xBF16 cuda.DevPtr, xrBF16 cuda.DevPtr, outF32 cuda.DevPtr) error {
	N := int32(w.Rows)
	K := int32(w.Cols)
	// All Round-2 GEMVs run 4 rows/warp * 4 warps/block = 16 rows/block (blockDim.x=128)
	gridX := uint32((w.Rows + 15) / 16)

	switch w.Kind {
	case "fp8":
		sc := w.ScaleIsScalar
		return e.drv.LaunchOnStream(e.kernels.fnFP8GEMV, stream, gridX, 1, 1, 128, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&w.WFP8), unsafe.Pointer(&w.SFP8), unsafe.Pointer(&xBF16), unsafe.Pointer(&outF32),
			unsafe.Pointer(&N), unsafe.Pointer(&K), unsafe.Pointer(&sc),
		})
	case "rvq_g8_l3":
		return e.drv.LaunchOnStream(e.kernels.fnRVQG8L3, stream, gridX, 1, 1, 128, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&w.Idx[0]), unsafe.Pointer(&w.Idx[1]), unsafe.Pointer(&w.Idx[2]),
			unsafe.Pointer(&w.TL[0]), unsafe.Pointer(&w.TH[0]),
			unsafe.Pointer(&w.TL[1]), unsafe.Pointer(&w.TH[1]),
			unsafe.Pointer(&w.TL[2]), unsafe.Pointer(&w.TH[2]),
			unsafe.Pointer(&w.Rblk), unsafe.Pointer(&xrBF16), unsafe.Pointer(&w.Sk), unsafe.Pointer(&outF32),
			unsafe.Pointer(&N), unsafe.Pointer(&K),
		})
	case "rvq_g8_l2":
		return e.drv.LaunchOnStream(e.kernels.fnRVQG8L2, stream, gridX, 1, 1, 128, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&w.Idx[0]), unsafe.Pointer(&w.Idx[1]),
			unsafe.Pointer(&w.TL[0]), unsafe.Pointer(&w.TH[0]),
			unsafe.Pointer(&w.TL[1]), unsafe.Pointer(&w.TH[1]),
			unsafe.Pointer(&w.Rblk), unsafe.Pointer(&xrBF16), unsafe.Pointer(&w.Sk), unsafe.Pointer(&outF32),
			unsafe.Pointer(&N), unsafe.Pointer(&K),
		})
	case "rvq_g8_l4":
		return e.drv.LaunchOnStream(e.kernels.fnRVQG8L4, stream, gridX, 1, 1, 128, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&w.Idx[0]), unsafe.Pointer(&w.Idx[1]), unsafe.Pointer(&w.Idx[2]), unsafe.Pointer(&w.Idx[3]),
			unsafe.Pointer(&w.TL[0]), unsafe.Pointer(&w.TH[0]),
			unsafe.Pointer(&w.TL[1]), unsafe.Pointer(&w.TH[1]),
			unsafe.Pointer(&w.TL[2]), unsafe.Pointer(&w.TH[2]),
			unsafe.Pointer(&w.TL[3]), unsafe.Pointer(&w.TH[3]),
			unsafe.Pointer(&w.Rblk), unsafe.Pointer(&xrBF16), unsafe.Pointer(&w.Sk), unsafe.Pointer(&outF32),
			unsafe.Pointer(&N), unsafe.Pointer(&K),
		})
	case "rvq_g4_l2", "rvq_g4_l3":
		st := int32(w.Stages)
		return e.drv.LaunchOnStream(e.kernels.fnRVQG4, stream, gridX, 1, 1, 128, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&w.Idx[0]), unsafe.Pointer(&w.Idx[1]), unsafe.Pointer(&w.Idx[2]),
			unsafe.Pointer(&w.TL[0]), unsafe.Pointer(&w.TL[1]), unsafe.Pointer(&w.TL[2]),
			unsafe.Pointer(&w.Rblk), unsafe.Pointer(&xrBF16), unsafe.Pointer(&w.Sk), unsafe.Pointer(&outF32),
			unsafe.Pointer(&N), unsafe.Pointer(&K), unsafe.Pointer(&st),
		})
	default:
		return fmt.Errorf("unsupported weight kind %q", w.Kind)
	}
}

func (e *DenseEngine) launchDequantChunk(stream uintptr, w *linWeight, dst cuda.DevPtr, rowStart, chunkRows int) error {
	K := int32(w.Cols)
	rs32 := int32(rowStart)
	cr32 := int32(chunkRows)
	switch w.Kind {
	case "fp8":
		sc := w.ScaleIsScalar
		total := uint64(chunkRows) * uint64(w.Cols>>2)
		gridX := uint32((total + 255) / 256)
		return e.drv.LaunchOnStream(e.kernels.fnDequantFP8, stream, gridX, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&w.WFP8), unsafe.Pointer(&w.SFP8), unsafe.Pointer(&dst),
			unsafe.Pointer(&rs32), unsafe.Pointer(&cr32), unsafe.Pointer(&K), unsafe.Pointer(&sc),
		})
	case "rvq_g4_l2", "rvq_g4_l3":
		st := int32(w.Stages)
		total := uint64(chunkRows) * uint64(w.Cols>>2)
		gridX := uint32((total + 255) / 256)
		return e.drv.LaunchOnStream(e.kernels.fnDequantRVQG4, stream, gridX, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&w.Idx[0]), unsafe.Pointer(&w.Idx[1]), unsafe.Pointer(&w.Idx[2]),
			unsafe.Pointer(&w.TL[0]), unsafe.Pointer(&w.TL[1]), unsafe.Pointer(&w.TL[2]),
			unsafe.Pointer(&w.Rblk), unsafe.Pointer(&w.Sk), unsafe.Pointer(&dst),
			unsafe.Pointer(&rs32), unsafe.Pointer(&cr32), unsafe.Pointer(&K), unsafe.Pointer(&st),
		})
	case "rvq_g8_l2", "rvq_g8_l3", "rvq_g8_l4":
		st := int32(w.Stages)
		total := uint64(chunkRows) * uint64(w.Cols>>3)
		gridX := uint32((total + 255) / 256)
		return e.drv.LaunchOnStream(e.kernels.fnDequantRVQG8, stream, gridX, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&w.Idx[0]), unsafe.Pointer(&w.Idx[1]), unsafe.Pointer(&w.Idx[2]), unsafe.Pointer(&w.Idx[3]),
			unsafe.Pointer(&w.TL[0]), unsafe.Pointer(&w.TH[0]),
			unsafe.Pointer(&w.TL[1]), unsafe.Pointer(&w.TH[1]),
			unsafe.Pointer(&w.TL[2]), unsafe.Pointer(&w.TH[2]),
			unsafe.Pointer(&w.TL[3]), unsafe.Pointer(&w.TH[3]),
			unsafe.Pointer(&w.Rblk), unsafe.Pointer(&w.Sk), unsafe.Pointer(&dst),
			unsafe.Pointer(&rs32), unsafe.Pointer(&cr32), unsafe.Pointer(&K), unsafe.Pointer(&st),
		})
	default:
		return fmt.Errorf("unsupported prefill weight kind %q", w.Kind)
	}
}

// ActiveLMHeadVocab returns the active LM-head vocabulary size (base count when dynamic,
// or full vocabSize when dynamic LM-head is disabled).
func (e *DenseEngine) ActiveLMHeadVocab() int {
	if e.activeVocabBase > 0 {
		return e.activeVocabBase
	}
	return e.vocabSize
}

// SetLMHeadVocab configures an optional dynamic FP8 LM-head vocabulary.
// spec <= 0 disables dynamic filtering (full vocabulary).
// 0 < spec < 1.0 is interpreted as a fraction of vocabSize (e.g., 0.10 = 10%, clamped to >= 1000).
// spec >= 1.0 is an exact base token count in [1000, vocabSize].
func (e *DenseEngine) SetLMHeadVocab(spec float64) (int, error) {
	if !e.loaded {
		return 0, fmt.Errorf("no cartridge loaded")
	}
	if spec <= 0 {
		if e.activeVocabBase != 0 {
			e.activeVocabBase, e.activeVocabCap, e.activeVocabActual = 0, 0, 0
			e.destroyGraph()
			e.captureDecodeGraph()
		}
		return e.vocabSize, nil
	}

	var base int
	if spec < 1.0 {
		base = int(math.Round(spec * float64(e.vocabSize)))
		if base < 1000 && e.vocabSize >= 1000 {
			base = 1000
		}
		if base < 1 {
			base = 1
		}
	} else {
		base = int(math.Round(spec))
		if base < 1000 && e.vocabSize >= 1000 {
			return 0, fmt.Errorf("lmhead_vocab must be >= 1000 or a percentage in (0, 1), got %g", spec)
		}
	}

	if base >= e.vocabSize || e.lmHead == nil || e.lmHead.Kind != "fp8" {
		if e.activeVocabBase != 0 {
			e.activeVocabBase, e.activeVocabCap, e.activeVocabActual = 0, 0, 0
			e.destroyGraph()
			e.captureDecodeGraph()
		}
		return e.vocabSize, nil
	}

	capM := base + 1024
	if capM > e.vocabSize {
		capM = e.vocabSize
	}
	if e.dActiveIDs == 0 {
		p, err := e.drv.Alloc(uint64(e.vocabSize) * 4)
		if err != nil {
			return 0, err
		}
		e.allAllocs = append(e.allAllocs, p)
		e.dActiveIDs = p
	}
	e.activeVocabBase = base
	e.activeVocabCap = capM
	e.activeIDs = make([]int32, capM)
	e.activeIDBytes = make([]byte, capM*4)
	if err := e.prepareDynamicLMHead(nil); err != nil {
		return 0, err
	}
	if e.decodeStream != 0 {
		_ = e.drv.StreamSync(e.decodeStream)
	}
	e.destroyGraph()
	e.captureDecodeGraph()
	return base, nil
}

// prepareDynamicLMHead refreshes the active ID table with the base top-N vocabulary,
// all EOS IDs, and every unique token ID appearing in promptIDs (up to activeVocabCap).
func (e *DenseEngine) prepareDynamicLMHead(promptIDs []int32) error {
	if e.activeVocabBase <= 0 || e.dActiveIDs == 0 {
		return nil
	}
	n := 0
	for id := 0; id < e.activeVocabBase && n < e.activeVocabCap; id++ {
		e.activeIDs[n] = int32(id)
		n++
	}
	inExtra := make(map[int32]bool, len(e.eosIDs)+len(promptIDs))
	addExtra := func(id int32) {
		if id < 0 || int(id) >= e.vocabSize || int(id) < e.activeVocabBase || inExtra[id] || n >= e.activeVocabCap {
			return
		}
		inExtra[id] = true
		e.activeIDs[n] = id
		n++
	}
	for id := range e.eosIDs {
		addExtra(id)
	}
	for _, id := range promptIDs {
		addExtra(id)
	}
	e.activeVocabActual = n
	padID := int32(0)
	if n > 0 {
		padID = e.activeIDs[0]
	}
	for i := n; i < e.activeVocabCap; i++ {
		e.activeIDs[i] = padID
	}
	for i := 0; i < e.activeVocabCap; i++ {
		binary.LittleEndian.PutUint32(e.activeIDBytes[i*4:], uint32(e.activeIDs[i]))
	}
	return e.drv.MemcpyHtoDAsync(e.dActiveIDs, e.activeIDBytes, e.decodeStream)
}

func (e *DenseEngine) runLMHeadOnStream(stream uintptr, xBF16 cuda.DevPtr, xrBF16 cuda.DevPtr, runArgmax bool) error {
	if e.activeVocabBase > 0 && e.lmHead.Kind == "fp8" && e.dActiveIDs != 0 {
		m32 := int32(e.activeVocabCap)
		k32 := int32(e.lmHead.Cols)
		sc := e.lmHead.ScaleIsScalar
		gridX := uint32((e.activeVocabCap + 15) / 16)
		if err := e.drv.LaunchOnStream(e.kernels.fnFP8LMHeadIndexed, stream, gridX, 1, 1, 128, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.lmHead.WFP8), unsafe.Pointer(&e.lmHead.SFP8), unsafe.Pointer(&xBF16),
			unsafe.Pointer(&e.dActiveIDs), unsafe.Pointer(&e.dLogits),
			unsafe.Pointer(&m32), unsafe.Pointer(&k32), unsafe.Pointer(&sc),
		}); err != nil {
			return err
		}
		if runArgmax {
			return e.drv.LaunchOnStream(e.kernels.fnArgmax, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dLogits), unsafe.Pointer(&e.dArgmax), unsafe.Pointer(&m32),
			})
		}
		return nil
	}
	if err := e.runLinOnStream(stream, e.lmHead, xBF16, xrBF16, e.dLogits); err != nil {
		return err
	}
	if runArgmax {
		vSize := int32(e.vocabSize)
		return e.drv.LaunchOnStream(e.kernels.fnArgmax, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.dLogits), unsafe.Pointer(&e.dArgmax), unsafe.Pointer(&vSize),
		})
	}
	return nil
}

func (e *DenseEngine) prefillLinOnStream(stream uintptr, w *linWeight, S int, xBF16 cuda.DevPtr, xrBF16 cuda.DevPtr, outF32 cuda.DevPtr, useFusedSmall bool) error {
	N := int32(w.Rows)
	K := int32(w.Cols)
	if useFusedSmall && S >= 2 && S <= 8 {
		s32 := int32(S)
		gridX := uint32((w.Rows + 3) / 4)
		switch w.Kind {
		case "fp8":
			sc := w.ScaleIsScalar
			return e.drv.LaunchOnStream(e.kernels.fnFP8GEMMSmall, stream, gridX, 1, 1, 128, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&w.WFP8), unsafe.Pointer(&w.SFP8), unsafe.Pointer(&xBF16), unsafe.Pointer(&outF32),
				unsafe.Pointer(&N), unsafe.Pointer(&K), unsafe.Pointer(&s32), unsafe.Pointer(&sc),
			})
		case "rvq_g4_l2", "rvq_g4_l3":
			st := int32(w.Stages)
			return e.drv.LaunchOnStream(e.kernels.fnRVQG4GEMMSmall, stream, gridX, 1, 1, 128, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&w.Idx[0]), unsafe.Pointer(&w.Idx[1]), unsafe.Pointer(&w.Idx[2]),
				unsafe.Pointer(&w.TL[0]), unsafe.Pointer(&w.TL[1]), unsafe.Pointer(&w.TL[2]),
				unsafe.Pointer(&w.Rblk), unsafe.Pointer(&xrBF16), unsafe.Pointer(&w.Sk), unsafe.Pointer(&outF32),
				unsafe.Pointer(&N), unsafe.Pointer(&K), unsafe.Pointer(&s32), unsafe.Pointer(&st),
			})
		case "rvq_g8_l2", "rvq_g8_l3", "rvq_g8_l4":
			st := int32(w.Stages)
			return e.drv.LaunchOnStream(e.kernels.fnRVQG8GEMMSmall, stream, gridX, 1, 1, 128, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&w.Idx[0]), unsafe.Pointer(&w.Idx[1]), unsafe.Pointer(&w.Idx[2]), unsafe.Pointer(&w.Idx[3]),
				unsafe.Pointer(&w.TL[0]), unsafe.Pointer(&w.TH[0]),
				unsafe.Pointer(&w.TL[1]), unsafe.Pointer(&w.TH[1]),
				unsafe.Pointer(&w.TL[2]), unsafe.Pointer(&w.TH[2]),
				unsafe.Pointer(&w.TL[3]), unsafe.Pointer(&w.TH[3]),
				unsafe.Pointer(&w.Rblk), unsafe.Pointer(&xrBF16), unsafe.Pointer(&w.Sk), unsafe.Pointer(&outF32),
				unsafe.Pointer(&N), unsafe.Pointer(&K), unsafe.Pointer(&s32), unsafe.Pointer(&st),
			})
		}
	}
	step := w.Rows
	if e.prefillChunkRows > 0 && e.prefillChunkRows < step {
		step = e.prefillChunkRows
	}
	inX := xrBF16
	if w.Kind == "fp8" {
		inX = xBF16
	}

	useDB := e.doubleBuf && e.dequantStream != 0
	for rowStart := 0; rowStart < w.Rows; rowStart += step {
		chunkRows := step
		if rowStart+chunkRows > w.Rows {
			chunkRows = w.Rows - rowStart
		}
		cr32 := int32(chunkRows)
		dstSub := outF32 + cuda.DevPtr(uint64(rowStart)*4)

		if useDB {
			buf := e.dbCursor & 1
			e.dbCursor++
			if e.dbBusy[buf] {
				if err := e.drv.StreamWaitEvent(e.dequantStream, e.evGemmDone[buf]); err != nil {
					return err
				}
			}
			if err := e.launchDequantChunk(e.dequantStream, w, e.dWScratch[buf], rowStart, chunkRows); err != nil {
				return err
			}
			if err := e.drv.EventRecord(e.evDequantDone[buf], e.dequantStream); err != nil {
				return err
			}
			if err := e.drv.StreamWaitEvent(stream, e.evDequantDone[buf]); err != nil {
				return err
			}
			if err := e.cublas.GemmRowMajorBF16(int32(S), cr32, K, inX, K, e.dWScratch[buf], K, dstSub, N, false); err != nil {
				return err
			}
			if err := e.drv.EventRecord(e.evGemmDone[buf], stream); err != nil {
				return err
			}
			e.dbBusy[buf] = true
		} else {
			if err := e.launchDequantChunk(stream, w, e.dWScratch[0], rowStart, chunkRows); err != nil {
				return err
			}
			if err := e.cublas.GemmRowMajorBF16(int32(S), cr32, K, inX, K, e.dWScratch[0], K, dstSub, N, false); err != nil {
				return err
			}
		}
	}
	return nil
}

func (e *DenseEngine) computeHeadOnStream(stream uintptr, xPtr cuda.DevPtr, runArgmax bool) error {
	dim32 := int32(e.meta.Dim)
	eps32 := float32(e.meta.Eps)
	if e.lmHead.Kind != "fp8" {
		if err := e.drv.LaunchOnStream(e.kernels.fnFusedRMSFWHT, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&xPtr), unsafe.Pointer(&e.outputNorm), unsafe.Pointer(&e.dXRotD),
			unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
		}); err != nil {
			return err
		}
		return e.runLMHeadOnStream(stream, e.dXRotD, e.dXRotD, runArgmax)
	}
	if err := e.drv.LaunchOnStream(e.kernels.fnRMSNorm, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
		unsafe.Pointer(&xPtr), unsafe.Pointer(&e.outputNorm), unsafe.Pointer(&e.dHNorm),
		unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
	}); err != nil {
		return err
	}
	return e.runLMHeadOnStream(stream, e.dHNorm, e.dXRotD, runArgmax)
}

// forwardDeviceOnStream executes all transformer layers (+ optional head & argmax) reading `e.dXIn` and `e.dPos`.
// Uses fused AddRes+RMS+FWHT and SiLU*Mul+FWHT128 (eliminating 120 kernel launches/token on 14B) + precomputed RoPE LUT.
func (e *DenseEngine) forwardDeviceOnStream(stream uintptr, needLogits bool, runArgmax bool) error {
	dim32 := int32(e.meta.Dim)
	qDim32 := int32(e.qDim)
	ffn32 := int32(e.meta.FFNDim)
	eps32 := float32(e.meta.Eps)
	maxSeq32 := int32(e.maxSeq)
	nHeads32 := int32(e.meta.NHeads)
	nKV32 := int32(e.meta.NKV)
	hd32 := int32(e.headDim)
	kvModeInt := e.kvMode
	smScale := float32(1.0 / math.Sqrt(float64(e.headDim)))
	qkvBlocks := uint32(e.meta.NHeads + 2*e.meta.NKV)
	dimGrid := uint32((e.meta.Dim + 255) / 256)
	ffnGrid := uint32((e.meta.FFNDim + 255) / 256)
	fwhtQGrid := uint32(((e.qDim / 128) + 7) / 8)
	fwhtFGrid := uint32(((e.meta.FFNDim / 128) + 7) / 8)

	// Layer 0 entry norm (subsequent layers fuse AddRes(dDB) + AttnNorm!)
	var hPtr cuda.DevPtr
	if e.attnNeedsFWHT {
		if err := e.drv.LaunchOnStream(e.kernels.fnFusedRMSFWHT, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.dXIn), unsafe.Pointer(&e.layers[0].AttnNorm), unsafe.Pointer(&e.dXRotD),
			unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
		}); err != nil {
			return err
		}
		hPtr = e.dXRotD
	} else {
		if err := e.drv.LaunchOnStream(e.kernels.fnRMSNorm, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.dXIn), unsafe.Pointer(&e.layers[0].AttnNorm), unsafe.Pointer(&e.dHNorm),
			unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
		}); err != nil {
			return err
		}
		hPtr = e.dHNorm
	}

	for i := 0; i < e.meta.BlockCount; i++ {
		lw := &e.layers[i]

		if err := e.runLinOnStream(stream, lw.Q, hPtr, e.dXRotD, e.dQB); err != nil {
			return err
		}
		if err := e.runLinOnStream(stream, lw.K, hPtr, e.dXRotD, e.dKB); err != nil {
			return err
		}
		if err := e.runLinOnStream(stream, lw.V, hPtr, e.dXRotD, e.dVB); err != nil {
			return err
		}

		kc := e.kCache[i]
		vc := e.vCache[i]
		ks := e.kScale[i]
		vs := e.vScale[i]
		if err := e.drv.LaunchOnStream(e.kernels.fnQKVRoPEKV, stream, qkvBlocks, 1, 1, uint32(e.headDim), 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.dQB), unsafe.Pointer(&e.dKB), unsafe.Pointer(&e.dVB),
			unsafe.Pointer(&lw.BQ), unsafe.Pointer(&lw.BK), unsafe.Pointer(&lw.BV),
			unsafe.Pointer(&lw.QNorm), unsafe.Pointer(&lw.KNorm),
			unsafe.Pointer(&e.dQBF16), unsafe.Pointer(&kc), unsafe.Pointer(&vc),
			unsafe.Pointer(&ks), unsafe.Pointer(&vs),
			unsafe.Pointer(&e.dPos), unsafe.Pointer(&maxSeq32), unsafe.Pointer(&nHeads32),
			unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps32),
			unsafe.Pointer(&e.dRopeCos), unsafe.Pointer(&e.dRopeSin), unsafe.Pointer(&e.ropeInterleaved), unsafe.Pointer(&kvModeInt),
		}); err != nil {
			return err
		}

		if err := e.drv.LaunchOnStream(e.kernels.fnGQADecode, stream, uint32(e.meta.NHeads), 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.dQBF16), unsafe.Pointer(&kc), unsafe.Pointer(&vc),
			unsafe.Pointer(&ks), unsafe.Pointer(&vs), unsafe.Pointer(&e.dAOBF16),
			unsafe.Pointer(&e.dPos), unsafe.Pointer(&maxSeq32), unsafe.Pointer(&nHeads32),
			unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32), unsafe.Pointer(&kvModeInt), unsafe.Pointer(&smScale),
		}); err != nil {
			return err
		}

		if e.attnNeedsFWHT {
			if err := e.drv.LaunchOnStream(e.kernels.fnFWHTOnly, stream, fwhtQGrid, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dAOBF16), unsafe.Pointer(&e.dXRotQ), unsafe.Pointer(&qDim32),
			}); err != nil {
				return err
			}
		}
		if err := e.runLinOnStream(stream, lw.O, e.dAOBF16, e.dXRotQ, e.dOB); err != nil {
			return err
		}

		// Fused AddRes(dXIn += dOB) + FFNNorm + FWHT128 -> dXRotD
		if err := e.drv.LaunchOnStream(e.kernels.fnFusedAddRMSFWHT, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.dXIn), unsafe.Pointer(&e.dOB), unsafe.Pointer(&lw.FFNNorm), unsafe.Pointer(&e.dXRotD),
			unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
		}); err != nil {
			return err
		}

		if err := e.runLinOnStream(stream, lw.Gate, e.dXRotD, e.dXRotD, e.dGB); err != nil {
			return err
		}
		if err := e.runLinOnStream(stream, lw.Up, e.dXRotD, e.dXRotD, e.dUB); err != nil {
			return err
		}

		// Fused SiLU(gate)*up + FWHT128 -> dXRotF (eliminates dFFNMid round-trip when Down is RVQ!)
		if lw.Down.Kind != "fp8" {
			if err := e.drv.LaunchOnStream(e.kernels.fnFusedSiLUMulFWHT, stream, fwhtFGrid, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dGB), unsafe.Pointer(&e.dUB), unsafe.Pointer(&e.dXRotF), unsafe.Pointer(&ffn32),
			}); err != nil {
				return err
			}
		} else {
			if err := e.drv.LaunchOnStream(e.kernels.fnSiLUMul, stream, ffnGrid, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dGB), unsafe.Pointer(&e.dUB), unsafe.Pointer(&e.dFFNMid), unsafe.Pointer(&ffn32),
			}); err != nil {
				return err
			}
		}

		if err := e.runLinOnStream(stream, lw.Down, e.dFFNMid, e.dXRotF, e.dDB); err != nil {
			return err
		}

		// Fuse AddRes(dXIn += dDB) into next layer's AttnNorm OR final outputNorm!
		if i < e.meta.BlockCount-1 {
			nextNorm := e.layers[i+1].AttnNorm
			if e.attnNeedsFWHT {
				if err := e.drv.LaunchOnStream(e.kernels.fnFusedAddRMSFWHT, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
					unsafe.Pointer(&e.dXIn), unsafe.Pointer(&e.dDB), unsafe.Pointer(&nextNorm), unsafe.Pointer(&e.dXRotD),
					unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
				}); err != nil {
					return err
				}
				hPtr = e.dXRotD
			} else {
				if err := e.drv.LaunchOnStream(e.kernels.fnFusedAddRMS, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
					unsafe.Pointer(&e.dXIn), unsafe.Pointer(&e.dDB), unsafe.Pointer(&nextNorm), unsafe.Pointer(&e.dHNorm),
					unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
				}); err != nil {
					return err
				}
				hPtr = e.dHNorm
			}
		} else if !needLogits {
			if err := e.drv.LaunchOnStream(e.kernels.fnAddRes, stream, dimGrid, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dXIn), unsafe.Pointer(&e.dDB), unsafe.Pointer(&dim32),
			}); err != nil {
				return err
			}
			return nil
		} else {
			if e.lmHead.Kind != "fp8" {
				if err := e.drv.LaunchOnStream(e.kernels.fnFusedAddRMSFWHT, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
					unsafe.Pointer(&e.dXIn), unsafe.Pointer(&e.dDB), unsafe.Pointer(&e.outputNorm), unsafe.Pointer(&e.dXRotD),
					unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
				}); err != nil {
					return err
				}
				return e.runLMHeadOnStream(stream, e.dXRotD, e.dXRotD, runArgmax)
			}
			if err := e.drv.LaunchOnStream(e.kernels.fnFusedAddRMS, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dXIn), unsafe.Pointer(&e.dDB), unsafe.Pointer(&e.outputNorm), unsafe.Pointer(&e.dHNorm),
				unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
			}); err != nil {
				return err
			}
			return e.runLMHeadOnStream(stream, e.dHNorm, e.dXRotD, runArgmax)
		}
	}
	return nil
}

func (e *DenseEngine) ForwardToken(tokID int32, pos int32, needLogits bool) error {
	if err := e.emb.RowBF16Bytes(int(tokID), e.hostRowF32, e.hostRowBF16); err != nil {
		return err
	}
	binary.LittleEndian.PutUint32(e.posBuf[:], uint32(pos))
	if err := e.drv.MemcpyHtoDAsync(e.dXIn, e.hostRowBF16, e.decodeStream); err != nil {
		return err
	}
	if err := e.drv.MemcpyHtoDAsync(e.dPos, e.posBuf[:], e.decodeStream); err != nil {
		return err
	}
	if needLogits && e.cudaGraphActive {
		return e.drv.GraphLaunch(e.decodeGraphExec, e.decodeStream)
	}
	return e.forwardDeviceOnStream(e.decodeStream, needLogits, needLogits)
}

func (e *DenseEngine) ensureSmallBatchHeadBufs() error {
	if e.dLogitsBatch == 0 {
		p, err := e.drv.Alloc(uint64(8) * uint64(e.vocabSize) * 4)
		if err != nil {
			return err
		}
		e.allAllocs = append(e.allAllocs, p)
		e.dLogitsBatch = p
	}
	if e.dArgmaxBatch == 0 {
		p, err := e.drv.Alloc(8 * 4)
		if err != nil {
			return err
		}
		e.allAllocs = append(e.allAllocs, p)
		e.dArgmaxBatch = p
	}
	return nil
}

func (e *DenseEngine) forwardBatchChunk(ids []int32, startPos int32, useFusedSmall bool, withLMHead bool) error {
	S := len(ids)
	if S == 0 {
		return nil
	}
	if withLMHead {
		if err := e.ensureSmallBatchHeadBufs(); err != nil {
			return err
		}
	}
	stream := e.decodeStream
	rowBytes := e.meta.Dim * 2
	for j := 0; j < S; j++ {
		dst := e.hostBatchBF16[j*rowBytes : (j+1)*rowBytes]
		if err := e.emb.RowBF16Bytes(int(ids[j]), e.hostRowF32, dst); err != nil {
			return err
		}
	}
	if err := e.drv.MemcpyHtoDAsync(e.dXBatch, e.hostBatchBF16[:S*rowBytes], stream); err != nil {
		return err
	}

	var dStartPosPtr cuda.DevPtr
	if useFusedSmall {
		binary.LittleEndian.PutUint32(e.posBuf[:], uint32(startPos))
		if err := e.drv.MemcpyHtoDAsync(e.dPos, e.posBuf[:], stream); err != nil {
			return err
		}
		dStartPosPtr = e.dPos
		if withLMHead && e.cudaGraphActive && e.smallGraphExec != 0 && e.smallGraphS == S {
			return e.drv.GraphLaunch(e.smallGraphExec, stream)
		}
		if withLMHead && e.cudaGraphActive && e.smallGraphExec == 0 && S == 5 {
			if err := e.drv.StreamSync(stream); err == nil {
				if err := e.drv.BeginCapture(stream); err == nil {
					if err := e.forwardBatchChunkDevice(S, startPos, dStartPosPtr, true, true); err != nil {
						_, _ = e.drv.EndCapture(stream)
						return err
					}
					if g, err := e.drv.EndCapture(stream); err == nil {
						if exec, err := e.drv.GraphInstantiate(g); err == nil {
							e.smallGraph = g
							e.smallGraphExec = exec
							e.smallGraphS = S
							return e.drv.GraphLaunch(e.smallGraphExec, stream)
						} else {
							e.drv.GraphDestroy(g)
						}
					}
				}
			}
		}
	}
	return e.forwardBatchChunkDevice(S, startPos, dStartPosPtr, useFusedSmall, withLMHead)
}

func (e *DenseEngine) forwardBatchChunkDevice(S int, startPos int32, dStartPosPtr cuda.DevPtr, useFusedSmall bool, withLMHead bool) error {
	stream := e.decodeStream
	dim32 := int32(e.meta.Dim)
	eps32 := float32(e.meta.Eps)
	maxSeq32 := int32(e.maxSeq)
	nHeads32 := int32(e.meta.NHeads)
	nKV32 := int32(e.meta.NKV)
	hd32 := int32(e.headDim)
	kvModeInt := e.kvMode
	smScale := float32(1.0 / math.Sqrt(float64(e.headDim)))
	qkvBlocks := uint32(e.meta.NHeads + 2*e.meta.NKV)
	startPos32 := startPos

	totalDim32 := int32(S * e.meta.Dim)
	totalQDim32 := int32(S * e.qDim)
	totalFFN32 := int32(S * e.meta.FFNDim)
	dimGrid := uint32((S*e.meta.Dim + 255) / 256)
	ffnGrid := uint32((S*e.meta.FFNDim + 255) / 256)
	fwhtQGrid := uint32((((S * e.qDim) / 128) + 7) / 8)
	fwhtFGrid := uint32((((S * e.meta.FFNDim) / 128) + 7) / 8)

	for i := 0; i < e.meta.BlockCount; i++ {
		lw := &e.layers[i]
		if e.attnNeedsFWHT {
			if err := e.drv.LaunchOnStream(e.kernels.fnFusedRMSFWHTBatch, stream, uint32(S), 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dXBatch), unsafe.Pointer(&lw.AttnNorm), unsafe.Pointer(&e.dXRotBatch),
				unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
			}); err != nil {
				return err
			}
		} else {
			if err := e.drv.LaunchOnStream(e.kernels.fnRMSNormBatch, stream, uint32(S), 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dXBatch), unsafe.Pointer(&lw.AttnNorm), unsafe.Pointer(&e.dXRotBatch),
				unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
			}); err != nil {
				return err
			}
		}

		if err := e.prefillLinOnStream(stream, lw.Q, S, e.dXRotBatch, e.dXRotBatch, e.dQBatch, useFusedSmall); err != nil {
			return err
		}
		if err := e.prefillLinOnStream(stream, lw.K, S, e.dXRotBatch, e.dXRotBatch, e.dKBatch, useFusedSmall); err != nil {
			return err
		}
		if err := e.prefillLinOnStream(stream, lw.V, S, e.dXRotBatch, e.dXRotBatch, e.dVBatch, useFusedSmall); err != nil {
			return err
		}

		kc := e.kCache[i]
		vc := e.vCache[i]
		ks := e.kScale[i]
		vs := e.vScale[i]
		if err := e.drv.LaunchOnStream(e.kernels.fnQKVRoPEKVBatch, stream, qkvBlocks, uint32(S), 1, uint32(e.headDim), 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.dQBatch), unsafe.Pointer(&e.dKBatch), unsafe.Pointer(&e.dVBatch),
			unsafe.Pointer(&lw.BQ), unsafe.Pointer(&lw.BK), unsafe.Pointer(&lw.BV),
			unsafe.Pointer(&lw.QNorm), unsafe.Pointer(&lw.KNorm),
			unsafe.Pointer(&e.dQBF16Batch), unsafe.Pointer(&kc), unsafe.Pointer(&vc),
			unsafe.Pointer(&ks), unsafe.Pointer(&vs),
			unsafe.Pointer(&startPos32), unsafe.Pointer(&maxSeq32), unsafe.Pointer(&nHeads32),
			unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32), unsafe.Pointer(&eps32),
			unsafe.Pointer(&e.dRopeCos), unsafe.Pointer(&e.dRopeSin), unsafe.Pointer(&e.ropeInterleaved), unsafe.Pointer(&kvModeInt), unsafe.Pointer(&dStartPosPtr),
		}); err != nil {
			return err
		}

		if err := e.drv.LaunchOnStream(e.kernels.fnCausalGQAPrefill, stream, uint32(e.meta.NHeads), uint32(S), 1, 256, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.dQBF16Batch), unsafe.Pointer(&kc), unsafe.Pointer(&vc),
			unsafe.Pointer(&ks), unsafe.Pointer(&vs), unsafe.Pointer(&e.dAOBF16Batch),
			unsafe.Pointer(&startPos32), unsafe.Pointer(&maxSeq32), unsafe.Pointer(&nHeads32),
			unsafe.Pointer(&nKV32), unsafe.Pointer(&hd32), unsafe.Pointer(&kvModeInt), unsafe.Pointer(&smScale), unsafe.Pointer(&dStartPosPtr),
		}); err != nil {
			return err
		}

		if e.attnNeedsFWHT {
			if err := e.drv.LaunchOnStream(e.kernels.fnFWHTOnly, stream, fwhtQGrid, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dAOBF16Batch), unsafe.Pointer(&e.dXRotBatch), unsafe.Pointer(&totalQDim32),
			}); err != nil {
				return err
			}
		}
		if err := e.prefillLinOnStream(stream, lw.O, S, e.dAOBF16Batch, e.dXRotBatch, e.dGBatch, useFusedSmall); err != nil {
			return err
		}
		if err := e.drv.LaunchOnStream(e.kernels.fnAddRes, stream, dimGrid, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.dXBatch), unsafe.Pointer(&e.dGBatch), unsafe.Pointer(&totalDim32),
		}); err != nil {
			return err
		}

		if err := e.drv.LaunchOnStream(e.kernels.fnFusedRMSFWHTBatch, stream, uint32(S), 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.dXBatch), unsafe.Pointer(&lw.FFNNorm), unsafe.Pointer(&e.dXRotBatch),
			unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
		}); err != nil {
			return err
		}
		if err := e.prefillLinOnStream(stream, lw.Gate, S, e.dXRotBatch, e.dXRotBatch, e.dGBatch, useFusedSmall); err != nil {
			return err
		}
		if err := e.prefillLinOnStream(stream, lw.Up, S, e.dXRotBatch, e.dXRotBatch, e.dUBatch, useFusedSmall); err != nil {
			return err
		}
		if lw.Down.Kind != "fp8" {
			if err := e.drv.LaunchOnStream(e.kernels.fnFusedSiLUMulFWHT, stream, fwhtFGrid, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dGBatch), unsafe.Pointer(&e.dUBatch), unsafe.Pointer(&e.dXRotBatch), unsafe.Pointer(&totalFFN32),
			}); err != nil {
				return err
			}
		} else {
			if err := e.drv.LaunchOnStream(e.kernels.fnSiLUMul, stream, ffnGrid, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dGBatch), unsafe.Pointer(&e.dUBatch), unsafe.Pointer(&e.dFFNMidBatch), unsafe.Pointer(&totalFFN32),
			}); err != nil {
				return err
			}
		}
		if err := e.prefillLinOnStream(stream, lw.Down, S, e.dFFNMidBatch, e.dXRotBatch, e.dGBatch, useFusedSmall); err != nil {
			return err
		}
		if err := e.drv.LaunchOnStream(e.kernels.fnAddRes, stream, dimGrid, 1, 1, 256, 1, 1, 0, []unsafe.Pointer{
			unsafe.Pointer(&e.dXBatch), unsafe.Pointer(&e.dGBatch), unsafe.Pointer(&totalDim32),
		}); err != nil {
			return err
		}
	}
	if withLMHead {
		if e.lmHead.Kind != "fp8" {
			if err := e.drv.LaunchOnStream(e.kernels.fnFusedRMSFWHTBatch, stream, uint32(S), 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dXBatch), unsafe.Pointer(&e.outputNorm), unsafe.Pointer(&e.dXRotBatch),
				unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
			}); err != nil {
				return err
			}
			if err := e.prefillLinOnStream(stream, e.lmHead, S, e.dXRotBatch, e.dXRotBatch, e.dLogitsBatch, true); err != nil {
				return err
			}
		} else {
			if err := e.drv.LaunchOnStream(e.kernels.fnRMSNormBatch, stream, uint32(S), 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&e.dXBatch), unsafe.Pointer(&e.outputNorm), unsafe.Pointer(&e.dXRotBatch),
				unsafe.Pointer(&dim32), unsafe.Pointer(&eps32),
			}); err != nil {
				return err
			}
			if err := e.prefillLinOnStream(stream, e.lmHead, S, e.dXRotBatch, e.dXRotBatch, e.dLogitsBatch, true); err != nil {
				return err
			}
		}
		vSize := int32(e.vocabSize)
		for j := 0; j < S; j++ {
			lPtr := e.dLogitsBatch + cuda.DevPtr(uint64(j)*uint64(e.vocabSize)*4)
			aPtr := e.dArgmaxBatch + cuda.DevPtr(uint64(j)*4)
			if err := e.drv.LaunchOnStream(e.kernels.fnArgmax, stream, 1, 1, 1, 512, 1, 1, 0, []unsafe.Pointer{
				unsafe.Pointer(&lPtr), unsafe.Pointer(&aPtr), unsafe.Pointer(&vSize),
			}); err != nil {
				return err
			}
		}
	}
	return nil
}

func (e *DenseEngine) PrefillTokens(ids []int32) error {
	if len(ids) == 0 {
		return nil
	}
	if e.maxPrefillS == 0 || e.cublas == nil || len(ids) < 4 {
		for i, tokID := range ids {
			if err := e.ForwardToken(tokID, int32(i), i == len(ids)-1); err != nil {
				return err
			}
		}
		return nil
	}

	rowBytes := e.meta.Dim * 2
	for start := 0; start < len(ids); start += e.maxPrefillS {
		end := start + e.maxPrefillS
		if end > len(ids) {
			end = len(ids)
		}
		S := end - start
		if err := e.forwardBatchChunk(ids[start:end], int32(start), false, false); err != nil {
			return err
		}
		if end == len(ids) {
			lastXPtr := e.dXBatch + cuda.DevPtr(uint64(S-1)*uint64(rowBytes))
			if err := e.computeHeadOnStream(e.decodeStream, lastXPtr, true); err != nil {
				return err
			}
		}
	}
	return nil
}

func (e *DenseEngine) sampleNext(temp, topP float64, topK int, repPen float64, seen []int32) (int32, error) {
	return e.sampleFromPtr(e.dLogits, e.dArgmax, e.activeVocabBase > 0, temp, topP, topK, repPen, seen)
}

func (e *DenseEngine) sampleFromPtr(dLogitsPtr, dArgmaxPtr cuda.DevPtr, allowDyn bool, temp, topP float64, topK int, repPen float64, seen []int32) (int32, error) {
	useDyn := allowDyn && e.activeVocabBase > 0 && e.activeVocabActual > 0 && len(e.activeIDs) >= e.activeVocabActual
	mapID := func(localIdx int32) int32 {
		if useDyn && localIdx >= 0 && int(localIdx) < len(e.activeIDs) {
			return e.activeIDs[localIdx]
		}
		return localIdx
	}

	if temp <= 0.0 && (repPen <= 0.0 || repPen == 1.0) {
		var idxBuf [4]byte
		if err := e.drv.MemcpyDtoHAsync(idxBuf[:], dArgmaxPtr, e.decodeStream); err != nil {
			return 0, err
		}
		if err := e.drv.StreamSync(e.decodeStream); err != nil {
			return 0, err
		}
		return mapID(int32(binary.LittleEndian.Uint32(idxBuf[:]))), nil
	}
	nLogits := e.vocabSize
	if useDyn {
		nLogits = e.activeVocabActual
	}
	if nLogits <= 0 {
		return 0, nil
	}

	if err := e.drv.MemcpyDtoHAsync(e.hostLogits[:nLogits*4], dLogitsPtr, e.decodeStream); err != nil {
		return 0, err
	}
	if err := e.drv.StreamSync(e.decodeStream); err != nil {
		return 0, err
	}
	logits := unsafe.Slice((*float32)(unsafe.Pointer(&e.hostLogits[0])), nLogits)

	if repPen > 0.0 && repPen != 1.0 && len(seen) > 0 {
		if len(e.repSeenStamp) < e.vocabSize {
			e.repSeenStamp = make([]uint32, e.vocabSize)
		}
		e.repStamp++
		if e.repStamp == 0 {
			clear(e.repSeenStamp)
			e.repStamp = 1
		}
		stamp := e.repStamp
		p := float32(repPen)
		if useDyn {
			for _, id := range seen {
				if id >= 0 && int(id) < e.vocabSize {
					e.repSeenStamp[id] = stamp
				}
			}
			for i := 0; i < nLogits; i++ {
				realID := e.activeIDs[i]
				if realID >= 0 && int(realID) < e.vocabSize && e.repSeenStamp[realID] == stamp {
					if logits[i] < 0 {
						logits[i] *= p
					} else {
						logits[i] /= p
					}
				}
			}
		} else {
			for _, id := range seen {
				if id >= 0 && int(id) < e.vocabSize && e.repSeenStamp[id] != stamp {
					e.repSeenStamp[id] = stamp
					if logits[id] < 0 {
						logits[id] *= p
					} else {
						logits[id] /= p
					}
				}
			}
		}
	}

	bestI := int32(0)
	maxLogit := float32(-math.MaxFloat32)
	foundFinite := false
	for i, v := range logits {
		if v != v || v > math.MaxFloat32 || v < -math.MaxFloat32 {
			continue
		}
		if !foundFinite || v > maxLogit {
			maxLogit = v
			bestI = int32(i)
			foundFinite = true
		}
	}
	if !foundFinite {
		return mapID(0), nil
	}
	if temp <= 0.0 {
		return mapID(bestI), nil
	}

	// Pre-filter logits within 20*temp of maxLogit: exp(-20) ~= 2e-9, so tokens below
	// cutoff contribute negligible probability mass while avoiding O(V log V) full-vocab sort.
	span := 20.0 * temp
	cutoff := float32(-math.MaxFloat32)
	if span < float64(math.MaxFloat32) {
		c := float64(maxLogit) - span
		if c > -float64(math.MaxFloat32) {
			cutoff = float32(c)
		}
	}

	cands := e.sampleCands[:0]
	invT := 1.0 / temp
	for i, v := range logits {
		if v < cutoff || v != v || v > math.MaxFloat32 {
			continue
		}
		cands = append(cands, sampleCand{
			id: mapID(int32(i)),
			v:  float64(v-maxLogit) * invT,
		})
	}
	e.sampleCands = cands
	if len(cands) == 0 {
		return mapID(bestI), nil
	}
	if len(cands) == 1 {
		return cands[0].id, nil
	}

	sort.Slice(cands, func(i, j int) bool { return cands[i].v > cands[j].v })
	if topK > 0 && topK < len(cands) {
		cands = cands[:topK]
	}

	sum := 0.0
	for i := range cands {
		p := math.Exp(cands[i].v)
		if math.IsNaN(p) || math.IsInf(p, 0) || p < 0 {
			p = 0
		}
		cands[i].p = p
		sum += p
	}
	if sum <= 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
		return cands[0].id, nil
	}
	if topP > 0 && topP < 1.0 {
		cum := 0.0
		cut := len(cands)
		invSum := 1.0 / sum
		for i := range cands {
			cum += cands[i].p * invSum
			if cum >= topP {
				cut = i + 1
				break
			}
		}
		cands = cands[:cut]
		sum = 0.0
		for i := range cands {
			sum += cands[i].p
		}
	}
	r := rand.Float64() * sum
	cum := 0.0
	for i := range cands {
		cum += cands[i].p
		if r <= cum {
			return cands[i].id, nil
		}
	}
	return cands[0].id, nil
}

func (e *DenseEngine) GenerateStream(
	prompt string,
	maxTokens int,
	temp, topP float64,
	topK int,
	repPen float64,
	stops []string,
	onToken func(string) error,
) (GenStats, error) {
	if !e.loaded {
		return GenStats{}, fmt.Errorf("no cartridge loaded")
	}
	ids := e.tok.Encode(prompt)
	if len(ids) == 0 {
		ids = []int32{0}
	}
	maxPrompt := e.maxSeq - 32
	if maxPrompt < 1 {
		maxPrompt = 1
	}
	if len(ids) > maxPrompt {
		ids = ids[len(ids)-maxPrompt:]
	}
	if maxTokens <= 0 {
		maxTokens = 512
	}
	avail := e.maxSeq - len(ids) - 2
	if avail < 1 {
		avail = 1
	}
	if maxTokens > avail {
		maxTokens = avail
	}

	t0 := time.Now()
	if err := e.prepareDynamicLMHead(ids); err != nil {
		return GenStats{}, err
	}
	if err := e.PrefillTokens(ids); err != nil {
		return GenStats{}, err
	}
	seen := append([]int32(nil), ids...)
	nextTok, err := e.sampleNext(temp, topP, topK, repPen, seen)
	if err != nil {
		return GenStats{}, err
	}
	tPrefillEnd := time.Now()

	maxStopLen := 0
	var activeStops []string
	for _, s := range stops {
		if s != "" {
			activeStops = append(activeStops, s)
			if len(s) > maxStopLen {
				maxStopLen = len(s)
			}
		}
	}

	var gen []int32
	emittedLen := 0
	curPos := int32(len(ids))

	for len(gen) < maxTokens && int(curPos) < e.maxSeq-1 {
		if e.eosIDs[nextTok] {
			break
		}
		gen = append(gen, nextTok)
		seen = append(seen, nextTok)
		decoded := e.tok.Decode(gen)

		hitStop := false
		for _, s := range activeStops {
			if idx := strings.Index(decoded, s); idx != -1 {
				if idx > emittedLen && onToken != nil {
					if err := onToken(decoded[emittedLen:idx]); err != nil {
						return GenStats{}, err
					}
				}
				emittedLen = idx
				hitStop = true
				break
			}
		}
		if hitStop {
			break
		}

		safeEnd := len(decoded)
		if maxStopLen > 1 {
			safeEnd -= (maxStopLen - 1)
		}
		for safeEnd > emittedLen && safeEnd < len(decoded) && !utf8.RuneStart(decoded[safeEnd]) {
			safeEnd--
		}
		if safeEnd > emittedLen && onToken != nil {
			if err := onToken(decoded[emittedLen:safeEnd]); err != nil {
				return GenStats{}, err
			}
			emittedLen = safeEnd
		}

		if len(gen) >= maxTokens {
			break
		}
		if err := e.ForwardToken(nextTok, curPos, true); err != nil {
			return GenStats{}, err
		}
		curPos++
		nextTok, err = e.sampleNext(temp, topP, topK, repPen, seen)
		if err != nil {
			return GenStats{}, err
		}
	}

	if len(gen) > 0 {
		decoded := e.tok.Decode(gen)
		for _, s := range activeStops {
			if idx := strings.Index(decoded, s); idx != -1 {
				decoded = decoded[:idx]
			}
		}
		if len(decoded) > emittedLen && onToken != nil {
			if err := onToken(decoded[emittedLen:]); err != nil {
				return GenStats{}, err
			}
		}
	}

	tEnd := time.Now()
	return GenStats{
		PromptTokens:     len(ids),
		CompletionTokens: len(gen),
		PrefillNS:        tPrefillEnd.Sub(t0).Nanoseconds(),
		EvalNS:           tEnd.Sub(tPrefillEnd).Nanoseconds(),
	}, nil
}
