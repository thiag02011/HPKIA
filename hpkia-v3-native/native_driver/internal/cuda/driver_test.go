// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package cuda

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"unsafe"
)

func findLocalNVRTCDir() string {
	if env := os.Getenv("HPKIA_CUDA_DIR"); env != "" {
		return env
	}
	if runtime.GOOS == "linux" {
		for _, d := range []string{
			filepath.Join(os.Getenv("CUDA_HOME"), "lib64"),
			filepath.Join(os.Getenv("CUDA_PATH"), "lib64"),
			"/usr/local/cuda/lib64",
			"/usr/local/cuda-12/lib64",
			"/usr/lib/x86_64-linux-gnu",
		} {
			if d == "" || d == "lib64" {
				continue
			}
			if _, err := os.Stat(filepath.Join(d, "libnvrtc.so.12")); err == nil {
				return d
			}
			if _, err := os.Stat(filepath.Join(d, "libnvrtc.so")); err == nil {
				return d
			}
		}
		return ""
	}
	if cp := os.Getenv("CUDA_PATH"); cp != "" {
		bin := filepath.Join(cp, "bin")
		if _, err := os.Stat(filepath.Join(bin, "nvrtc64_120_0.dll")); err == nil {
			return bin
		}
	}
	if matches, err := filepath.Glob(`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12*\bin`); err == nil {
		for i := len(matches) - 1; i >= 0; i-- {
			if _, err := os.Stat(filepath.Join(matches[i], "nvrtc64_120_0.dll")); err == nil {
				return matches[i]
			}
		}
	}
	return ""
}

func TestNativeDriverDeviceInfoAndCompile(t *testing.T) {
	nvrtcDir := findLocalNVRTCDir()
	drv, err := Open(nvrtcDir)
	if err != nil {
		t.Skipf("CUDA driver unavailable on host: %v", err)
	}
	defer drv.Close()

	name, freeMB, totalMB, err := drv.DeviceInfo()
	if err != nil {
		t.Fatalf("DeviceInfo failed: %v", err)
	}
	if name == "" || totalMB <= 0 || freeMB < 0 {
		t.Fatalf("unexpected DeviceInfo: name=%q free=%d total=%d", name, freeMB, totalMB)
	}

	if nvrtcDir == "" {
		t.Skip("nvrtc64_120_0.dll not found in sibling venv")
	}

	// Valid tiny CUDA kernel compiles & loads cleanly
	mod, err := drv.CompileAndLoadCU(`extern "C" __global__ void noop_kernel(float* x) { if (threadIdx.x == 0) x[0] = 1.0f; }`, "noop.cu")
	if err != nil || mod == 0 {
		t.Fatalf("CompileAndLoadCU valid kernel failed: mod=%d err=%v", mod, err)
	}
	drv.UnloadModule(mod)

	// Invalid CUDA syntax returns NVRTC compile log error
	if _, err := drv.CompileAndLoadCU(`extern "C" __global__ void broken( {`, "broken.cu"); err == nil || !strings.Contains(err.Error(), "nvrtcCompileProgram") {
		t.Fatalf("expected NVRTC compile error for broken kernel, got %v", err)
	}
}

func f32ToBF16(v float32) uint16 {
	return uint16(math.Float32bits(v) >> 16)
}

func TestNativeDriverCUDAGraphReplay(t *testing.T) {
	nvrtcDir := findLocalNVRTCDir()
	if nvrtcDir == "" {
		t.Skip("nvrtc64_120_0.dll not found")
	}
	drv, err := Open(nvrtcDir)
	if err != nil {
		t.Skipf("CUDA driver unavailable: %v", err)
	}
	defer drv.Close()

	mod, err := drv.CompileAndLoadCU(`extern "C" __global__ void write_at_pos(int* out, const int* pos_ptr) {
		if (threadIdx.x == 0) { int p = pos_ptr[0]; out[p] = p * 10 + 7; }
	}`, "graph_test.cu")
	if err != nil {
		t.Fatalf("compile failed: %v", err)
	}
	defer drv.UnloadModule(mod)
	fn, err := drv.GetFunction(mod, "write_at_pos")
	if err != nil {
		t.Fatalf("GetFunction failed: %v", err)
	}

	stream, err := drv.CreateStream()
	if err != nil {
		t.Fatalf("CreateStream failed: %v", err)
	}
	defer drv.DestroyStream(stream)

	dOut, err := drv.Alloc(16)
	if err != nil {
		t.Fatalf("Alloc dOut: %v", err)
	}
	defer drv.Free(dOut)
	dPos, err := drv.Alloc(4)
	if err != nil {
		t.Fatalf("Alloc dPos: %v", err)
	}
	defer drv.Free(dPos)

	// Capture single-kernel graph reading dynamic dPos
	if err := drv.BeginCapture(stream); err != nil {
		t.Fatalf("BeginCapture: %v", err)
	}
	if err := drv.LaunchOnStream(fn, stream, 1, 1, 1, 32, 1, 1, 0, []unsafe.Pointer{
		unsafe.Pointer(&dOut), unsafe.Pointer(&dPos),
	}); err != nil {
		t.Fatalf("LaunchOnStream in capture: %v", err)
	}
	g, err := drv.EndCapture(stream)
	if err != nil {
		t.Fatalf("EndCapture: %v", err)
	}
	defer drv.GraphDestroy(g)
	exec, err := drv.GraphInstantiate(g)
	if err != nil {
		t.Fatalf("GraphInstantiate: %v", err)
	}
	defer drv.GraphExecDestroy(exec)

	// Replay graph for pos = 0, 1, 2, 3 without re-launching kernels
	var posBytes [4]byte
	for p := int32(0); p < 4; p++ {
		binary.LittleEndian.PutUint32(posBytes[:], uint32(p))
		if err := drv.MemcpyHtoDAsync(dPos, posBytes[:], stream); err != nil {
			t.Fatalf("MemcpyHtoDAsync: %v", err)
		}
		if err := drv.GraphLaunch(exec, stream); err != nil {
			t.Fatalf("GraphLaunch(%d): %v", p, err)
		}
	}
	var outBytes [16]byte
	if err := drv.MemcpyDtoHAsync(outBytes[:], dOut, stream); err != nil {
		t.Fatalf("MemcpyDtoHAsync: %v", err)
	}
	if err := drv.StreamSync(stream); err != nil {
		t.Fatalf("StreamSync: %v", err)
	}
	for p := int32(0); p < 4; p++ {
		got := int32(binary.LittleEndian.Uint32(outBytes[p*4:]))
		want := p*10 + 7
		if got != want {
			t.Fatalf("graph output[%d] = %d, want %d", p, got, want)
		}
	}
}

func TestNativeDriverCuBLASRowMajorBF16AndChunked(t *testing.T) {
	nvrtcDir := findLocalNVRTCDir()
	if nvrtcDir == "" {
		t.Skip("cublas64_12.dll directory not found")
	}
	drv, err := Open(nvrtcDir)
	if err != nil {
		t.Skipf("CUDA driver unavailable: %v", err)
	}
	defer drv.Close()

	cb, err := drv.NewCuBLAS()
	if err != nil {
		t.Fatalf("NewCuBLAS failed: %v", err)
	}
	defer cb.Close()

	stream, err := drv.CreateStream()
	if err != nil {
		t.Fatalf("CreateStream failed: %v", err)
	}
	defer drv.DestroyStream(stream)
	if err := cb.SetStream(stream); err != nil {
		t.Fatalf("SetStream failed: %v", err)
	}
	dWS, err := drv.Alloc(16 * 1024 * 1024)
	if err != nil {
		t.Fatalf("Alloc workspace: %v", err)
	}
	defer drv.Free(dWS)
	if err := cb.SetWorkspace(dWS, 16*1024*1024); err != nil {
		t.Fatalf("SetWorkspace failed: %v", err)
	}

	// Row-major X[S=2, K=4] @ W[N=4, K=4]^T = Y[2, 4]
	// Verified in two chunks of 2 output columns each (ldY = N = 4) to test Chunk512 slicing!
	const S, N, K = 2, 4, 4
	xF := []float32{
		1, 2, 3, 4,
		5, 6, 7, 8,
	}
	wF := []float32{
		1, 0, 0, 0, // row 0 -> x[:, 0] = [1, 5]
		0, 2, 0, 0, // row 1 -> 2*x[:, 1] = [4, 12]
		0, 0, 3, 0, // row 2 -> 3*x[:, 2] = [9, 21]
		1, 1, 1, 1, // row 3 -> sum(x) = [10, 26]
	}
	packBF16 := func(in []float32) []byte {
		b := make([]byte, len(in)*2)
		for i, v := range in {
			binary.LittleEndian.PutUint16(b[i*2:], f32ToBF16(v))
		}
		return b
	}

	dX, err := drv.Alloc(S * K * 2)
	if err != nil {
		t.Fatalf("Alloc dX: %v", err)
	}
	defer drv.Free(dX)
	dW, err := drv.Alloc(2 * K * 2) // 2 rows at a time (chunked!)
	if err != nil {
		t.Fatalf("Alloc dW: %v", err)
	}
	defer drv.Free(dW)
	dY, err := drv.Alloc(S * N * 4)
	if err != nil {
		t.Fatalf("Alloc dY: %v", err)
	}
	defer drv.Free(dY)

	if err := drv.MemcpyHtoDAsync(dX, packBF16(xF), stream); err != nil {
		t.Fatalf("upload X: %v", err)
	}

	// Chunk 0: rows [0..2) -> dY + 0
	if err := drv.MemcpyHtoDAsync(dW, packBF16(wF[0:2*K]), stream); err != nil {
		t.Fatalf("upload W chunk 0: %v", err)
	}
	if err := cb.GemmRowMajorBF16(S, 2, K, dX, K, dW, K, dY, N, false); err != nil {
		t.Fatalf("Gemm chunk 0: %v", err)
	}

	// Chunk 1: rows [2..4) -> dY + 2*4 bytes, same ldY = N
	if err := drv.MemcpyHtoDAsync(dW, packBF16(wF[2*K:4*K]), stream); err != nil {
		t.Fatalf("upload W chunk 1: %v", err)
	}
	if err := cb.GemmRowMajorBF16(S, 2, K, dX, K, dW, K, dY+DevPtr(2*4), N, false); err != nil {
		t.Fatalf("Gemm chunk 1: %v", err)
	}

	outBytes := make([]byte, S*N*4)
	if err := drv.MemcpyDtoHAsync(outBytes, dY, stream); err != nil {
		t.Fatalf("download Y: %v", err)
	}
	if err := drv.StreamSync(stream); err != nil {
		t.Fatalf("StreamSync: %v", err)
	}

	want := []float32{
		1, 4, 9, 10,
		5, 12, 21, 26,
	}
	for i, w := range want {
		got := math.Float32frombits(binary.LittleEndian.Uint32(outBytes[i*4:]))
		if math.Abs(float64(got-w)) > 1e-3 {
			t.Fatalf("Y[%d] = %v, want %v", i, got, w)
		}
	}
}

func TestNativeDriverEventsAndFuncAttributes(t *testing.T) {
	nvrtcDir := findLocalNVRTCDir()
	if nvrtcDir == "" {
		t.Skip("nvrtc64_120_0.dll not found")
	}
	drv, err := Open(nvrtcDir)
	if err != nil {
		t.Skipf("CUDA driver unavailable: %v", err)
	}
	defer drv.Close()

	s1, err := drv.CreateStream()
	if err != nil {
		t.Fatalf("CreateStream s1: %v", err)
	}
	defer drv.DestroyStream(s1)
	s2, err := drv.CreateStream()
	if err != nil {
		t.Fatalf("CreateStream s2: %v", err)
	}
	defer drv.DestroyStream(s2)

	ev, err := drv.CreateEvent()
	if err != nil {
		t.Fatalf("CreateEvent: %v", err)
	}
	defer drv.DestroyEvent(ev)
	if err := drv.EventRecord(ev, s1); err != nil {
		t.Fatalf("EventRecord: %v", err)
	}
	if err := drv.StreamWaitEvent(s2, ev); err != nil {
		t.Fatalf("StreamWaitEvent: %v", err)
	}
	if err := drv.StreamSync(s2); err != nil {
		t.Fatalf("StreamSync s2: %v", err)
	}

	mod, err := drv.CompileAndLoadCU(`extern "C" __global__ void tiny(int* x) { if (threadIdx.x == 0) x[0] = 42; }`, "tiny.cu")
	if err != nil {
		t.Fatalf("CompileAndLoadCU: %v", err)
	}
	defer drv.UnloadModule(mod)
	fn, err := drv.GetFunction(mod, "tiny")
	if err != nil {
		t.Fatalf("GetFunction: %v", err)
	}
	regs, err := drv.FuncNumRegs(fn)
	if err != nil || regs <= 0 || regs > 64 {
		t.Fatalf("FuncNumRegs = (%d, %v)", regs, err)
	}
	lb, err := drv.FuncLocalBytes(fn)
	if err != nil || lb != 0 {
		t.Fatalf("FuncLocalBytes = (%d, %v)", lb, err)
	}
	if _, err := drv.GetFunction(mod, "nonexistent_fn"); err == nil {
		t.Fatal("expected error for missing function")
	}
}
