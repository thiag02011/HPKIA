// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

//go:build windows

package cuda

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"unsafe"
)

// NativeDriver binds directly to Windows `nvcuda.dll` (CUDA Driver API),
// `nvrtc64_120_0.dll` (NVRTC runtime compiler) and optional `cublas64_12.dll`
// with ZERO CGO and ZERO Python.
type NativeDriver struct {
	cudaDLL   *syscall.LazyDLL
	nvrtcDLL  *syscall.LazyDLL
	cublasDLL *syscall.LazyDLL
	device    int32
	ctx       uintptr
	smMajor   int
	smMinor   int

	pMemAlloc          *syscall.LazyProc
	pMemFree           *syscall.LazyProc
	pMemsetD8          *syscall.LazyProc
	pMemcpyHtoD        *syscall.LazyProc
	pMemcpyHtoDAsync   *syscall.LazyProc
	pMemcpyDtoH        *syscall.LazyProc
	pMemcpyDtoHAsync   *syscall.LazyProc
	pModGetFunc        *syscall.LazyProc
	pFuncGetAttr       *syscall.LazyProc
	pLaunch            *syscall.LazyProc
	pCtxSync           *syscall.LazyProc
	pStreamCreate      *syscall.LazyProc
	pStreamDestroy     *syscall.LazyProc
	pStreamSync        *syscall.LazyProc
	pStreamWaitEvent   *syscall.LazyProc
	pEventCreate       *syscall.LazyProc
	pEventDestroy      *syscall.LazyProc
	pEventRecord       *syscall.LazyProc
	pBeginCapture      *syscall.LazyProc
	pEndCapture        *syscall.LazyProc
	pGraphInstantiate  *syscall.LazyProc
	pGraphLaunch       *syscall.LazyProc
	pGraphExecDestroy  *syscall.LazyProc
	pGraphDestroy      *syscall.LazyProc
}

func Open(dllDir string) (*NativeDriver, error) {
	// CUDA contexts are thread-local; pin this goroutine to its OS thread.
	runtime.LockOSThread()
	cudaDLL := syscall.NewLazyDLL("nvcuda.dll")
	if err := cudaDLL.Load(); err != nil {
		return nil, fmt.Errorf("load nvcuda.dll: %w", err)
	}
	r0, _, _ := cudaDLL.NewProc("cuInit").Call(0)
	if r0 != 0 {
		return nil, fmt.Errorf("cuInit failed: rc=%d", r0)
	}
	var dev int32
	r1, _, _ := cudaDLL.NewProc("cuDeviceGet").Call(uintptr(unsafe.Pointer(&dev)), 0)
	if r1 != 0 {
		return nil, fmt.Errorf("cuDeviceGet(0) failed: rc=%d", r1)
	}
	var ctx uintptr
	r2, _, _ := cudaDLL.NewProc("cuDevicePrimaryCtxRetain").Call(uintptr(unsafe.Pointer(&ctx)), uintptr(dev))
	if r2 != 0 {
		return nil, fmt.Errorf("cuDevicePrimaryCtxRetain failed: rc=%d", r2)
	}
	r3, _, _ := cudaDLL.NewProc("cuCtxSetCurrent").Call(ctx)
	if r3 != 0 {
		return nil, fmt.Errorf("cuCtxSetCurrent failed: rc=%d", r3)
	}

	var smMaj, smMin int32
	pDevAttr := cudaDLL.NewProc("cuDeviceGetAttribute")
	_, _, _ = pDevAttr.Call(uintptr(unsafe.Pointer(&smMaj)), 75, uintptr(dev)) // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
	_, _, _ = pDevAttr.Call(uintptr(unsafe.Pointer(&smMin)), 76, uintptr(dev)) // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
	if smMaj <= 0 {
		smMaj, smMin = 9, 0
	}

	// Resolve nvrtc64_120_0.dll & cublas64_12.dll from explicit dllDir, HPKIA_CUDA_DIR,
	// CUDA_PATH\bin, Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12*\bin, or system PATH.
	var searchDirs []string
	addDir := func(d string) {
		if d != "" {
			searchDirs = append(searchDirs, d)
		}
	}
	addDir(dllDir)
	addDir(os.Getenv("HPKIA_CUDA_DIR"))
	if cp := os.Getenv("CUDA_PATH"); cp != "" {
		addDir(filepath.Join(cp, "bin"))
	}
	if matches, err := filepath.Glob(`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12*\bin`); err == nil {
		for i := len(matches) - 1; i >= 0; i-- {
			addDir(matches[i])
		}
	}

	kernel32 := syscall.NewLazyDLL("kernel32.dll")
	setDLLDir := func(dir string) {
		if dir == "" {
			return
		}
		if dirPtr, err := syscall.UTF16PtrFromString(dir); err == nil {
			_, _, _ = kernel32.NewProc("SetDllDirectoryW").Call(uintptr(unsafe.Pointer(dirPtr)))
		}
	}

	loadOptionalDLL := func(name string) *syscall.LazyDLL {
		for _, dir := range searchDirs {
			cand := filepath.Join(dir, name)
			if _, err := os.Stat(cand); err == nil {
				setDLLDir(dir)
				dll := syscall.NewLazyDLL(cand)
				if err := dll.Load(); err == nil {
					return dll
				}
			}
		}
		// Fallback to standard Windows DLL search order (PATH / System32 / exe dir)
		dll := syscall.NewLazyDLL(name)
		if err := dll.Load(); err == nil {
			return dll
		}
		return nil
	}

	nvrtcDLL := loadOptionalDLL("nvrtc64_120_0.dll")
	cublasDLL := loadOptionalDLL("cublas64_12.dll")

	return &NativeDriver{
		cudaDLL:           cudaDLL,
		nvrtcDLL:          nvrtcDLL,
		cublasDLL:         cublasDLL,
		device:            dev,
		ctx:               ctx,
		smMajor:           int(smMaj),
		smMinor:           int(smMin),
		pMemAlloc:         cudaDLL.NewProc("cuMemAlloc_v2"),
		pMemFree:          cudaDLL.NewProc("cuMemFree_v2"),
		pMemsetD8:         cudaDLL.NewProc("cuMemsetD8_v2"),
		pMemcpyHtoD:       cudaDLL.NewProc("cuMemcpyHtoD_v2"),
		pMemcpyHtoDAsync:  cudaDLL.NewProc("cuMemcpyHtoDAsync_v2"),
		pMemcpyDtoH:       cudaDLL.NewProc("cuMemcpyDtoH_v2"),
		pMemcpyDtoHAsync:  cudaDLL.NewProc("cuMemcpyDtoHAsync_v2"),
		pModGetFunc:       cudaDLL.NewProc("cuModuleGetFunction"),
		pFuncGetAttr:      cudaDLL.NewProc("cuFuncGetAttribute"),
		pLaunch:           cudaDLL.NewProc("cuLaunchKernel"),
		pCtxSync:          cudaDLL.NewProc("cuCtxSynchronize"),
		pStreamCreate:     cudaDLL.NewProc("cuStreamCreate"),
		pStreamDestroy:    cudaDLL.NewProc("cuStreamDestroy_v2"),
		pStreamSync:       cudaDLL.NewProc("cuStreamSynchronize"),
		pStreamWaitEvent:  cudaDLL.NewProc("cuStreamWaitEvent"),
		pEventCreate:      cudaDLL.NewProc("cuEventCreate"),
		pEventDestroy:     cudaDLL.NewProc("cuEventDestroy_v2"),
		pEventRecord:      cudaDLL.NewProc("cuEventRecord"),
		pBeginCapture:     cudaDLL.NewProc("cuStreamBeginCapture_v2"),
		pEndCapture:       cudaDLL.NewProc("cuStreamEndCapture"),
		pGraphInstantiate: cudaDLL.NewProc("cuGraphInstantiateWithFlags"),
		pGraphLaunch:      cudaDLL.NewProc("cuGraphLaunch"),
		pGraphExecDestroy: cudaDLL.NewProc("cuGraphExecDestroy"),
		pGraphDestroy:     cudaDLL.NewProc("cuGraphDestroy"),
	}, nil
}

func (d *NativeDriver) DeviceInfo() (name string, freeMB int, totalMB int, err error) {
	var nameBuf [256]byte
	r0, _, _ := d.cudaDLL.NewProc("cuDeviceGetName").Call(
		uintptr(unsafe.Pointer(&nameBuf[0])), 256, uintptr(d.device),
	)
	if r0 != 0 {
		return "", 0, 0, fmt.Errorf("cuDeviceGetName failed: %d", r0)
	}
	for i, b := range nameBuf {
		if b == 0 {
			name = string(nameBuf[:i])
			break
		}
	}
	var freeBytes, totalBytes uint64
	r1, _, _ := d.cudaDLL.NewProc("cuMemGetInfo_v2").Call(
		uintptr(unsafe.Pointer(&freeBytes)),
		uintptr(unsafe.Pointer(&totalBytes)),
	)
	if r1 != 0 {
		return name, 0, 0, fmt.Errorf("cuMemGetInfo_v2 failed: %d", r1)
	}
	return name, int(freeBytes / (1024 * 1024)), int(totalBytes / (1024 * 1024)), nil
}

func (d *NativeDriver) Alloc(nbytes uint64) (DevPtr, error) {
	if nbytes == 0 {
		nbytes = 16
	}
	var ptr DevPtr
	r0, _, _ := d.pMemAlloc.Call(uintptr(unsafe.Pointer(&ptr)), uintptr(nbytes))
	if r0 != 0 {
		return 0, fmt.Errorf("cuMemAlloc_v2(%d bytes) failed: rc=%d", nbytes, r0)
	}
	return ptr, nil
}

func (d *NativeDriver) Free(ptr DevPtr) {
	if ptr != 0 {
		_, _, _ = d.pMemFree.Call(uintptr(ptr))
	}
}

func (d *NativeDriver) MemsetZero(ptr DevPtr, nbytes uint64) error {
	if ptr == 0 || nbytes == 0 {
		return nil
	}
	r0, _, _ := d.pMemsetD8.Call(uintptr(ptr), 0, uintptr(nbytes))
	if r0 != 0 {
		return fmt.Errorf("cuMemsetD8_v2 failed: rc=%d", r0)
	}
	return nil
}

func (d *NativeDriver) MemcpyHtoD(dst DevPtr, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	r0, _, _ := d.pMemcpyHtoD.Call(uintptr(dst), uintptr(unsafe.Pointer(&src[0])), uintptr(len(src)))
	if r0 != 0 {
		return fmt.Errorf("cuMemcpyHtoD_v2(%d) failed: rc=%d", len(src), r0)
	}
	return nil
}

func (d *NativeDriver) MemcpyHtoDAsync(dst DevPtr, src []byte, stream uintptr) error {
	if len(src) == 0 {
		return nil
	}
	r0, _, _ := d.pMemcpyHtoDAsync.Call(uintptr(dst), uintptr(unsafe.Pointer(&src[0])), uintptr(len(src)), stream)
	if r0 != 0 {
		return fmt.Errorf("cuMemcpyHtoDAsync_v2(%d) failed: rc=%d", len(src), r0)
	}
	return nil
}

func (d *NativeDriver) MemcpyDtoH(dst []byte, src DevPtr) error {
	if len(dst) == 0 {
		return nil
	}
	r0, _, _ := d.pMemcpyDtoH.Call(uintptr(unsafe.Pointer(&dst[0])), uintptr(src), uintptr(len(dst)))
	if r0 != 0 {
		return fmt.Errorf("cuMemcpyDtoH_v2(%d) failed: rc=%d", len(dst), r0)
	}
	return nil
}

func (d *NativeDriver) MemcpyDtoHAsync(dst []byte, src DevPtr, stream uintptr) error {
	if len(dst) == 0 {
		return nil
	}
	r0, _, _ := d.pMemcpyDtoHAsync.Call(uintptr(unsafe.Pointer(&dst[0])), uintptr(src), uintptr(len(dst)), stream)
	if r0 != 0 {
		return fmt.Errorf("cuMemcpyDtoHAsync_v2(%d) failed: rc=%d", len(dst), r0)
	}
	return nil
}

func (d *NativeDriver) GetFunction(mod uintptr, name string) (uintptr, error) {
	nameBytes := append([]byte(name), 0)
	var fn uintptr
	r0, _, _ := d.pModGetFunc.Call(uintptr(unsafe.Pointer(&fn)), mod, uintptr(unsafe.Pointer(&nameBytes[0])))
	if r0 != 0 {
		return 0, fmt.Errorf("cuModuleGetFunction(%s) failed: rc=%d", name, r0)
	}
	return fn, nil
}

// FuncNumRegs queries CU_FUNC_ATTRIBUTE_NUM_REGS (4) to audit register pressure per thread.
func (d *NativeDriver) FuncNumRegs(fn uintptr) (int, error) {
	var regs int32
	const cuFuncAttrNumRegs = 4
	r0, _, _ := d.pFuncGetAttr.Call(uintptr(unsafe.Pointer(&regs)), uintptr(cuFuncAttrNumRegs), fn)
	if r0 != 0 {
		return 0, fmt.Errorf("cuFuncGetAttribute(NUM_REGS) failed: rc=%d", r0)
	}
	return int(regs), nil
}

// FuncLocalBytes queries CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES (3) to verify zero register spilling.
func (d *NativeDriver) FuncLocalBytes(fn uintptr) (int, error) {
	var lb int32
	const cuFuncAttrLocalBytes = 3
	r0, _, _ := d.pFuncGetAttr.Call(uintptr(unsafe.Pointer(&lb)), uintptr(cuFuncAttrLocalBytes), fn)
	if r0 != 0 {
		return 0, fmt.Errorf("cuFuncGetAttribute(LOCAL_SIZE_BYTES) failed: rc=%d", r0)
	}
	return int(lb), nil
}

func (d *NativeDriver) Launch(
	fn uintptr,
	gridX, gridY, gridZ uint32,
	blockX, blockY, blockZ uint32,
	smemBytes uint32,
	params []unsafe.Pointer,
) error {
	return d.LaunchOnStream(fn, 0, gridX, gridY, gridZ, blockX, blockY, blockZ, smemBytes, params)
}

func (d *NativeDriver) LaunchOnStream(
	fn uintptr,
	stream uintptr,
	gridX, gridY, gridZ uint32,
	blockX, blockY, blockZ uint32,
	smemBytes uint32,
	params []unsafe.Pointer,
) error {
	var pPtr uintptr
	if len(params) > 0 {
		pPtr = uintptr(unsafe.Pointer(&params[0]))
	}
	r0, _, _ := d.pLaunch.Call(
		fn,
		uintptr(gridX), uintptr(gridY), uintptr(gridZ),
		uintptr(blockX), uintptr(blockY), uintptr(blockZ),
		uintptr(smemBytes),
		stream,
		pPtr,
		0,
	)
	if r0 != 0 {
		return fmt.Errorf("cuLaunchKernel failed: rc=%d", r0)
	}
	return nil
}

func (d *NativeDriver) Sync() error {
	r0, _, _ := d.pCtxSync.Call()
	if r0 != 0 {
		return fmt.Errorf("cuCtxSynchronize failed: rc=%d", r0)
	}
	return nil
}

// ---------------------------------------------------------------------------
// CUDA Streams & Graphs (CUDAGraph capture & replay via nvcuda.dll)
// ---------------------------------------------------------------------------

func (d *NativeDriver) CreateStream() (uintptr, error) {
	var stream uintptr
	r0, _, _ := d.pStreamCreate.Call(uintptr(unsafe.Pointer(&stream)), 1) // CU_STREAM_NON_BLOCKING
	if r0 != 0 {
		return 0, fmt.Errorf("cuStreamCreate failed: rc=%d", r0)
	}
	return stream, nil
}

func (d *NativeDriver) DestroyStream(stream uintptr) {
	if stream != 0 {
		_, _, _ = d.pStreamDestroy.Call(stream)
	}
}

func (d *NativeDriver) StreamSync(stream uintptr) error {
	r0, _, _ := d.pStreamSync.Call(stream)
	if r0 != 0 {
		return fmt.Errorf("cuStreamSynchronize failed: rc=%d", r0)
	}
	return nil
}

func (d *NativeDriver) CreateEvent() (uintptr, error) {
	var ev uintptr
	const cuEventDisableTiming = 2
	r0, _, _ := d.pEventCreate.Call(uintptr(unsafe.Pointer(&ev)), uintptr(cuEventDisableTiming))
	if r0 != 0 {
		return 0, fmt.Errorf("cuEventCreate failed: rc=%d", r0)
	}
	return ev, nil
}

func (d *NativeDriver) DestroyEvent(ev uintptr) {
	if ev != 0 {
		_, _, _ = d.pEventDestroy.Call(ev)
	}
}

func (d *NativeDriver) EventRecord(ev, stream uintptr) error {
	r0, _, _ := d.pEventRecord.Call(ev, stream)
	if r0 != 0 {
		return fmt.Errorf("cuEventRecord failed: rc=%d", r0)
	}
	return nil
}

func (d *NativeDriver) StreamWaitEvent(stream, ev uintptr) error {
	r0, _, _ := d.pStreamWaitEvent.Call(stream, ev, 0)
	if r0 != 0 {
		return fmt.Errorf("cuStreamWaitEvent failed: rc=%d", r0)
	}
	return nil
}

func (d *NativeDriver) BeginCapture(stream uintptr) error {
	r0, _, _ := d.pBeginCapture.Call(stream, 0) // CU_STREAM_CAPTURE_MODE_GLOBAL
	if r0 != 0 {
		return fmt.Errorf("cuStreamBeginCapture_v2 failed: rc=%d", r0)
	}
	return nil
}

func (d *NativeDriver) EndCapture(stream uintptr) (uintptr, error) {
	var graph uintptr
	r0, _, _ := d.pEndCapture.Call(stream, uintptr(unsafe.Pointer(&graph)))
	if r0 != 0 {
		return 0, fmt.Errorf("cuStreamEndCapture failed: rc=%d", r0)
	}
	return graph, nil
}

func (d *NativeDriver) GraphInstantiate(graph uintptr) (uintptr, error) {
	var exec uintptr
	r0, _, _ := d.pGraphInstantiate.Call(uintptr(unsafe.Pointer(&exec)), graph, 0)
	if r0 != 0 {
		return 0, fmt.Errorf("cuGraphInstantiateWithFlags failed: rc=%d", r0)
	}
	return exec, nil
}

func (d *NativeDriver) GraphLaunch(graphExec uintptr, stream uintptr) error {
	r0, _, _ := d.pGraphLaunch.Call(graphExec, stream)
	if r0 != 0 {
		return fmt.Errorf("cuGraphLaunch failed: rc=%d", r0)
	}
	return nil
}

func (d *NativeDriver) GraphExecDestroy(graphExec uintptr) {
	if graphExec != 0 {
		_, _, _ = d.pGraphExecDestroy.Call(graphExec)
	}
}

func (d *NativeDriver) GraphDestroy(graph uintptr) {
	if graph != 0 {
		_, _, _ = d.pGraphDestroy.Call(graph)
	}
}

// CompileAndLoadCU compiles a `.cu` CUDA C++ kernel string via NVRTC into PTX and loads it onto the GPU.
func (d *NativeDriver) CompileAndLoadCU(cuSource string, name string) (uintptr, error) {
	if d.nvrtcDLL == nil {
		return 0, fmt.Errorf("nvrtc64_120_0.dll not loaded")
	}
	srcBytes := append([]byte(cuSource), 0)
	nameBytes := append([]byte(name), 0)

	var prog uintptr
	r0, _, _ := d.nvrtcDLL.NewProc("nvrtcCreateProgram").Call(
		uintptr(unsafe.Pointer(&prog)),
		uintptr(unsafe.Pointer(&srcBytes[0])),
		uintptr(unsafe.Pointer(&nameBytes[0])),
		0, 0, 0,
	)
	if r0 != 0 {
		return 0, fmt.Errorf("nvrtcCreateProgram failed: rc=%d", r0)
	}
	defer d.nvrtcDLL.NewProc("nvrtcDestroyProgram").Call(uintptr(unsafe.Pointer(&prog)))

	optArch := append([]byte(computeArchFlag(d.smMajor, d.smMinor)), 0)
	optFast := append([]byte("--use_fast_math"), 0)
	opts := [2]uintptr{uintptr(unsafe.Pointer(&optArch[0])), uintptr(unsafe.Pointer(&optFast[0]))}

	r1, _, _ := d.nvrtcDLL.NewProc("nvrtcCompileProgram").Call(prog, 2, uintptr(unsafe.Pointer(&opts[0])))
	if r1 != 0 {
		var logSz uint64
		_, _, _ = d.nvrtcDLL.NewProc("nvrtcGetProgramLogSize").Call(prog, uintptr(unsafe.Pointer(&logSz)))
		logBuf := make([]byte, logSz+1)
		if logSz > 0 {
			_, _, _ = d.nvrtcDLL.NewProc("nvrtcGetProgramLog").Call(prog, uintptr(unsafe.Pointer(&logBuf[0])))
		}
		return 0, fmt.Errorf("nvrtcCompileProgram(%s) failed (rc=%d): %s", name, r1, strings.TrimRight(string(logBuf), "\x00"))
	}

	var ptxSz uint64
	r2, _, _ := d.nvrtcDLL.NewProc("nvrtcGetPTXSize").Call(prog, uintptr(unsafe.Pointer(&ptxSz)))
	if r2 != 0 || ptxSz == 0 {
		return 0, fmt.Errorf("nvrtcGetPTXSize failed: rc=%d", r2)
	}
	ptxBuf := make([]byte, ptxSz)
	r3, _, _ := d.nvrtcDLL.NewProc("nvrtcGetPTX").Call(prog, uintptr(unsafe.Pointer(&ptxBuf[0])))
	if r3 != 0 {
		return 0, fmt.Errorf("nvrtcGetPTX failed: rc=%d", r3)
	}

	var mod uintptr
	r4, _, _ := d.cudaDLL.NewProc("cuModuleLoadData").Call(uintptr(unsafe.Pointer(&mod)), uintptr(unsafe.Pointer(&ptxBuf[0])))
	if r4 != 0 {
		return 0, fmt.Errorf("cuModuleLoadData(%s) failed: rc=%d", name, r4)
	}
	return mod, nil
}

func (d *NativeDriver) UnloadModule(mod uintptr) {
	if mod != 0 {
		_, _, _ = d.cudaDLL.NewProc("cuModuleUnload").Call(mod)
	}
}

func (d *NativeDriver) Close() {
	if d.ctx != 0 {
		_, _, _ = d.cudaDLL.NewProc("cuDevicePrimaryCtxRelease_v2").Call(uintptr(d.device))
		d.ctx = 0
	}
}
