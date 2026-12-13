// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

//go:build linux && cgo

package cuda

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>

typedef int (*fn_cuInit)(unsigned int);
typedef int (*fn_cuDeviceGet)(int*, int);
typedef int (*fn_cuDeviceGetName)(char*, int, int);
typedef int (*fn_cuDeviceGetAttribute)(int*, int, int);
typedef int (*fn_cuDevicePrimaryCtxRetain)(void**, int);
typedef int (*fn_cuDevicePrimaryCtxRelease)(int);
typedef int (*fn_cuCtxSetCurrent)(void*);
typedef int (*fn_cuCtxSynchronize)(void);
typedef int (*fn_cuMemGetInfo)(size_t*, size_t*);
typedef int (*fn_cuMemAlloc)(uint64_t*, size_t);
typedef int (*fn_cuMemFree)(uint64_t);
typedef int (*fn_cuMemsetD8)(uint64_t, unsigned char, size_t);
typedef int (*fn_cuMemcpyHtoD)(uint64_t, const void*, size_t);
typedef int (*fn_cuMemcpyHtoDAsync)(uint64_t, const void*, size_t, void*);
typedef int (*fn_cuMemcpyDtoH)(void*, uint64_t, size_t);
typedef int (*fn_cuMemcpyDtoHAsync)(void*, uint64_t, size_t, void*);
typedef int (*fn_cuModuleLoadData)(void**, const void*);
typedef int (*fn_cuModuleUnload)(void*);
typedef int (*fn_cuModuleGetFunction)(void**, void*, const char*);
typedef int (*fn_cuFuncGetAttribute)(int*, int, void*);
typedef int (*fn_cuLaunchKernel)(void*, unsigned int, unsigned int, unsigned int,
                                 unsigned int, unsigned int, unsigned int,
                                 unsigned int, void*, void**, void**);
typedef int (*fn_cuStreamCreate)(void**, unsigned int);
typedef int (*fn_cuStreamDestroy)(void*);
typedef int (*fn_cuStreamSynchronize)(void*);
typedef int (*fn_cuStreamWaitEvent)(void*, void*, unsigned int);
typedef int (*fn_cuEventCreate)(void**, unsigned int);
typedef int (*fn_cuEventDestroy)(void*);
typedef int (*fn_cuEventRecord)(void*, void*);
typedef int (*fn_cuStreamBeginCapture)(void*, int);
typedef int (*fn_cuStreamEndCapture)(void*, void**);
typedef int (*fn_cuGraphInstantiateWithFlags)(void**, void*, unsigned long long);
typedef int (*fn_cuGraphLaunch)(void*, void*);
typedef int (*fn_cuGraphExecDestroy)(void*);
typedef int (*fn_cuGraphDestroy)(void*);

typedef int (*fn_nvrtcCreateProgram)(void**, const char*, const char*, int, const char**, const char**);
typedef int (*fn_nvrtcDestroyProgram)(void**);
typedef int (*fn_nvrtcCompileProgram)(void*, int, const char**);
typedef int (*fn_nvrtcGetProgramLogSize)(void*, size_t*);
typedef int (*fn_nvrtcGetProgramLog)(void*, char*);
typedef int (*fn_nvrtcGetPTXSize)(void*, size_t*);
typedef int (*fn_nvrtcGetPTX)(void*, char*);

static void* hpkia_dlopen(const char* path, int global) {
    return dlopen(path, RTLD_NOW | (global ? RTLD_GLOBAL : RTLD_LOCAL));
}

static int c_cuInit(void* f) { return ((fn_cuInit)f)(0); }
static int c_cuDeviceGet(void* f, int* dev, int ord) { return ((fn_cuDeviceGet)f)(dev, ord); }
static int c_cuDeviceGetName(void* f, char* name, int len, int dev) { return ((fn_cuDeviceGetName)f)(name, len, dev); }
static int c_cuDeviceGetAttribute(void* f, int* pi, int attr, int dev) { return ((fn_cuDeviceGetAttribute)f)(pi, attr, dev); }
static int c_cuDevicePrimaryCtxRetain(void* f, void** ctx, int dev) { return ((fn_cuDevicePrimaryCtxRetain)f)(ctx, dev); }
static int c_cuDevicePrimaryCtxRelease(void* f, int dev) { return ((fn_cuDevicePrimaryCtxRelease)f)(dev); }
static int c_cuCtxSetCurrent(void* f, void* ctx) { return ((fn_cuCtxSetCurrent)f)(ctx); }
static int c_cuCtxSynchronize(void* f) { return ((fn_cuCtxSynchronize)f)(); }
static int c_cuMemGetInfo(void* f, size_t* free_b, size_t* tot_b) { return ((fn_cuMemGetInfo)f)(free_b, tot_b); }
static int c_cuMemAlloc(void* f, uint64_t* ptr, size_t sz) { return ((fn_cuMemAlloc)f)(ptr, sz); }
static int c_cuMemFree(void* f, uint64_t ptr) { return ((fn_cuMemFree)f)(ptr); }
static int c_cuMemsetD8(void* f, uint64_t dst, unsigned char v, size_t n) { return ((fn_cuMemsetD8)f)(dst, v, n); }
static int c_cuMemcpyHtoD(void* f, uint64_t dst, const void* src, size_t n) { return ((fn_cuMemcpyHtoD)f)(dst, src, n); }
static int c_cuMemcpyHtoDAsync(void* f, uint64_t dst, const void* src, size_t n, void* st) { return ((fn_cuMemcpyHtoDAsync)f)(dst, src, n, st); }
static int c_cuMemcpyDtoH(void* f, void* dst, uint64_t src, size_t n) { return ((fn_cuMemcpyDtoH)f)(dst, src, n); }
static int c_cuMemcpyDtoHAsync(void* f, void* dst, uint64_t src, size_t n, void* st) { return ((fn_cuMemcpyDtoHAsync)f)(dst, src, n, st); }
static int c_cuModuleLoadData(void* f, void** mod, const void* ptx) { return ((fn_cuModuleLoadData)f)(mod, ptx); }
static int c_cuModuleUnload(void* f, void* mod) { return ((fn_cuModuleUnload)f)(mod); }
static int c_cuModuleGetFunction(void* f, void** fn, void* mod, const char* name) { return ((fn_cuModuleGetFunction)f)(fn, mod, name); }
static int c_cuFuncGetAttribute(void* f, int* pi, int attr, void* fn) { return ((fn_cuFuncGetAttribute)f)(pi, attr, fn); }
static int c_cuLaunchKernel(void* f, void* fn,
                            unsigned int gx, unsigned int gy, unsigned int gz,
                            unsigned int bx, unsigned int by, unsigned int bz,
                            unsigned int smem, void* stream, uintptr_t* params) {
    return ((fn_cuLaunchKernel)f)(fn, gx, gy, gz, bx, by, bz, smem, stream, (void**)params, NULL);
}
static int c_cuStreamCreate(void* f, void** st, unsigned int flags) { return ((fn_cuStreamCreate)f)(st, flags); }
static int c_cuStreamDestroy(void* f, void* st) { return ((fn_cuStreamDestroy)f)(st); }
static int c_cuStreamSynchronize(void* f, void* st) { return ((fn_cuStreamSynchronize)f)(st); }
static int c_cuStreamWaitEvent(void* f, void* st, void* ev, unsigned int flags) { return ((fn_cuStreamWaitEvent)f)(st, ev, flags); }
static int c_cuEventCreate(void* f, void** ev, unsigned int flags) { return ((fn_cuEventCreate)f)(ev, flags); }
static int c_cuEventDestroy(void* f, void* ev) { return ((fn_cuEventDestroy)f)(ev); }
static int c_cuEventRecord(void* f, void* ev, void* st) { return ((fn_cuEventRecord)f)(ev, st); }
static int c_cuStreamBeginCapture(void* f, void* st, int mode) { return ((fn_cuStreamBeginCapture)f)(st, mode); }
static int c_cuStreamEndCapture(void* f, void* st, void** g) { return ((fn_cuStreamEndCapture)f)(st, g); }
static int c_cuGraphInstantiate(void* f, void** exec, void* g) { return ((fn_cuGraphInstantiateWithFlags)f)(exec, g, 0); }
static int c_cuGraphLaunch(void* f, void* exec, void* st) { return ((fn_cuGraphLaunch)f)(exec, st); }
static int c_cuGraphExecDestroy(void* f, void* exec) { return ((fn_cuGraphExecDestroy)f)(exec); }
static int c_cuGraphDestroy(void* f, void* g) { return ((fn_cuGraphDestroy)f)(g); }

static int c_nvrtcCreateProgram(void* f, void** prog, const char* src, const char* name) {
    return ((fn_nvrtcCreateProgram)f)(prog, src, name, 0, NULL, NULL);
}
static int c_nvrtcDestroyProgram(void* f, void** prog) { return ((fn_nvrtcDestroyProgram)f)(prog); }
static int c_nvrtcCompileProgram2(void* f, void* prog, const char* opt0, const char* opt1) {
    const char* opts[2] = { opt0, opt1 };
    return ((fn_nvrtcCompileProgram)f)(prog, 2, opts);
}
static int c_nvrtcGetProgramLogSize(void* f, void* prog, size_t* sz) { return ((fn_nvrtcGetProgramLogSize)f)(prog, sz); }
static int c_nvrtcGetProgramLog(void* f, void* prog, char* buf) { return ((fn_nvrtcGetProgramLog)f)(prog, buf); }
static int c_nvrtcGetPTXSize(void* f, void* prog, size_t* sz) { return ((fn_nvrtcGetPTXSize)f)(prog, sz); }
static int c_nvrtcGetPTX(void* f, void* prog, char* buf) { return ((fn_nvrtcGetPTX)f)(prog, buf); }
*/
import "C"

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"unsafe"
)

// NativeDriver binds directly to Linux `libcuda.so.1`, `libnvrtc.so.12` and optional `libcublas.so.12` via dlopen.
type NativeDriver struct {
	cudaLib   unsafe.Pointer
	nvrtcLib  unsafe.Pointer
	cublasLib unsafe.Pointer
	device    int32
	ctx       unsafe.Pointer
	smMajor   int
	smMinor   int

	pDevName          unsafe.Pointer
	pCtxRelease       unsafe.Pointer
	pMemGetInfo       unsafe.Pointer
	pMemAlloc         unsafe.Pointer
	pMemFree          unsafe.Pointer
	pMemsetD8         unsafe.Pointer
	pMemcpyHtoD       unsafe.Pointer
	pMemcpyHtoDAsync  unsafe.Pointer
	pMemcpyDtoH       unsafe.Pointer
	pMemcpyDtoHAsync  unsafe.Pointer
	pModLoadData      unsafe.Pointer
	pModUnload        unsafe.Pointer
	pModGetFunc       unsafe.Pointer
	pFuncGetAttr      unsafe.Pointer
	pLaunch           unsafe.Pointer
	pCtxSync          unsafe.Pointer
	pStreamCreate     unsafe.Pointer
	pStreamDestroy    unsafe.Pointer
	pStreamSync       unsafe.Pointer
	pStreamWaitEvent  unsafe.Pointer
	pEventCreate      unsafe.Pointer
	pEventDestroy     unsafe.Pointer
	pEventRecord      unsafe.Pointer
	pBeginCapture     unsafe.Pointer
	pEndCapture       unsafe.Pointer
	pGraphInstantiate unsafe.Pointer
	pGraphLaunch      unsafe.Pointer
	pGraphExecDestroy unsafe.Pointer
	pGraphDestroy     unsafe.Pointer
}

func dlopenFirst(candidates []string, global bool) unsafe.Pointer {
	g := C.int(0)
	if global {
		g = 1
	}
	for _, path := range candidates {
		if path == "" {
			continue
		}
		cs := C.CString(path)
		h := C.hpkia_dlopen(cs, g)
		C.free(unsafe.Pointer(cs))
		if h != nil {
			return h
		}
	}
	return nil
}

func dlsym(lib unsafe.Pointer, sym string) unsafe.Pointer {
	cs := C.CString(sym)
	p := C.dlsym(lib, cs)
	C.free(unsafe.Pointer(cs))
	return p
}

func Open(libDir string) (*NativeDriver, error) {
	runtime.LockOSThread()
	cudaLib := dlopenFirst([]string{"libcuda.so.1", "libcuda.so"}, false)
	if cudaLib == nil {
		return nil, fmt.Errorf("dlopen libcuda.so.1 failed")
	}

	if rc := C.c_cuInit(dlsym(cudaLib, "cuInit")); rc != 0 {
		return nil, fmt.Errorf("cuInit failed: rc=%d", int(rc))
	}
	var dev C.int
	if rc := C.c_cuDeviceGet(dlsym(cudaLib, "cuDeviceGet"), &dev, 0); rc != 0 {
		return nil, fmt.Errorf("cuDeviceGet(0) failed: rc=%d", int(rc))
	}
	var ctx unsafe.Pointer
	if rc := C.c_cuDevicePrimaryCtxRetain(dlsym(cudaLib, "cuDevicePrimaryCtxRetain"), &ctx, dev); rc != 0 {
		return nil, fmt.Errorf("cuDevicePrimaryCtxRetain failed: rc=%d", int(rc))
	}
	if rc := C.c_cuCtxSetCurrent(dlsym(cudaLib, "cuCtxSetCurrent"), ctx); rc != 0 {
		return nil, fmt.Errorf("cuCtxSetCurrent failed: rc=%d", int(rc))
	}

	var smMaj, smMin C.int
	pAttr := dlsym(cudaLib, "cuDeviceGetAttribute")
	if pAttr != nil {
		C.c_cuDeviceGetAttribute(pAttr, &smMaj, 75, dev)
		C.c_cuDeviceGetAttribute(pAttr, &smMin, 76, dev)
	}
	if smMaj <= 0 {
		smMaj, smMin = 8, 9
	}

	// Build candidate lists for libnvrtc & libcublas (explicit libDir, env vars, then standard CUDA/Linux paths)
	nvrtcCands := []string{}
	cublasCands := []string{}
	addLibDir := func(d string) {
		if d == "" {
			return
		}
		nvrtcCands = append(nvrtcCands, filepath.Join(d, "libnvrtc.so.12"), filepath.Join(d, "libnvrtc.so.13"), filepath.Join(d, "libnvrtc.so"))
		cublasCands = append(cublasCands, filepath.Join(d, "libcublas.so.12"), filepath.Join(d, "libcublas.so.13"), filepath.Join(d, "libcublas.so"))
	}
	addLibDir(libDir)
	addLibDir(os.Getenv("HPKIA_CUDA_DIR"))
	if ch := os.Getenv("CUDA_HOME"); ch != "" {
		addLibDir(filepath.Join(ch, "lib64"))
	}
	if cp := os.Getenv("CUDA_PATH"); cp != "" {
		addLibDir(filepath.Join(cp, "lib64"))
	}
	stdDirs := []string{"/usr/local/cuda/lib64", "/usr/local/cuda-12/lib64", "/usr/local/cuda-13/lib64", "/usr/lib/x86_64-linux-gnu"}
	for _, sd := range stdDirs {
		if _, err := os.Stat(sd); err == nil {
			addLibDir(sd)
		}
	}
	nvrtcCands = append(nvrtcCands, "libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so")
	cublasCands = append(cublasCands, "libcublas.so.12", "libcublas.so.13", "libcublas.so")

	nvrtcLib := dlopenFirst(nvrtcCands, true)
	cublasLib := dlopenFirst(cublasCands, true)

	return &NativeDriver{
		cudaLib:           cudaLib,
		nvrtcLib:          nvrtcLib,
		cublasLib:         cublasLib,
		device:            int32(dev),
		ctx:               ctx,
		smMajor:           int(smMaj),
		smMinor:           int(smMin),
		pDevName:          dlsym(cudaLib, "cuDeviceGetName"),
		pCtxRelease:       dlsym(cudaLib, "cuDevicePrimaryCtxRelease_v2"),
		pMemGetInfo:       dlsym(cudaLib, "cuMemGetInfo_v2"),
		pMemAlloc:         dlsym(cudaLib, "cuMemAlloc_v2"),
		pMemFree:          dlsym(cudaLib, "cuMemFree_v2"),
		pMemsetD8:         dlsym(cudaLib, "cuMemsetD8_v2"),
		pMemcpyHtoD:       dlsym(cudaLib, "cuMemcpyHtoD_v2"),
		pMemcpyHtoDAsync:  dlsym(cudaLib, "cuMemcpyHtoDAsync_v2"),
		pMemcpyDtoH:       dlsym(cudaLib, "cuMemcpyDtoH_v2"),
		pMemcpyDtoHAsync:  dlsym(cudaLib, "cuMemcpyDtoHAsync_v2"),
		pModLoadData:      dlsym(cudaLib, "cuModuleLoadData"),
		pModUnload:        dlsym(cudaLib, "cuModuleUnload"),
		pModGetFunc:       dlsym(cudaLib, "cuModuleGetFunction"),
		pFuncGetAttr:      dlsym(cudaLib, "cuFuncGetAttribute"),
		pLaunch:           dlsym(cudaLib, "cuLaunchKernel"),
		pCtxSync:          dlsym(cudaLib, "cuCtxSynchronize"),
		pStreamCreate:     dlsym(cudaLib, "cuStreamCreate"),
		pStreamDestroy:    dlsym(cudaLib, "cuStreamDestroy_v2"),
		pStreamSync:       dlsym(cudaLib, "cuStreamSynchronize"),
		pStreamWaitEvent:  dlsym(cudaLib, "cuStreamWaitEvent"),
		pEventCreate:      dlsym(cudaLib, "cuEventCreate"),
		pEventDestroy:     dlsym(cudaLib, "cuEventDestroy_v2"),
		pEventRecord:      dlsym(cudaLib, "cuEventRecord"),
		pBeginCapture:     dlsym(cudaLib, "cuStreamBeginCapture_v2"),
		pEndCapture:       dlsym(cudaLib, "cuStreamEndCapture"),
		pGraphInstantiate: dlsym(cudaLib, "cuGraphInstantiateWithFlags"),
		pGraphLaunch:      dlsym(cudaLib, "cuGraphLaunch"),
		pGraphExecDestroy: dlsym(cudaLib, "cuGraphExecDestroy"),
		pGraphDestroy:     dlsym(cudaLib, "cuGraphDestroy"),
	}, nil
}

func (d *NativeDriver) DeviceInfo() (name string, freeMB int, totalMB int, err error) {
	var buf [256]C.char
	if rc := C.c_cuDeviceGetName(d.pDevName, &buf[0], 256, C.int(d.device)); rc != 0 {
		return "", 0, 0, fmt.Errorf("cuDeviceGetName failed: %d", int(rc))
	}
	name = C.GoString(&buf[0])
	var freeB, totB C.size_t
	if rc := C.c_cuMemGetInfo(d.pMemGetInfo, &freeB, &totB); rc != 0 {
		return name, 0, 0, fmt.Errorf("cuMemGetInfo_v2 failed: %d", int(rc))
	}
	return name, int(uint64(freeB) / (1024 * 1024)), int(uint64(totB) / (1024 * 1024)), nil
}

func (d *NativeDriver) Alloc(nbytes uint64) (DevPtr, error) {
	if nbytes == 0 {
		nbytes = 16
	}
	var ptr C.uint64_t
	if rc := C.c_cuMemAlloc(d.pMemAlloc, &ptr, C.size_t(nbytes)); rc != 0 {
		return 0, fmt.Errorf("cuMemAlloc_v2(%d) failed: rc=%d", nbytes, int(rc))
	}
	return DevPtr(ptr), nil
}

func (d *NativeDriver) Free(ptr DevPtr) {
	if ptr != 0 {
		C.c_cuMemFree(d.pMemFree, C.uint64_t(ptr))
	}
}

func (d *NativeDriver) MemsetZero(dst DevPtr, nbytes uint64) error {
	if dst == 0 || nbytes == 0 {
		return nil
	}
	if rc := C.c_cuMemsetD8(d.pMemsetD8, C.uint64_t(dst), 0, C.size_t(nbytes)); rc != 0 {
		return fmt.Errorf("cuMemsetD8_v2(%d) failed: rc=%d", nbytes, int(rc))
	}
	return nil
}

func (d *NativeDriver) MemcpyHtoD(dst DevPtr, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	if rc := C.c_cuMemcpyHtoD(d.pMemcpyHtoD, C.uint64_t(dst), unsafe.Pointer(&src[0]), C.size_t(len(src))); rc != 0 {
		return fmt.Errorf("cuMemcpyHtoD_v2(%d) failed: rc=%d", len(src), int(rc))
	}
	return nil
}

func (d *NativeDriver) MemcpyHtoDAsync(dst DevPtr, src []byte, stream uintptr) error {
	if len(src) == 0 {
		return nil
	}
	if rc := C.c_cuMemcpyHtoDAsync(d.pMemcpyHtoDAsync, C.uint64_t(dst), unsafe.Pointer(&src[0]), C.size_t(len(src)), unsafe.Pointer(stream)); rc != 0 {
		return fmt.Errorf("cuMemcpyHtoDAsync_v2(%d) failed: rc=%d", len(src), int(rc))
	}
	return nil
}

func (d *NativeDriver) MemcpyDtoH(dst []byte, src DevPtr) error {
	if len(dst) == 0 {
		return nil
	}
	if rc := C.c_cuMemcpyDtoH(d.pMemcpyDtoH, unsafe.Pointer(&dst[0]), C.uint64_t(src), C.size_t(len(dst))); rc != 0 {
		return fmt.Errorf("cuMemcpyDtoH_v2(%d) failed: rc=%d", len(dst), int(rc))
	}
	return nil
}

func (d *NativeDriver) MemcpyDtoHAsync(dst []byte, src DevPtr, stream uintptr) error {
	if len(dst) == 0 {
		return nil
	}
	if rc := C.c_cuMemcpyDtoHAsync(d.pMemcpyDtoHAsync, unsafe.Pointer(&dst[0]), C.uint64_t(src), C.size_t(len(dst)), unsafe.Pointer(stream)); rc != 0 {
		return fmt.Errorf("cuMemcpyDtoHAsync_v2(%d) failed: rc=%d", len(dst), int(rc))
	}
	return nil
}

func (d *NativeDriver) GetFunction(mod uintptr, name string) (uintptr, error) {
	cs := C.CString(name)
	defer C.free(unsafe.Pointer(cs))
	var fn unsafe.Pointer
	if rc := C.c_cuModuleGetFunction(d.pModGetFunc, &fn, unsafe.Pointer(mod), cs); rc != 0 {
		return 0, fmt.Errorf("cuModuleGetFunction(%s) failed: rc=%d", name, int(rc))
	}
	return uintptr(fn), nil
}

func (d *NativeDriver) FuncNumRegs(fn uintptr) (int, error) {
	var regs C.int
	if rc := C.c_cuFuncGetAttribute(d.pFuncGetAttr, &regs, 4, unsafe.Pointer(fn)); rc != 0 {
		return 0, fmt.Errorf("cuFuncGetAttribute(NUM_REGS) failed: rc=%d", int(rc))
	}
	return int(regs), nil
}

func (d *NativeDriver) FuncLocalBytes(fn uintptr) (int, error) {
	var lb C.int
	if rc := C.c_cuFuncGetAttribute(d.pFuncGetAttr, &lb, 3, unsafe.Pointer(fn)); rc != 0 {
		return 0, fmt.Errorf("cuFuncGetAttribute(LOCAL_SIZE_BYTES) failed: rc=%d", int(rc))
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
	// Convert to []C.uintptr_t so Go's cgo pointer checker sees zero Go-pointer-to-Go-pointer,
	// while keeping `params` alive across the synchronous C call.
	var stackPtrs [32]C.uintptr_t
	var pPtr *C.uintptr_t
	if len(params) > 0 {
		var slice []C.uintptr_t
		if len(params) <= len(stackPtrs) {
			slice = stackPtrs[:len(params)]
		} else {
			slice = make([]C.uintptr_t, len(params))
		}
		for i, p := range params {
			slice[i] = C.uintptr_t(uintptr(p))
		}
		pPtr = &slice[0]
	}
	rc := C.c_cuLaunchKernel(
		d.pLaunch, unsafe.Pointer(fn),
		C.uint(gridX), C.uint(gridY), C.uint(gridZ),
		C.uint(blockX), C.uint(blockY), C.uint(blockZ),
		C.uint(smemBytes), unsafe.Pointer(stream), pPtr,
	)
	runtime.KeepAlive(params)
	if rc != 0 {
		return fmt.Errorf("cuLaunchKernel failed: rc=%d", int(rc))
	}
	return nil
}

func (d *NativeDriver) Sync() error {
	if rc := C.c_cuCtxSynchronize(d.pCtxSync); rc != 0 {
		return fmt.Errorf("cuCtxSynchronize failed: rc=%d", int(rc))
	}
	return nil
}

func (d *NativeDriver) CreateStream() (uintptr, error) {
	var st unsafe.Pointer
	if rc := C.c_cuStreamCreate(d.pStreamCreate, &st, 1); rc != 0 {
		return 0, fmt.Errorf("cuStreamCreate failed: rc=%d", int(rc))
	}
	return uintptr(st), nil
}

func (d *NativeDriver) DestroyStream(stream uintptr) {
	if stream != 0 {
		C.c_cuStreamDestroy(d.pStreamDestroy, unsafe.Pointer(stream))
	}
}

func (d *NativeDriver) StreamSync(stream uintptr) error {
	if rc := C.c_cuStreamSynchronize(d.pStreamSync, unsafe.Pointer(stream)); rc != 0 {
		return fmt.Errorf("cuStreamSynchronize failed: rc=%d", int(rc))
	}
	return nil
}

func (d *NativeDriver) CreateEvent() (uintptr, error) {
	var ev unsafe.Pointer
	if rc := C.c_cuEventCreate(d.pEventCreate, &ev, 2); rc != 0 {
		return 0, fmt.Errorf("cuEventCreate failed: rc=%d", int(rc))
	}
	return uintptr(ev), nil
}

func (d *NativeDriver) DestroyEvent(ev uintptr) {
	if ev != 0 {
		C.c_cuEventDestroy(d.pEventDestroy, unsafe.Pointer(ev))
	}
}

func (d *NativeDriver) EventRecord(ev, stream uintptr) error {
	if rc := C.c_cuEventRecord(d.pEventRecord, unsafe.Pointer(ev), unsafe.Pointer(stream)); rc != 0 {
		return fmt.Errorf("cuEventRecord failed: rc=%d", int(rc))
	}
	return nil
}

func (d *NativeDriver) StreamWaitEvent(stream, ev uintptr) error {
	if rc := C.c_cuStreamWaitEvent(d.pStreamWaitEvent, unsafe.Pointer(stream), unsafe.Pointer(ev), 0); rc != 0 {
		return fmt.Errorf("cuStreamWaitEvent failed: rc=%d", int(rc))
	}
	return nil
}

func (d *NativeDriver) BeginCapture(stream uintptr) error {
	if rc := C.c_cuStreamBeginCapture(d.pBeginCapture, unsafe.Pointer(stream), 0); rc != 0 {
		return fmt.Errorf("cuStreamBeginCapture_v2 failed: rc=%d", int(rc))
	}
	return nil
}

func (d *NativeDriver) EndCapture(stream uintptr) (uintptr, error) {
	var g unsafe.Pointer
	if rc := C.c_cuStreamEndCapture(d.pEndCapture, unsafe.Pointer(stream), &g); rc != 0 {
		return 0, fmt.Errorf("cuStreamEndCapture failed: rc=%d", int(rc))
	}
	return uintptr(g), nil
}

func (d *NativeDriver) GraphInstantiate(graph uintptr) (uintptr, error) {
	var exec unsafe.Pointer
	if rc := C.c_cuGraphInstantiate(d.pGraphInstantiate, &exec, unsafe.Pointer(graph)); rc != 0 {
		return 0, fmt.Errorf("cuGraphInstantiateWithFlags failed: rc=%d", int(rc))
	}
	return uintptr(exec), nil
}

func (d *NativeDriver) GraphLaunch(graphExec uintptr, stream uintptr) error {
	if rc := C.c_cuGraphLaunch(d.pGraphLaunch, unsafe.Pointer(graphExec), unsafe.Pointer(stream)); rc != 0 {
		return fmt.Errorf("cuGraphLaunch failed: rc=%d", int(rc))
	}
	return nil
}

func (d *NativeDriver) GraphExecDestroy(graphExec uintptr) {
	if graphExec != 0 {
		C.c_cuGraphExecDestroy(d.pGraphExecDestroy, unsafe.Pointer(graphExec))
	}
}

func (d *NativeDriver) GraphDestroy(graph uintptr) {
	if graph != 0 {
		C.c_cuGraphDestroy(d.pGraphDestroy, unsafe.Pointer(graph))
	}
}

func (d *NativeDriver) CompileAndLoadCU(cuSource string, name string) (uintptr, error) {
	if d.nvrtcLib == nil {
		return 0, fmt.Errorf("libnvrtc.so.12 not loaded")
	}
	cSrc := C.CString(cuSource)
	defer C.free(unsafe.Pointer(cSrc))
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))

	var prog unsafe.Pointer
	if rc := C.c_nvrtcCreateProgram(dlsym(d.nvrtcLib, "nvrtcCreateProgram"), &prog, cSrc, cName); rc != 0 {
		return 0, fmt.Errorf("nvrtcCreateProgram failed: rc=%d", int(rc))
	}
	defer C.c_nvrtcDestroyProgram(dlsym(d.nvrtcLib, "nvrtcDestroyProgram"), &prog)

	cOpt0 := C.CString(computeArchFlag(d.smMajor, d.smMinor))
	defer C.free(unsafe.Pointer(cOpt0))
	cOpt1 := C.CString("--use_fast_math")
	defer C.free(unsafe.Pointer(cOpt1))

	if rc := C.c_nvrtcCompileProgram2(dlsym(d.nvrtcLib, "nvrtcCompileProgram"), prog, cOpt0, cOpt1); rc != 0 {
		var logSz C.size_t
		C.c_nvrtcGetProgramLogSize(dlsym(d.nvrtcLib, "nvrtcGetProgramLogSize"), prog, &logSz)
		logBuf := make([]byte, int(logSz)+1)
		if logSz > 0 {
			C.c_nvrtcGetProgramLog(dlsym(d.nvrtcLib, "nvrtcGetProgramLog"), prog, (*C.char)(unsafe.Pointer(&logBuf[0])))
		}
		return 0, fmt.Errorf("nvrtcCompileProgram(%s) failed (rc=%d): %s", name, int(rc), strings.TrimRight(string(logBuf), "\x00"))
	}

	var ptxSz C.size_t
	if rc := C.c_nvrtcGetPTXSize(dlsym(d.nvrtcLib, "nvrtcGetPTXSize"), prog, &ptxSz); rc != 0 || ptxSz == 0 {
		return 0, fmt.Errorf("nvrtcGetPTXSize failed: rc=%d", int(rc))
	}
	ptxBuf := make([]byte, int(ptxSz)+1)
	if rc := C.c_nvrtcGetPTX(dlsym(d.nvrtcLib, "nvrtcGetPTX"), prog, (*C.char)(unsafe.Pointer(&ptxBuf[0]))); rc != 0 {
		return 0, fmt.Errorf("nvrtcGetPTX failed: rc=%d", int(rc))
	}

	var mod unsafe.Pointer
	if rc := C.c_cuModuleLoadData(d.pModLoadData, &mod, unsafe.Pointer(&ptxBuf[0])); rc != 0 {
		return 0, fmt.Errorf("cuModuleLoadData(%s) failed: rc=%d", name, int(rc))
	}
	return uintptr(mod), nil
}

func (d *NativeDriver) UnloadModule(mod uintptr) {
	if mod != 0 {
		C.c_cuModuleUnload(d.pModUnload, unsafe.Pointer(mod))
	}
}

func (d *NativeDriver) Close() {
	if d.ctx != nil {
		C.c_cuDevicePrimaryCtxRelease(d.pCtxRelease, C.int(d.device))
		d.ctx = nil
	}
}
