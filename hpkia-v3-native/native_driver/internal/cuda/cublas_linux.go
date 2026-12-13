// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

//go:build linux && cgo

package cuda

/*
#include <stdint.h>
#include <stdlib.h>

typedef int (*fn_cublasCreate)(void**);
typedef int (*fn_cublasDestroy)(void*);
typedef int (*fn_cublasSetStream)(void*, void*);
typedef int (*fn_cublasSetWorkspace)(void*, void*, size_t);
typedef int (*fn_cublasGemmEx)(void*, int, int, int, int, int,
                                const void*,
                                const void*, int, int,
                                const void*, int, int,
                                const void*,
                                void*, int, int,
                                int, int);

static int c_cublasCreate(void* f, void** h) { return ((fn_cublasCreate)f)(h); }
static int c_cublasDestroy(void* f, void* h) { return ((fn_cublasDestroy)f)(h); }
static int c_cublasSetStream(void* f, void* h, void* st) { return ((fn_cublasSetStream)f)(h, st); }
static int c_cublasSetWorkspace(void* f, void* h, uint64_t ws, size_t sz) {
    return ((fn_cublasSetWorkspace)f)(h, (void*)(uintptr_t)ws, sz);
}
static int c_cublasGemmEx(void* f, void* h, int opA, int opB, int m, int n, int k,
                          float alpha, uint64_t dA, int typeA, int ldA,
                          uint64_t dB, int typeB, int ldB,
                          float beta, uint64_t dC, int typeC, int ldC,
                          int computeType, int algo) {
    return ((fn_cublasGemmEx)f)(
        h, opA, opB, m, n, k,
        &alpha,
        (const void*)(uintptr_t)dA, typeA, ldA,
        (const void*)(uintptr_t)dB, typeB, ldB,
        &beta,
        (void*)(uintptr_t)dC, typeC, ldC,
        computeType, algo
    );
}
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// CuBLAS wraps `libcublas.so.12` on Linux for Tensor Core BF16 GEMM during batched prefill.
type CuBLAS struct {
	handle        unsafe.Pointer
	pGemmEx       unsafe.Pointer
	pSetStrm      unsafe.Pointer
	pSetWorkspace unsafe.Pointer
	pDestroy      unsafe.Pointer
}

func (d *NativeDriver) NewCuBLAS() (*CuBLAS, error) {
	if d.cublasLib == nil {
		return nil, fmt.Errorf("libcublas.so.12 not loaded")
	}
	var handle unsafe.Pointer
	if rc := C.c_cublasCreate(dlsym(d.cublasLib, "cublasCreate_v2"), &handle); rc != 0 {
		return nil, fmt.Errorf("cublasCreate_v2 failed: rc=%d", int(rc))
	}
	return &CuBLAS{
		handle:        handle,
		pGemmEx:       dlsym(d.cublasLib, "cublasGemmEx"),
		pSetStrm:      dlsym(d.cublasLib, "cublasSetStream_v2"),
		pSetWorkspace: dlsym(d.cublasLib, "cublasSetWorkspace_v2"),
		pDestroy:      dlsym(d.cublasLib, "cublasDestroy_v2"),
	}, nil
}

func (c *CuBLAS) SetStream(stream uintptr) error {
	if rc := C.c_cublasSetStream(c.pSetStrm, c.handle, unsafe.Pointer(stream)); rc != 0 {
		return fmt.Errorf("cublasSetStream_v2 failed: rc=%d", int(rc))
	}
	return nil
}

func (c *CuBLAS) SetWorkspace(workspace DevPtr, sizeBytes uint64) error {
	if c.pSetWorkspace == nil {
		return fmt.Errorf("cublasSetWorkspace_v2 not resolved")
	}
	if rc := C.c_cublasSetWorkspace(c.pSetWorkspace, c.handle, C.uint64_t(workspace), C.size_t(sizeBytes)); rc != 0 {
		return fmt.Errorf("cublasSetWorkspace_v2(%d) failed: rc=%d", sizeBytes, int(rc))
	}
	return nil
}

func (c *CuBLAS) GemmRowMajorBF16(
	S, N, K int32,
	dX DevPtr, ldX int32,
	dW DevPtr, ldW int32,
	dY DevPtr, ldY int32,
	outBF16 bool,
) error {
	cType := C.int(cudaR32F)
	if outBF16 {
		cType = C.int(cudaR16BF)
	}
	rc := C.c_cublasGemmEx(
		c.pGemmEx, c.handle,
		C.int(cublasOpT), C.int(cublasOpN),
		C.int(N), C.int(S), C.int(K),
		C.float(1.0),
		C.uint64_t(dW), C.int(cudaR16BF), C.int(ldW),
		C.uint64_t(dX), C.int(cudaR16BF), C.int(ldX),
		C.float(0.0),
		C.uint64_t(dY), cType, C.int(ldY),
		C.int(cublasCompute32F), C.int(cublasGemmDefaultTnsOp),
	)
	if rc != 0 {
		return fmt.Errorf("cublasGemmEx(S=%d,N=%d,K=%d) failed: rc=%d", S, N, K, int(rc))
	}
	return nil
}

func (c *CuBLAS) Close() {
	if c != nil && c.handle != nil {
		C.c_cublasDestroy(c.pDestroy, c.handle)
		c.handle = nil
	}
}
