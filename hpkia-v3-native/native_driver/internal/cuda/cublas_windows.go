// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

//go:build windows

package cuda

import (
	"fmt"
	"syscall"
	"unsafe"
)

// CuBLAS wraps `cublas64_12.dll` for Tensor Core BF16 GEMM during batched prefill.
type CuBLAS struct {
	dll           *syscall.LazyDLL
	handle        uintptr
	pGemmEx       *syscall.LazyProc
	pSetStrm      *syscall.LazyProc
	pSetWorkspace *syscall.LazyProc
	pDestroy      *syscall.LazyProc
}

func (d *NativeDriver) NewCuBLAS() (*CuBLAS, error) {
	if d.cublasDLL == nil {
		return nil, fmt.Errorf("cublas64_12.dll not loaded")
	}
	var handle uintptr
	r0, _, _ := d.cublasDLL.NewProc("cublasCreate_v2").Call(uintptr(unsafe.Pointer(&handle)))
	if r0 != 0 {
		return nil, fmt.Errorf("cublasCreate_v2 failed: rc=%d", r0)
	}
	return &CuBLAS{
		dll:           d.cublasDLL,
		handle:        handle,
		pGemmEx:       d.cublasDLL.NewProc("cublasGemmEx"),
		pSetStrm:      d.cublasDLL.NewProc("cublasSetStream_v2"),
		pSetWorkspace: d.cublasDLL.NewProc("cublasSetWorkspace_v2"),
		pDestroy:      d.cublasDLL.NewProc("cublasDestroy_v2"),
	}, nil
}

func (c *CuBLAS) SetStream(stream uintptr) error {
	r0, _, _ := c.pSetStrm.Call(c.handle, stream)
	if r0 != 0 {
		return fmt.Errorf("cublasSetStream_v2 failed: rc=%d", r0)
	}
	return nil
}

// SetWorkspace binds an explicit GPU scratchpad for cuBLAS (e.g. 16-32 MB),
// preventing CUDA 12+ from allocating a large default heuristic pool on WDDM.
func (c *CuBLAS) SetWorkspace(workspace DevPtr, sizeBytes uint64) error {
	if c.pSetWorkspace == nil {
		return fmt.Errorf("cublasSetWorkspace_v2 not resolved")
	}
	r0, _, _ := c.pSetWorkspace.Call(c.handle, uintptr(workspace), uintptr(sizeBytes))
	if r0 != 0 {
		return fmt.Errorf("cublasSetWorkspace_v2(%d) failed: rc=%d", sizeBytes, r0)
	}
	return nil
}

// GemmRowMajorBF16 computes row-major Y[S, N] = X[S, K] @ W[N, K]^T in Tensor Core BF16.
// Output Y may be BF16 (outBF16=true) or FP32 (outBF16=false), with ldOut = N (or row stride in elements).
func (c *CuBLAS) GemmRowMajorBF16(
	S, N, K int32,
	dX DevPtr, ldX int32,
	dW DevPtr, ldW int32,
	dY DevPtr, ldY int32,
	outBF16 bool,
) error {
	alpha := float32(1.0)
	beta := float32(0.0)
	cType := uintptr(cudaR32F)
	if outBF16 {
		cType = uintptr(cudaR16BF)
	}
	// Column-major equivalent: Y^T[N, S] = W[N, K] @ X^T[K, S]
	// A = W^T[K, N] with OpT -> [N, K], lda = ldW (K)
	// B = X^T[K, S] with OpN -> [K, S], ldb = ldX (K)
	// C = Y^T[N, S], ldc = ldY (N)
	r0, _, _ := c.pGemmEx.Call(
		c.handle,
		uintptr(cublasOpT),
		uintptr(cublasOpN),
		uintptr(N),
		uintptr(S),
		uintptr(K),
		uintptr(unsafe.Pointer(&alpha)),
		uintptr(dW), uintptr(cudaR16BF), uintptr(ldW),
		uintptr(dX), uintptr(cudaR16BF), uintptr(ldX),
		uintptr(unsafe.Pointer(&beta)),
		uintptr(dY), cType, uintptr(ldY),
		uintptr(cublasCompute32F),
		uintptr(cublasGemmDefaultTnsOp),
	)
	if r0 != 0 {
		return fmt.Errorf("cublasGemmEx(S=%d,N=%d,K=%d) failed: rc=%d", S, N, K, r0)
	}
	return nil
}

func (c *CuBLAS) Close() {
	if c != nil && c.handle != 0 {
		_, _, _ = c.pDestroy.Call(c.handle)
		c.handle = 0
	}
}
