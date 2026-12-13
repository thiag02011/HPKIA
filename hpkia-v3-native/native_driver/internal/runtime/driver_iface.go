// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package runtime

import (
	"unsafe"

	"hpkia-v3-driver/native_driver/internal/cuda"
)

// CuBLASAPI abstracts cublas64_12.dll so DenseEngine can be tested with deterministic mocks.
type CuBLASAPI interface {
	SetStream(stream uintptr) error
	GemmRowMajorBF16(
		S, N, K int32,
		dX cuda.DevPtr, ldX int32,
		dW cuda.DevPtr, ldW int32,
		dY cuda.DevPtr, ldY int32,
		outBF16 bool,
	) error
	Close()
}

// DriverAPI abstracts NativeDriver (nvcuda.dll + nvrtc64_120_0.dll + cublas64_12.dll).
type DriverAPI interface {
	DeviceInfo() (name string, freeMB int, totalMB int, err error)
	Alloc(nbytes uint64) (cuda.DevPtr, error)
	Free(ptr cuda.DevPtr)
	MemcpyHtoD(dst cuda.DevPtr, src []byte) error
	MemcpyHtoDAsync(dst cuda.DevPtr, src []byte, stream uintptr) error
	MemcpyDtoHAsync(dst []byte, src cuda.DevPtr, stream uintptr) error
	CompileAndLoadCU(cuSource string, name string) (uintptr, error)
	UnloadModule(mod uintptr)
	GetFunction(mod uintptr, name string) (uintptr, error)
	FuncNumRegs(fn uintptr) (int, error)
	FuncLocalBytes(fn uintptr) (int, error)
	LaunchOnStream(
		fn uintptr,
		stream uintptr,
		gridX, gridY, gridZ uint32,
		blockX, blockY, blockZ uint32,
		smemBytes uint32,
		params []unsafe.Pointer,
	) error
	CreateStream() (uintptr, error)
	DestroyStream(stream uintptr)
	StreamSync(stream uintptr) error
	CreateEvent() (uintptr, error)
	DestroyEvent(ev uintptr)
	EventRecord(ev, stream uintptr) error
	StreamWaitEvent(stream, ev uintptr) error
	BeginCapture(stream uintptr) error
	EndCapture(stream uintptr) (uintptr, error)
	GraphInstantiate(graph uintptr) (uintptr, error)
	GraphLaunch(graphExec uintptr, stream uintptr) error
	GraphExecDestroy(graphExec uintptr)
	GraphDestroy(graph uintptr)
	NewCuBLASAPI() (CuBLASAPI, error)
}

type nativeDriverAdapter struct {
	*cuda.NativeDriver
}

func (a nativeDriverAdapter) NewCuBLASAPI() (CuBLASAPI, error) {
	return a.NativeDriver.NewCuBLAS()
}
