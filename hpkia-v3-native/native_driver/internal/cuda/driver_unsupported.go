// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

//go:build !windows && !(linux && cgo)

package cuda

import (
	"errors"
	"unsafe"
)

var errUnsupportedPlatform = errors.New("CUDA native driver requires Windows (zero-CGO) or Linux with CGO_ENABLED=1")

// NativeDriver stub for unsupported platforms or Linux builds with CGO_ENABLED=0.
type NativeDriver struct{}

// CuBLAS stub for unsupported platforms or Linux builds with CGO_ENABLED=0.
type CuBLAS struct{}

func Open(libDir string) (*NativeDriver, error) { return nil, errUnsupportedPlatform }

func (d *NativeDriver) DeviceInfo() (string, int, int, error)         { return "", 0, 0, errUnsupportedPlatform }
func (d *NativeDriver) Alloc(nbytes uint64) (DevPtr, error)           { return 0, errUnsupportedPlatform }
func (d *NativeDriver) Free(ptr DevPtr)                               {}
func (d *NativeDriver) MemsetZero(dst DevPtr, nbytes uint64) error    { return errUnsupportedPlatform }
func (d *NativeDriver) MemcpyHtoD(dst DevPtr, src []byte) error       { return errUnsupportedPlatform }
func (d *NativeDriver) MemcpyHtoDAsync(DevPtr, []byte, uintptr) error { return errUnsupportedPlatform }
func (d *NativeDriver) MemcpyDtoH(dst []byte, src DevPtr) error       { return errUnsupportedPlatform }
func (d *NativeDriver) MemcpyDtoHAsync([]byte, DevPtr, uintptr) error { return errUnsupportedPlatform }
func (d *NativeDriver) GetFunction(uintptr, string) (uintptr, error)  { return 0, errUnsupportedPlatform }
func (d *NativeDriver) FuncNumRegs(uintptr) (int, error)              { return 0, errUnsupportedPlatform }
func (d *NativeDriver) FuncLocalBytes(uintptr) (int, error)           { return 0, errUnsupportedPlatform }
func (d *NativeDriver) Launch(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, []unsafe.Pointer) error {
	return errUnsupportedPlatform
}
func (d *NativeDriver) LaunchOnStream(uintptr, uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, []unsafe.Pointer) error {
	return errUnsupportedPlatform
}
func (d *NativeDriver) Sync() error                                   { return errUnsupportedPlatform }
func (d *NativeDriver) CreateStream() (uintptr, error)                { return 0, errUnsupportedPlatform }
func (d *NativeDriver) DestroyStream(uintptr)                         {}
func (d *NativeDriver) StreamSync(uintptr) error                      { return errUnsupportedPlatform }
func (d *NativeDriver) CreateEvent() (uintptr, error)                 { return 0, errUnsupportedPlatform }
func (d *NativeDriver) DestroyEvent(uintptr)                          {}
func (d *NativeDriver) EventRecord(uintptr, uintptr) error            { return errUnsupportedPlatform }
func (d *NativeDriver) StreamWaitEvent(uintptr, uintptr) error        { return errUnsupportedPlatform }
func (d *NativeDriver) BeginCapture(uintptr) error                    { return errUnsupportedPlatform }
func (d *NativeDriver) EndCapture(uintptr) (uintptr, error)           { return 0, errUnsupportedPlatform }
func (d *NativeDriver) GraphInstantiate(uintptr) (uintptr, error)     { return 0, errUnsupportedPlatform }
func (d *NativeDriver) GraphLaunch(uintptr, uintptr) error            { return errUnsupportedPlatform }
func (d *NativeDriver) GraphExecDestroy(uintptr)                      {}
func (d *NativeDriver) GraphDestroy(uintptr)                          {}
func (d *NativeDriver) CompileAndLoadCU(string, string) (uintptr, error) {
	return 0, errUnsupportedPlatform
}
func (d *NativeDriver) UnloadModule(uintptr)        {}
func (d *NativeDriver) Close()                      {}
func (d *NativeDriver) NewCuBLAS() (*CuBLAS, error) { return nil, errUnsupportedPlatform }

func (c *CuBLAS) SetStream(uintptr) error       { return errUnsupportedPlatform }
func (c *CuBLAS) SetWorkspace(DevPtr, uint64) error { return errUnsupportedPlatform }
func (c *CuBLAS) GemmRowMajorBF16(int32, int32, int32, DevPtr, int32, DevPtr, int32, DevPtr, int32, bool) error {
	return errUnsupportedPlatform
}
func (c *CuBLAS) Close() {}
