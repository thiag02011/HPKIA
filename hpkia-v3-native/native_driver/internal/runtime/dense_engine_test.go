// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package runtime

import (
	"os"
	"path/filepath"
	goruntime "runtime"
	"testing"

	"hpkia-v3-driver/native_driver/internal/cuda"
)

func findNVRTCLibDir() string {
	if env := os.Getenv("HPKIA_CUDA_DIR"); env != "" {
		return env
	}
	if goruntime.GOOS == "linux" {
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

func TestDenseEngineCompileAndRegisterPressureAudit(t *testing.T) {
	v3Root, _ := filepath.Abs(filepath.Join("..", "..", ".."))
	nvrtcDir := findNVRTCLibDir()

	drv, err := cuda.Open(nvrtcDir)
	if err != nil {
		t.Skipf("CUDA driver unavailable: %v", err)
	}
	defer drv.Close()

	eng, err := NewDenseEngine(drv, v3Root)
	if err != nil {
		if nvrtcDir == "" {
			t.Skipf("NVRTC library unavailable on host PATH/CUDA_PATH: %v", err)
		}
		t.Fatalf("NewDenseEngine compile failed: %v", err)
	}
	defer eng.Close()

	regs := eng.KernelRegReport()
	for name, st := range regs {
		t.Logf("kernel %-16s -> %d regs/thread, %d bytes local spill", name, st.Regs, st.LocalBytes)
		if st.Regs <= 0 {
			t.Errorf("kernel %s returned invalid reg count %d", name, st.Regs)
		}
		if st.Regs > 128 {
			t.Errorf("kernel %s exceeded 128 regs/thread ceiling: %d", name, st.Regs)
		}
		if st.LocalBytes > 0 {
			t.Errorf("kernel %s spilled %d bytes to local memory", name, st.LocalBytes)
		}
	}

	// Verify strict 16-byte alignment on odd-sized upload
	p, err := eng.uploadBytes([]byte{1, 2, 3, 4, 5})
	if err != nil {
		t.Fatalf("uploadBytes(5) failed: %v", err)
	}
	if p&15 != 0 {
		t.Fatalf("pointer 0x%x not 16-byte aligned", p)
	}
}
