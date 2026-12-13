// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package gpuprobe

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"time"

	"hpkia/internal/domain"
)

type Probe struct{}

func New() *Probe {
	return &Probe{}
}

func (p *Probe) Inspect(ctx context.Context) (domain.HardwareSnapshot, error) {
	if snap, ok := inspectNVIDIA(ctx); ok {
		return snap, nil
	}
	if snap, ok := inspectROCm(ctx); ok {
		return snap, nil
	}
	osMode := "linux_cpu"
	if runtime.GOOS == "windows" {
		osMode = "windows_cpu"
	}
	return makeSnapshot("CPU-Only Fallback", domain.VendorCPU, osMode, 0, 0), nil
}

func inspectNVIDIA(ctx context.Context) (domain.HardwareSnapshot, bool) {
	cmd := exec.CommandContext(
		ctx,
		"nvidia-smi",
		"--query-gpu=name,memory.total,memory.free",
		"--format=csv,noheader,nounits",
	)
	var out bytes.Buffer
	cmd.Stdout = &out
	if err := cmd.Run(); err != nil {
		return domain.HardwareSnapshot{}, false
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) == "" {
		return domain.HardwareSnapshot{}, false
	}
	parts := strings.Split(lines[0], ",")
	if len(parts) < 3 {
		return domain.HardwareSnapshot{}, false
	}
	name := strings.TrimSpace(parts[0])
	totalMB, err1 := strconv.Atoi(strings.TrimSpace(parts[1]))
	freeMB, err2 := strconv.Atoi(strings.TrimSpace(parts[2]))
	if err1 != nil || err2 != nil {
		return domain.HardwareSnapshot{}, false
	}
	osMode := "linux_headless"
	if runtime.GOOS == "windows" {
		osMode = "windows_wddm"
	}
	return makeSnapshot(name, domain.VendorNVIDIA, osMode, totalMB, freeMB), true
}

func inspectROCm(ctx context.Context) (domain.HardwareSnapshot, bool) {
	cmd := exec.CommandContext(ctx, "rocm-smi", "--showmeminfo", "vram", "--csv")
	var out bytes.Buffer
	cmd.Stdout = &out
	if err := cmd.Run(); err != nil {
		return domain.HardwareSnapshot{}, false
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) < 2 {
		return domain.HardwareSnapshot{}, false
	}
	parts := strings.Split(lines[1], ",")
	if len(parts) < 3 {
		return domain.HardwareSnapshot{}, false
	}
	totalBytes, err1 := strconv.ParseInt(strings.TrimSpace(parts[1]), 10, 64)
	usedBytes, err2 := strconv.ParseInt(strings.TrimSpace(parts[2]), 10, 64)
	if err1 != nil || err2 != nil {
		return domain.HardwareSnapshot{}, false
	}
	totalMB := int(totalBytes / (1024 * 1024))
	freeMB := int((totalBytes - usedBytes) / (1024 * 1024))
	if freeMB < 0 {
		freeMB = 0
	}
	return makeSnapshot("AMD ROCm GPU", domain.VendorAMD, "linux_rocm", totalMB, freeMB), true
}

func makeSnapshot(name string, vendor domain.GPUVendor, osMode string, totalMB, freeMB int) domain.HardwareSnapshot {
	usableMB := freeMB
	if osMode == "windows_wddm" && usableMB > domain.WDDMSafeReserveMB {
		usableMB -= domain.WDDMSafeReserveMB
	}
	h := sha256.Sum256([]byte(fmt.Sprintf("%s|%s|%s|%d", name, vendor, osMode, totalMB)))
	return domain.HardwareSnapshot{
		ID:           "hw_" + hex.EncodeToString(h[:8]),
		GPUName:      name,
		Vendor:       vendor,
		OSDriverMode: osMode,
		VRAMTotalMB:  totalMB,
		VRAMFreeMB:   freeMB,
		VRAMUsableMB: usableMB,
		DetectedAt:   time.Now().UTC(),
	}
}
