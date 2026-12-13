// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package gpuprobe

import (
	"context"
	"strings"
	"testing"

	"hpkia/internal/domain"
)

func TestMakeSnapshotWDDMAndLinux(t *testing.T) {
	wddm := makeSnapshot("NVIDIA GeForce RTX 5060", domain.VendorNVIDIA, "windows_wddm", 8151, 6000)
	if !strings.HasPrefix(wddm.ID, "hw_") {
		t.Fatalf("unexpected hw id: %q", wddm.ID)
	}
	if wddm.VRAMUsableMB != 6000-domain.WDDMSafeReserveMB {
		t.Fatalf("expected WDDM reserve deduction, got usable=%d", wddm.VRAMUsableMB)
	}

	// Free VRAM below WDDM reserve must not underflow
	tiny := makeSnapshot("Tiny GPU", domain.VendorNVIDIA, "windows_wddm", 512, 200)
	if tiny.VRAMUsableMB != 200 {
		t.Fatalf("expected no underflow when free <= reserve, got %d", tiny.VRAMUsableMB)
	}

	// Linux headless does not deduct Windows WDDM reserve
	linux := makeSnapshot("NVIDIA L4", domain.VendorNVIDIA, "linux_headless", 24576, 23000)
	if linux.VRAMUsableMB != 23000 {
		t.Fatalf("expected linux usable=23000, got %d", linux.VRAMUsableMB)
	}

	// Deterministic ID for same GPU tuple
	wddm2 := makeSnapshot("NVIDIA GeForce RTX 5060", domain.VendorNVIDIA, "windows_wddm", 8151, 4000)
	if wddm.ID != wddm2.ID {
		t.Fatalf("expected deterministic hardware ID, got %q vs %q", wddm.ID, wddm2.ID)
	}
}

func TestProbeInspectReturnsValidSnapshot(t *testing.T) {
	snap, err := New().Inspect(context.Background())
	if err != nil {
		t.Fatalf("Inspect returned error: %v", err)
	}
	if snap.ID == "" || snap.GPUName == "" || snap.Vendor == "" {
		t.Fatalf("incomplete snapshot: %+v", snap)
	}
}
