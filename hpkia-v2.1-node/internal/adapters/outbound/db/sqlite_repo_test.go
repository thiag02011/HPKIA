// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package db

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"hpkia/internal/domain"
)

func TestOpenSQLiteFileWALAndConstraints(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "nested", "catalog.db")
	store, err := OpenSQLite(dbPath)
	if err != nil {
		t.Fatalf("OpenSQLite file: %v", err)
	}
	defer store.Close()

	var mode string
	if err := store.db.QueryRow("PRAGMA journal_mode;").Scan(&mode); err != nil {
		t.Fatal(err)
	}
	if mode != "wal" {
		t.Fatalf("expected WAL journal mode, got %q", mode)
	}
}

func TestSQLiteStoreFullLifecycleAndEdgeCases(t *testing.T) {
	store, err := OpenSQLite(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	ctx := context.Background()

	// 1. Hardware insert & conflict upsert
	hw := domain.HardwareSnapshot{
		ID:           "hw_1",
		GPUName:      "RTX 5060",
		Vendor:       domain.VendorNVIDIA,
		OSDriverMode: "windows_wddm",
		VRAMTotalMB:  8151,
		VRAMFreeMB:   7000,
		VRAMUsableMB: 6650,
		DetectedAt:   time.Now().UTC(),
	}
	if err := store.SaveHardware(ctx, hw); err != nil {
		t.Fatalf("SaveHardware: %v", err)
	}
	hw.VRAMUsableMB = 6100
	if err := store.SaveHardware(ctx, hw); err != nil {
		t.Fatalf("SaveHardware upsert: %v", err)
	}

	// 2. Source insert, upsert, GetSource & missing source
	src := domain.ModelSource{
		ID:         "src_1",
		SourceURI:  "file:///tmp/qwen3.gguf",
		Arch:       "qwen3",
		BlockCount: 40,
		HiddenDim:  5120,
		NKV:        8,
		HeadDim:    128,
		SHA256:     "abc",
		LocalPath:  "/tmp/qwen3.gguf",
		SizeBytes:  8900000000,
	}
	if err := store.UpsertSource(ctx, src); err != nil {
		t.Fatalf("UpsertSource: %v", err)
	}
	src.SHA256 = "abc_updated"
	if err := store.UpsertSource(ctx, src); err != nil {
		t.Fatalf("UpsertSource conflict: %v", err)
	}
	gotSrc, err := store.GetSource(ctx, "src_1")
	if err != nil || gotSrc.SHA256 != "abc_updated" || gotSrc.NKV != 8 || gotSrc.HeadDim != 128 {
		t.Fatalf("GetSource mismatch: err=%v src=%+v", err, gotSrc)
	}
	if _, err := store.GetSource(ctx, "does_not_exist"); err == nil {
		t.Fatal("expected error for missing source id")
	}

	// 3. Cartridges: valid profiles (including p3d_plus), invalid CHECK rejection, KD ordering
	cartBase := domain.CartridgeArtifact{
		ID:            "cart_base",
		SourceID:      src.ID,
		ModelAlias:    "qwen3:14b",
		Profile:       domain.ProfileP3DPlus,
		HasV11GPTQ:    true,
		KDSteps:       0,
		FormatVersion: "2.0",
		FilePath:      "/tmp/qwen3_14b_p3d_plus.hpkia",
		FileSizeBytes: 5049376779,
		SHA256:        "def",
	}
	if err := store.SaveCartridge(ctx, cartBase); err != nil {
		t.Fatalf("SaveCartridge base: %v", err)
	}
	cartKD := cartBase
	cartKD.ID = "cart_kd50"
	cartKD.KDSteps = 50
	cartKD.FilePath = "/tmp/qwen3_14b_p3d_plus_kd50.hpkia"
	if err := store.SaveCartridge(ctx, cartKD); err != nil {
		t.Fatalf("SaveCartridge kd50: %v", err)
	}

	// CHECK constraint must reject unsupported profile
	badCart := cartBase
	badCart.ID = "cart_bad"
	badCart.Profile = domain.CompressionProfile("invalid_profile")
	badCart.FilePath = "/tmp/bad.hpkia"
	if err := store.SaveCartridge(ctx, badCart); err == nil {
		t.Fatal("expected SQLite CHECK constraint error for invalid profile")
	}

	// FindByAlias must prefer higher kd_steps
	found, err := store.FindByAlias(ctx, "qwen3:14b")
	if err != nil || found == nil || found.KDSteps != 50 || !found.HasV11GPTQ {
		t.Fatalf("FindByAlias mismatch: err=%v found=%+v", err, found)
	}
	// FindByAliasAndProfile
	foundProf, err := store.FindByAliasAndProfile(ctx, "qwen3:14b", domain.ProfileP3DPlus)
	if err != nil || foundProf == nil || foundProf.ID != "cart_kd50" {
		t.Fatalf("FindByAliasAndProfile mismatch: err=%v found=%+v", err, foundProf)
	}
	// Missing alias returns (nil, nil)
	if miss, err := store.FindByAlias(ctx, "nonexistent"); err != nil || miss != nil {
		t.Fatalf("expected (nil, nil) for missing alias, got (%v, %v)", miss, err)
	}
	if miss2, err := store.FindByAliasAndProfile(ctx, "qwen3:14b", domain.ProfileP1); err != nil || miss2 != nil {
		t.Fatalf("expected (nil, nil) for missing profile, got (%v, %v)", miss2, err)
	}

	list, err := store.ListCartridges(ctx)
	if err != nil || len(list) != 2 {
		t.Fatalf("expected 2 cartridges, got err=%v len=%d", err, len(list))
	}

	// 4. Jobs create, update (succeeded & failed), list with default limit
	job1 := domain.OptimizationJob{
		ID: "job_1", SourceID: src.ID, Status: "running", StagesJSON: `{"stage":"pack"}`,
		StartedAt: time.Now().UTC().Add(-2 * time.Minute),
	}
	if err := store.CreateJob(ctx, job1); err != nil {
		t.Fatalf("CreateJob 1: %v", err)
	}
	job1.Status = "succeeded"
	job1.CartridgeID = cartBase.ID
	job1.DurationSec = 650.2
	job1.FinishedAt = time.Now().UTC()
	if err := store.UpdateJob(ctx, job1); err != nil {
		t.Fatalf("UpdateJob 1: %v", err)
	}

	job2 := domain.OptimizationJob{
		ID: "job_2", SourceID: src.ID, Status: "running", StagesJSON: `{"stage":"distill"}`,
		StartedAt: time.Now().UTC(),
	}
	_ = store.CreateJob(ctx, job2)
	job2.Status = "failed"
	job2.ErrorMessage = "OOM"
	job2.FinishedAt = time.Now().UTC()
	_ = store.UpdateJob(ctx, job2)

	jobs, err := store.ListJobs(ctx, 0) // 0 clamps to default 20
	if err != nil || len(jobs) != 2 || jobs[0].ID != "job_2" || jobs[0].ErrorMessage != "OOM" {
		t.Fatalf("ListJobs mismatch: err=%v jobs=%+v", err, jobs)
	}

	// 5. Inference sessions (both fp8/full and bf16/chunk512 normalization)
	if err := store.RecordSession(ctx, domain.InferenceSession{
		ID: "sess_1", CartridgeID: cartBase.ID, HardwareID: hw.ID,
		NegotiatedMaxSeq: 8192, NegotiatedKVDType: "bf16", PrefillMode: "chunk512", CUDAFreeMB: 1200,
	}); err != nil {
		t.Fatalf("RecordSession bf16/chunk512: %v", err)
	}
	if err := store.RecordSession(ctx, domain.InferenceSession{
		ID: "sess_2", CartridgeID: cartBase.ID, HardwareID: hw.ID,
		NegotiatedMaxSeq: 2048, NegotiatedKVDType: "auto", PrefillMode: "auto", CUDAFreeMB: 500,
	}); err != nil {
		t.Fatalf("RecordSession fallback normalization: %v", err)
	}
	var sessCount int
	if err := store.db.QueryRow("SELECT COUNT(*) FROM inference_sessions;").Scan(&sessCount); err != nil || sessCount != 2 {
		t.Fatalf("expected 2 inference sessions, got count=%d err=%v", sessCount, err)
	}

	// 6. Benchmarks record & list
	if err := store.RecordBenchmark(ctx, domain.BenchmarkResult{
		ID: "bench_1", CartridgeID: cartBase.ID, HardwareID: hw.ID,
		SuiteName: "speed,prefill,humaneval,gsm8k,ruler8k",
		HumanEvalP1: 65.24, GSM8KEM: 77.0, RULER8KScore: 100.0,
		Prefill512TPS: 917.46, DecodeTPS: 29.03, RawReportJSON: `{"ok":true}`,
	}); err != nil {
		t.Fatalf("RecordBenchmark: %v", err)
	}
	benches, err := store.ListBenchmarks(ctx, 0)
	if err != nil || len(benches) != 1 || benches[0].GSM8KEM != 77.0 || benches[0].DecodeTPS != 29.03 {
		t.Fatalf("ListBenchmarks mismatch: err=%v benches=%+v", err, benches)
	}
}
