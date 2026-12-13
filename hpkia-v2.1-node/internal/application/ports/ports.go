// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package ports

import (
	"context"

	"hpkia/internal/domain"
)

type ModelDownloaderPort interface {
	ResolveAndFetch(ctx context.Context, sourceURI string, destDir string) (domain.ModelSource, error)
}

type HardwareProbePort interface {
	Inspect(ctx context.Context) (domain.HardwareSnapshot, error)
}

type WorkerStatus struct {
	Loaded        bool               `json:"loaded"`
	CartridgePath string             `json:"cartridge_path"`
	Arch          string             `json:"arch"`
	Profile       string             `json:"profile"`
	MaxSeq        int                `json:"max_seq"`
	KVDType       string             `json:"kv_dtype"`
	PrefillMode   domain.PrefillMode `json:"prefill_mode"`
	FreeVRAMMB    int                `json:"free_vram_mb"`
	EngineVersion string             `json:"engine_version"` // "v2.0-triton" today, "v3.0-native" tomorrow
}

// EngineWorkerPort abstracts the GPU inference worker (v2.0 Python/Triton today; v3.0 C++/CUDA/HIP drop-in tomorrow).
type EngineWorkerPort interface {
	StartRuntime(ctx context.Context, plan domain.RuntimePlan) (WorkerStatus, error)
	Status(ctx context.Context) (WorkerStatus, error)
	GenerateStream(
		ctx context.Context,
		prompt string,
		params domain.GenerationParams,
		onToken func(tok string) error,
	) (domain.GenerationStats, error)
	Shutdown(ctx context.Context) error
}

type CartridgeRepositoryPort interface {
	UpsertSource(ctx context.Context, src domain.ModelSource) error
	GetSource(ctx context.Context, id string) (domain.ModelSource, error)
	SaveCartridge(ctx context.Context, c domain.CartridgeArtifact) error
	FindByAlias(ctx context.Context, alias string) (*domain.CartridgeArtifact, error)
	FindByAliasAndProfile(ctx context.Context, alias string, profile domain.CompressionProfile) (*domain.CartridgeArtifact, error)
	ListCartridges(ctx context.Context) ([]domain.CartridgeArtifact, error)
}

type JobRepositoryPort interface {
	SaveHardware(ctx context.Context, hw domain.HardwareSnapshot) error
	CreateJob(ctx context.Context, job domain.OptimizationJob) error
	UpdateJob(ctx context.Context, job domain.OptimizationJob) error
	ListJobs(ctx context.Context, limit int) ([]domain.OptimizationJob, error)
	RecordSession(ctx context.Context, sess domain.InferenceSession) error
	RecordBenchmark(ctx context.Context, res domain.BenchmarkResult) error
	ListBenchmarks(ctx context.Context, limit int) ([]domain.BenchmarkResult, error)
}

type BenchRequest struct {
	CartridgePath string
	Tests         string
	HELimit       int
	GSMLimit      int
	MaxSeq        string
	OutJSONPath   string
}

type DistillRequest struct {
	SrcHPKIA    string
	TeacherGGUF string
	OutHPKIA    string
	Steps       int
	TrainFrom   string
	RefCache    string
}

// EnginePipelinePort runs offline pack/distill/bench jobs (v2.0 Python CLI today; v3.0 native packer tomorrow).
type EnginePipelinePort interface {
	RunPack(ctx context.Context, ggufPath string, outHPKIA string, profile domain.CompressionProfile) error
	RunDistill(ctx context.Context, req DistillRequest) error
	RunBench(ctx context.Context, req BenchRequest) ([]byte, error)
}
