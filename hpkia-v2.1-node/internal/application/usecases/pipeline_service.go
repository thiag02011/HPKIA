// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package usecases

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"hpkia/internal/application/ports"
	"hpkia/internal/domain"
)

type PipelineService struct {
	node       *NodeService
	downloader ports.ModelDownloaderPort
	pipeline   ports.EnginePipelinePort
	cartridges ports.CartridgeRepositoryPort
	jobs       ports.JobRepositoryPort
}

func NewPipelineService(
	node *NodeService,
	dl ports.ModelDownloaderPort,
	pl ports.EnginePipelinePort,
	cr ports.CartridgeRepositoryPort,
	jr ports.JobRepositoryPort,
) *PipelineService {
	return &PipelineService{
		node:       node,
		downloader: dl,
		pipeline:   pl,
		cartridges: cr,
		jobs:       jr,
	}
}

func (p *PipelineService) PullSource(ctx context.Context, sourceURI string, destDir string) (domain.ModelSource, error) {
	src, err := p.downloader.ResolveAndFetch(ctx, sourceURI, destDir)
	if err != nil {
		return domain.ModelSource{}, err
	}
	if err := p.cartridges.UpsertSource(ctx, src); err != nil {
		return domain.ModelSource{}, err
	}
	return src, nil
}

func (p *PipelineService) PackCartridge(
	ctx context.Context,
	sourceURI string,
	alias string,
	profile domain.CompressionProfile,
	outPath string,
	rawDir string,
) (domain.CartridgeArtifact, error) {
	hw, err := p.node.InspectHardware(ctx)
	if err != nil {
		return domain.CartridgeArtifact{}, err
	}
	src, err := p.PullSource(ctx, sourceURI, rawDir)
	if err != nil {
		return domain.CartridgeArtifact{}, err
	}
	if profile == "" {
		profile = domain.SelectDefaultProfile(hw, src.HiddenDim, src.Arch)
	}
	if !domain.IsValidProfile(profile) {
		return domain.CartridgeArtifact{}, fmt.Errorf("invalid compression profile %q", profile)
	}
	if alias == "" {
		base := filepath.Base(src.LocalPath)
		alias = strings.TrimSuffix(base, filepath.Ext(base)) + "_" + string(profile)
	}
	if outPath == "" {
		outPath = filepath.Join(filepath.Dir(rawDir), "cartridges", alias+".hpkia")
	}
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return domain.CartridgeArtifact{}, err
	}

	stagesBytes, _ := json.Marshal(map[string]any{"stage": "pack", "profile": profile, "source": src.LocalPath})
	job := domain.OptimizationJob{
		ID:         fmt.Sprintf("job_%d", time.Now().UnixNano()),
		SourceID:   src.ID,
		Status:     "running",
		StagesJSON: string(stagesBytes),
		StartedAt:  time.Now().UTC(),
	}
	_ = p.jobs.CreateJob(ctx, job)

	t0 := time.Now()
	err = p.pipeline.RunPack(ctx, src.LocalPath, outPath, profile)
	job.FinishedAt = time.Now().UTC()
	job.DurationSec = time.Since(t0).Seconds()
	if err != nil {
		job.Status = "failed"
		job.ErrorMessage = err.Error()
		_ = p.jobs.UpdateJob(ctx, job)
		return domain.CartridgeArtifact{}, err
	}

	art, err := p.node.RegisterCartridge(ctx, alias, outPath)
	if err != nil {
		job.Status = "failed"
		job.ErrorMessage = err.Error()
		_ = p.jobs.UpdateJob(ctx, job)
		return domain.CartridgeArtifact{}, err
	}
	job.Status = "succeeded"
	job.CartridgeID = art.ID
	_ = p.jobs.UpdateJob(ctx, job)
	return art, nil
}

func (p *PipelineService) DistillCartridge(
	ctx context.Context,
	srcAliasOrPath string,
	teacherURI string,
	outAlias string,
	outPath string,
	steps int,
	trainFrom string,
	refCache string,
	rawDir string,
) (domain.CartridgeArtifact, error) {
	srcPath, err := p.resolveCartridgePath(ctx, srcAliasOrPath)
	if err != nil {
		return domain.CartridgeArtifact{}, err
	}
	teacherSrc, err := p.PullSource(ctx, teacherURI, rawDir)
	if err != nil {
		return domain.CartridgeArtifact{}, err
	}
	if steps <= 0 {
		steps = 50
	}
	if trainFrom == "" {
		trainFrom = "auto"
	}
	if outPath == "" {
		ext := filepath.Ext(srcPath)
		outPath = fmt.Sprintf("%s_kd%d%s", strings.TrimSuffix(srcPath, ext), steps, ext)
	}
	if outAlias == "" {
		base := filepath.Base(outPath)
		outAlias = strings.TrimSuffix(base, filepath.Ext(base))
	}

	stagesBytes, _ := json.Marshal(map[string]any{
		"stage": "distill", "steps": steps, "train_from": trainFrom, "src": srcPath, "teacher": teacherSrc.LocalPath,
	})
	job := domain.OptimizationJob{
		ID:         fmt.Sprintf("job_%d", time.Now().UnixNano()),
		SourceID:   teacherSrc.ID,
		Status:     "running",
		StagesJSON: string(stagesBytes),
		StartedAt:  time.Now().UTC(),
	}
	_ = p.jobs.CreateJob(ctx, job)

	t0 := time.Now()
	err = p.pipeline.RunDistill(ctx, ports.DistillRequest{
		SrcHPKIA:    srcPath,
		TeacherGGUF: teacherSrc.LocalPath,
		OutHPKIA:    outPath,
		Steps:       steps,
		TrainFrom:   trainFrom,
		RefCache:    refCache,
	})
	job.FinishedAt = time.Now().UTC()
	job.DurationSec = time.Since(t0).Seconds()
	if err != nil {
		job.Status = "failed"
		job.ErrorMessage = err.Error()
		_ = p.jobs.UpdateJob(ctx, job)
		return domain.CartridgeArtifact{}, err
	}

	art, err := p.node.RegisterCartridge(ctx, outAlias, outPath)
	if err != nil {
		job.Status = "failed"
		job.ErrorMessage = err.Error()
		_ = p.jobs.UpdateJob(ctx, job)
		return domain.CartridgeArtifact{}, err
	}
	job.Status = "succeeded"
	job.CartridgeID = art.ID
	_ = p.jobs.UpdateJob(ctx, job)
	return art, nil
}

func (p *PipelineService) RunBenchmark(
	ctx context.Context,
	aliasOrPath string,
	tests string,
	heLimit int,
	gsmLimit int,
	maxSeq string,
	outJSON string,
) (domain.BenchmarkResult, error) {
	hw, err := p.node.InspectHardware(ctx)
	if err != nil {
		return domain.BenchmarkResult{}, err
	}
	art, err := p.resolveOrRegisterCartridge(ctx, aliasOrPath)
	if err != nil {
		return domain.BenchmarkResult{}, err
	}
	if outJSON == "" {
		outJSON = filepath.Join(os.TempDir(), fmt.Sprintf("hpkia_bench_%s_%d.json", art.ModelAlias, time.Now().Unix()))
	}
	raw, err := p.pipeline.RunBench(ctx, ports.BenchRequest{
		CartridgePath: art.FilePath,
		Tests:         tests,
		HELimit:       heLimit,
		GSMLimit:      gsmLimit,
		MaxSeq:        maxSeq,
		OutJSONPath:   outJSON,
	})
	if err != nil {
		return domain.BenchmarkResult{}, err
	}

	var parsed struct {
		Prefill struct {
			TPS float64 `json:"tps"`
		} `json:"prefill"`
		Decode struct {
			TPS float64 `json:"tps"`
		} `json:"decode"`
		Quality struct {
			HumanEval *float64 `json:"humaneval_pass1"`
			GSM8K     *float64 `json:"gsm8k_em"`
			RULER8K   *float64 `json:"ruler8k_score"`
		} `json:"quality"`
	}
	_ = json.Unmarshal(raw, &parsed)

	res := domain.BenchmarkResult{
		ID:            fmt.Sprintf("bench_%d", time.Now().UnixNano()),
		CartridgeID:   art.ID,
		HardwareID:    hw.ID,
		SuiteName:     tests,
		Prefill512TPS: parsed.Prefill.TPS,
		DecodeTPS:     parsed.Decode.TPS,
		RawReportJSON: string(raw),
		CreatedAt:     time.Now().UTC(),
	}
	if parsed.Quality.HumanEval != nil {
		res.HumanEvalP1 = *parsed.Quality.HumanEval
	}
	if parsed.Quality.GSM8K != nil {
		res.GSM8KEM = *parsed.Quality.GSM8K
	}
	if parsed.Quality.RULER8K != nil {
		res.RULER8KScore = *parsed.Quality.RULER8K
	}
	if err := p.jobs.RecordBenchmark(ctx, res); err != nil {
		return domain.BenchmarkResult{}, err
	}
	return res, nil
}

func (p *PipelineService) resolveCartridgePath(ctx context.Context, aliasOrPath string) (string, error) {
	if _, err := os.Stat(aliasOrPath); err == nil {
		return filepath.Abs(aliasOrPath)
	}
	art, err := p.cartridges.FindByAlias(ctx, aliasOrPath)
	if err != nil {
		return "", err
	}
	if art == nil {
		return "", fmt.Errorf("cartridge %q not found on disk or in catalog", aliasOrPath)
	}
	return art.FilePath, nil
}

func (p *PipelineService) resolveOrRegisterCartridge(ctx context.Context, aliasOrPath string) (domain.CartridgeArtifact, error) {
	if _, err := os.Stat(aliasOrPath); err == nil {
		return p.node.RegisterCartridge(ctx, "", aliasOrPath)
	}
	art, err := p.cartridges.FindByAlias(ctx, aliasOrPath)
	if err != nil {
		return domain.CartridgeArtifact{}, err
	}
	if art == nil {
		return domain.CartridgeArtifact{}, fmt.Errorf("cartridge %q not found", aliasOrPath)
	}
	return *art, nil
}
