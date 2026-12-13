// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package worker

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"strconv"

	"hpkia/internal/application/ports"
	"hpkia/internal/domain"
)

// PythonPipelineRunner invokes `python -m engine.v2_triton <pack|distill|bench>`
// as an isolated child process with live stdout/stderr streaming.
type PythonPipelineRunner struct {
	PythonBin string
	V2Dir     string
}

func NewPythonPipelineRunner(pythonBin string, v2Dir string) *PythonPipelineRunner {
	if pythonBin == "" {
		pythonBin = "python"
	}
	return &PythonPipelineRunner{
		PythonBin: pythonBin,
		V2Dir:     v2Dir,
	}
}

func (r *PythonPipelineRunner) run(ctx context.Context, args ...string) error {
	cmd := exec.CommandContext(ctx, r.PythonBin, append([]string{"-m", "engine.v2_triton"}, args...)...)
	if r.V2Dir != "" {
		cmd.Dir = r.V2Dir
	}
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("engine.v2_triton %v failed: %w", args[:1], err)
	}
	return nil
}

func (r *PythonPipelineRunner) RunPack(ctx context.Context, ggufPath string, outHPKIA string, profile domain.CompressionProfile) error {
	return r.run(ctx, "pack", ggufPath, "--out", outHPKIA, "--profile", string(profile))
}

func (r *PythonPipelineRunner) RunDistill(ctx context.Context, req ports.DistillRequest) error {
	args := []string{
		"distill", req.SrcHPKIA,
		"--teacher", req.TeacherGGUF,
		"--out", req.OutHPKIA,
		"--steps", strconv.Itoa(req.Steps),
	}
	if req.TrainFrom != "" {
		args = append(args, "--train-from", req.TrainFrom)
	}
	if req.RefCache != "" {
		args = append(args, "--ref-cache", req.RefCache)
	}
	return r.run(ctx, args...)
}

func (r *PythonPipelineRunner) RunBench(ctx context.Context, req ports.BenchRequest) ([]byte, error) {
	args := []string{
		"bench", req.CartridgePath,
		"--tests", req.Tests,
		"--he-limit", strconv.Itoa(req.HELimit),
		"--gsm-limit", strconv.Itoa(req.GSMLimit),
		"--out", req.OutJSONPath,
	}
	if req.MaxSeq != "" {
		args = append(args, "--max-seq", req.MaxSeq)
	}
	if err := r.run(ctx, args...); err != nil {
		return nil, err
	}
	return os.ReadFile(req.OutJSONPath)
}
