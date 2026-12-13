// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package hpkia

import "embed"

// EmbeddedKernels holds the CUDA kernel sources (.cu) and compatibility header
// (.cuh) so hpkia-worker-v3 remains self-contained outside the repository.
//
//go:embed include/hpkia/compat_gpu.cuh src/kernels/*.cu
var EmbeddedKernels embed.FS
