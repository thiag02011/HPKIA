// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package cuda

// DevPtr represents a 64-bit CUDA device memory pointer.
type DevPtr uint64

const (
	cublasOpN = 0
	cublasOpT = 1

	cudaR32F  = 0
	cudaR16BF = 14

	cublasCompute32F       = 68
	cublasGemmDefaultTnsOp = 99
)

// computeArchFlag maps a GPU Compute Capability (major.minor) to an NVRTC virtual architecture flag.
// Supports Volta (V100 SM 7.0), Turing (RTX 20 / T4 SM 7.5), Ampere (A100 / RTX 30 SM 8.0/8.6),
// Ada (L4 / RTX 40 SM 8.9), Hopper (H100 SM 9.0), and Blackwell (RTX 50 SM 12.0 -> PTX compute_90).
func computeArchFlag(major, minor int) string {
	cc := major*10 + minor
	switch {
	case cc >= 90:
		return "--gpu-architecture=compute_90"
	case cc >= 89:
		return "--gpu-architecture=compute_89"
	case cc >= 86:
		return "--gpu-architecture=compute_86"
	case cc >= 80:
		return "--gpu-architecture=compute_80"
	case cc >= 75:
		return "--gpu-architecture=compute_75"
	case cc >= 70:
		return "--gpu-architecture=compute_70"
	default:
		return "--gpu-architecture=compute_70"
	}
}
