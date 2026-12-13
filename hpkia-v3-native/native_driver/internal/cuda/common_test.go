// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package cuda

import "testing"

func TestComputeArchFlagMapping(t *testing.T) {
	cases := []struct {
		maj, min int
		want     string
	}{
		{7, 0, "--gpu-architecture=compute_70"},  // V100
		{7, 5, "--gpu-architecture=compute_75"},  // T4 / RTX 20
		{8, 0, "--gpu-architecture=compute_80"},  // A100
		{8, 6, "--gpu-architecture=compute_86"},  // RTX 30
		{8, 9, "--gpu-architecture=compute_89"},  // L4 / RTX 40
		{9, 0, "--gpu-architecture=compute_90"},  // H100
		{12, 0, "--gpu-architecture=compute_90"}, // RTX 50 Blackwell
	}
	for _, tc := range cases {
		got := computeArchFlag(tc.maj, tc.min)
		if got != tc.want {
			t.Fatalf("computeArchFlag(%d,%d) = %q, want %q", tc.maj, tc.min, got, tc.want)
		}
	}
}
