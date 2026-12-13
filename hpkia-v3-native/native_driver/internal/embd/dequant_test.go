// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package embd

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestTableRowDequantAndFP8Quantize(t *testing.T) {
	// Test BF16 + Q8_0 + QuantizeToFP8 roundtrip
	rawBF16 := make([]byte, 2*4*2)
	vals := []float32{1.0, -2.0, 0.5, 4.0, -1.5, 0.25, 3.0, -0.5}
	for i, v := range vals {
		binary.LittleEndian.PutUint16(rawBF16[i*2:], f32ToBF16(v))
	}
	tbl := Table{Kind: "bf16", Rows: 2, Cols: 4, Raw: rawBF16}
	outF32 := make([]float32, 4)
	outBF16 := make([]byte, 8)
	if err := tbl.RowBF16Bytes(1, outF32, outBF16); err != nil {
		t.Fatalf("RowBF16Bytes failed: %v", err)
	}
	if math.Abs(float64(outF32[0]-(-1.5))) > 1e-2 || math.Abs(float64(outF32[2]-3.0)) > 1e-2 {
		t.Fatalf("unexpected bf16 row: %v", outF32)
	}

	wFP8, sFP8, err := tbl.QuantizeToFP8()
	if err != nil || len(wFP8) != 8 || len(sFP8) != 8 {
		t.Fatalf("QuantizeToFP8 failed: err=%v w=%d s=%d", err, len(wFP8), len(sFP8))
	}

	// Q8_0 single block (32 elems, 34 bytes, scale=1.0 in fp16 = 0x3C00)
	q8 := make([]byte, 34)
	binary.LittleEndian.PutUint16(q8[0:2], 0x3C00)
	q8[2] = 5
	neg3 := int8(-3)
	q8[3] = byte(neg3)
	tblQ8 := Table{Kind: "gguf_8", Rows: 1, Cols: 32, Raw: q8}
	r32 := make([]float32, 32)
	if err := tblQ8.RowF32(0, r32); err != nil {
		t.Fatalf("Q8_0 RowF32 failed: %v", err)
	}
	if r32[0] != 5.0 || r32[1] != -3.0 {
		t.Fatalf("unexpected Q8_0 values: %v %v", r32[0], r32[1])
	}

	// Unsupported kind error
	if err := (&Table{Kind: "bogus", Rows: 1, Cols: 4}).RowF32(0, outF32); err == nil {
		t.Fatal("expected error for unsupported kind")
	}
}

func TestTableAllGGUFFormatsAndCorruptionGuards(t *testing.T) {
	// 1. f32 & gguf_0
	rawF32 := make([]byte, 4*4)
	binary.LittleEndian.PutUint32(rawF32[0:], math.Float32bits(2.5))
	binary.LittleEndian.PutUint32(rawF32[4:], math.Float32bits(-3.25))
	dst4 := make([]float32, 4)
	if err := (&Table{Kind: "f32", Rows: 1, Cols: 4, Raw: rawF32}).RowF32(0, dst4); err != nil {
		t.Fatalf("f32 RowF32: %v", err)
	}
	if dst4[0] != 2.5 || dst4[1] != -3.25 {
		t.Fatalf("unexpected f32: %v", dst4)
	}

	// 2. gguf_1 (FP16: +1.0 = 0x3C00, -2.0 = 0xC000, subnormal = 0x0001, +0 = 0x0000)
	rawF16 := make([]byte, 4*2)
	binary.LittleEndian.PutUint16(rawF16[0:], 0x3C00)
	binary.LittleEndian.PutUint16(rawF16[2:], 0xC000)
	binary.LittleEndian.PutUint16(rawF16[4:], 0x0001)
	binary.LittleEndian.PutUint16(rawF16[6:], 0x0000)
	if err := (&Table{Kind: "gguf_1", Rows: 1, Cols: 4, Raw: rawF16}).RowF32(0, dst4); err != nil {
		t.Fatalf("gguf_1 RowF32: %v", err)
	}
	if dst4[0] != 1.0 || dst4[1] != -2.0 || dst4[2] <= 0 || dst4[3] != 0 {
		t.Fatalf("unexpected fp16: %v", dst4)
	}

	// 3. gguf_6 (Q5_0: 32 elems / 22 bytes)
	rawQ5 := make([]byte, 22)
	binary.LittleEndian.PutUint16(rawQ5[0:], 0x3C00) // d = 1.0
	dst32 := make([]float32, 32)
	if err := (&Table{Kind: "gguf_6", Rows: 1, Cols: 32, Raw: rawQ5}).RowF32(0, dst32); err != nil {
		t.Fatalf("gguf_6 RowF32: %v", err)
	}
	if dst32[0] != -16.0 {
		t.Fatalf("unexpected Q5_0[0]: %v", dst32[0])
	}

	// 4. gguf_12 (Q4_K: 256 elems / 144 bytes) & gguf_14 (Q6_K: 256 elems / 210 bytes)
	rawQ4K := make([]byte, 144)
	binary.LittleEndian.PutUint16(rawQ4K[0:], 0x3C00)
	dst256 := make([]float32, 256)
	if err := (&Table{Kind: "gguf_12", Rows: 1, Cols: 256, Raw: rawQ4K}).RowF32(0, dst256); err != nil {
		t.Fatalf("gguf_12 RowF32: %v", err)
	}
	rawQ6K := make([]byte, 210)
	binary.LittleEndian.PutUint16(rawQ6K[208:], 0x3C00)
	if err := (&Table{Kind: "gguf_14", Rows: 1, Cols: 256, Raw: rawQ6K}).RowF32(0, dst256); err != nil {
		t.Fatalf("gguf_14 RowF32: %v", err)
	}

	// 5. Corruption & bounds guards (must return error, NEVER panic!)
	badCases := []struct {
		name string
		tbl  Table
		dst  []float32
	}{
		{"zero_shape", Table{Kind: "bf16", Rows: 0, Cols: 4}, dst4},
		{"short_dst", Table{Kind: "bf16", Rows: 1, Cols: 4, Raw: make([]byte, 8)}, make([]float32, 2)},
		{"trunc_bf16", Table{Kind: "bf16", Rows: 2, Cols: 4, Raw: make([]byte, 4)}, dst4},
		{"trunc_f32", Table{Kind: "f32", Rows: 1, Cols: 4, Raw: make([]byte, 8)}, dst4},
		{"trunc_fp16", Table{Kind: "gguf_1", Rows: 1, Cols: 4, Raw: make([]byte, 4)}, dst4},
		{"trunc_q8", Table{Kind: "gguf_8", Rows: 1, Cols: 32, Raw: make([]byte, 10)}, dst32},
		{"trunc_q5", Table{Kind: "gguf_6", Rows: 1, Cols: 32, Raw: make([]byte, 10)}, dst32},
		{"trunc_q4k", Table{Kind: "gguf_12", Rows: 1, Cols: 256, Raw: make([]byte, 50)}, dst256},
		{"trunc_q6k", Table{Kind: "gguf_14", Rows: 1, Cols: 256, Raw: make([]byte, 50)}, dst256},
	}
	for _, tc := range badCases {
		if err := tc.tbl.RowF32(0, tc.dst); err == nil {
			t.Fatalf("case %s: expected error on corrupt/truncated input", tc.name)
		}
	}
}
