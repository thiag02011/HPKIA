// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package hpkiaformat

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func buildHPKIABytes(t *testing.T, hdrObj any, payload []byte) []byte {
	t.Helper()
	rawJSON, err := json.Marshal(hdrObj)
	if err != nil {
		t.Fatal(err)
	}
	var buf []byte
	buf = append(buf, Magic...)
	lenBytes := make([]byte, 8)
	binary.LittleEndian.PutUint64(lenBytes, uint64(len(rawJSON)))
	buf = append(buf, lenBytes...)
	buf = append(buf, rawJSON...)
	buf = append(buf, payload...)
	return buf
}

func TestMetaResolvedHeadDim(t *testing.T) {
	hd := 96
	if got := (Meta{HeadDim: &hd, Dim: 4096, NHeads: 32}).ResolvedHeadDim(); got != 96 {
		t.Fatalf("expected explicit 96, got %d", got)
	}
	if got := (Meta{Dim: 3584, NHeads: 28}).ResolvedHeadDim(); got != 128 {
		t.Fatalf("expected computed 128, got %d", got)
	}
	if got := (Meta{}).ResolvedHeadDim(); got != 128 {
		t.Fatalf("expected fallback 128, got %d", got)
	}
}

func TestReadHeaderSyntheticAndValidation(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "sample.hpkia")

	payload := make([]byte, 64)
	hdrObj := map[string]any{
		"meta": map[string]any{
			"format_version": "2.0",
			"arch":           "qwen3",
			"profile":        "p3d_plus",
			"block_count":    40,
			"dim":            5120,
			"ffn_dim":        17408,
			"n_heads":        40,
			"n_kv":           8,
			"eps":            1e-6,
			"rope_base":      1000000.0,
			"kd_steps":       50,
			"head_dim":       128,
			"has_qk_norm":    true,
		},
		"index": []map[string]any{
			{"name": "blk.0.attn_q.weight.pk", "kind": "rvq_g8_l3", "rows": 5120, "cols": 5120, "off": 0, "len": 64},
		},
	}
	buf := buildHPKIABytes(t, hdrObj, payload)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}

	hdr, err := ReadHeader(path)
	if err != nil {
		t.Fatalf("ReadHeader failed: %v", err)
	}
	if hdr.Meta.Arch != "qwen3" || hdr.Meta.Profile != "p3d_plus" || hdr.Meta.KDSteps != 50 {
		t.Fatalf("unexpected meta: %+v", hdr.Meta)
	}
	if hdr.Meta.HasQKNorm == nil || !*hdr.Meta.HasQKNorm {
		t.Fatal("expected has_qk_norm=true")
	}
	if hdr.Meta.ResolvedHeadDim() != 128 {
		t.Fatalf("expected head_dim 128, got %d", hdr.Meta.ResolvedHeadDim())
	}
	if len(hdr.Index) != 1 || hdr.FileSizeBytes != int64(len(buf)) {
		t.Fatalf("unexpected index/size: len=%d size=%d", len(hdr.Index), hdr.FileSizeBytes)
	}
}

func TestReadHeaderErrorCases(t *testing.T) {
	dir := t.TempDir()

	t.Run("missing file", func(t *testing.T) {
		if _, err := ReadHeader(filepath.Join(dir, "nope.hpkia")); err == nil {
			t.Fatal("expected error")
		}
	})

	t.Run("too small", func(t *testing.T) {
		p := filepath.Join(dir, "tiny.hpkia")
		_ = os.WriteFile(p, []byte("HPKIA"), 0o644)
		if _, err := ReadHeader(p); err == nil || !strings.Contains(err.Error(), "too small") {
			t.Fatalf("expected too small error, got %v", err)
		}
	})

	t.Run("bad magic", func(t *testing.T) {
		p := filepath.Join(dir, "bad.hpkia")
		_ = os.WriteFile(p, []byte("GGUF0123456789012345"), 0o644)
		if _, err := ReadHeader(p); err == nil || !strings.Contains(err.Error(), "magic") {
			t.Fatalf("expected magic error, got %v", err)
		}
	})

	t.Run("zero header len", func(t *testing.T) {
		p := filepath.Join(dir, "zero.hpkia")
		b := append([]byte("HPKIA"), make([]byte, 8)...)
		_ = os.WriteFile(p, b, 0o644)
		if _, err := ReadHeader(p); err == nil || !strings.Contains(err.Error(), "header length") {
			t.Fatalf("expected header length error, got %v", err)
		}
	})

	t.Run("oversized header len", func(t *testing.T) {
		p := filepath.Join(dir, "huge.hpkia")
		lb := make([]byte, 8)
		binary.LittleEndian.PutUint64(lb, uint64(MaxHeaderBytes+1))
		_ = os.WriteFile(p, append([]byte("HPKIA"), lb...), 0o644)
		if _, err := ReadHeader(p); err == nil || !strings.Contains(err.Error(), "header length") {
			t.Fatalf("expected oversized header error, got %v", err)
		}
	})

	t.Run("truncated header", func(t *testing.T) {
		p := filepath.Join(dir, "trunc.hpkia")
		lb := make([]byte, 8)
		binary.LittleEndian.PutUint64(lb, 500)
		_ = os.WriteFile(p, append(append([]byte("HPKIA"), lb...), []byte("{}")...), 0o644)
		if _, err := ReadHeader(p); err == nil || !strings.Contains(err.Error(), "truncated") {
			t.Fatalf("expected truncated error, got %v", err)
		}
	})

	t.Run("malformed json", func(t *testing.T) {
		p := filepath.Join(dir, "badjson.hpkia")
		bad := []byte("{not-json")
		lb := make([]byte, 8)
		binary.LittleEndian.PutUint64(lb, uint64(len(bad)))
		_ = os.WriteFile(p, append(append([]byte("HPKIA"), lb...), bad...), 0o644)
		if _, err := ReadHeader(p); err == nil || !strings.Contains(err.Error(), "parse hpkia header") {
			t.Fatalf("expected parse json error, got %v", err)
		}
	})
}

func TestHeaderValidateEdgeCases(t *testing.T) {
	base := func() Header {
		return Header{
			Meta: Meta{Arch: "qwen3", Profile: "p3d", BlockCount: 40},
			Index: []TensorIndexEntry{
				{Name: "w", Kind: "fp8", Rows: 8, Cols: 8, Off: 0, Len: 32},
			},
			PayloadOffset: 100,
			FileSizeBytes: 132,
		}
	}

	cases := []struct {
		name   string
		mutate func(*Header)
		want   string
	}{
		{"missing arch", func(h *Header) { h.Meta.Arch = "" }, "meta.arch"},
		{"missing profile", func(h *Header) { h.Meta.Profile = "" }, "meta.profile"},
		{"bad block_count", func(h *Header) { h.Meta.BlockCount = 0 }, "block_count"},
		{"empty index", func(h *Header) { h.Index = nil }, "empty tensor index"},
		{"missing entry name", func(h *Header) { h.Index[0].Name = "" }, "missing name"},
		{"missing entry kind", func(h *Header) { h.Index[0].Kind = "" }, "missing name"},
		{"negative offset", func(h *Header) { h.Index[0].Off = -1 }, "out of bounds"},
		{"negative length", func(h *Header) { h.Index[0].Len = -5 }, "out of bounds"},
		{"overflow payload", func(h *Header) { h.Index[0].Len = 33 }, "out of bounds"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := base()
			tc.mutate(&h)
			err := h.Validate()
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("expected error containing %q, got %v", tc.want, err)
			}
		})
	}
}
