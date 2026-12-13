// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

// Package hpkiaformat implements a zero-dependency binary header parser and
// validator for pure-binary `.hpkia v2.0` cartridges (Dense & MoE, zero pickle).
package hpkiaformat

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
)

var Magic = []byte("HPKIA")

const (
	MaxHeaderBytes = 256 * 1024 * 1024 // 256 MiB safety cap for JSON header + vocab
)

type TensorIndexEntry struct {
	Name  string `json:"name"`
	Kind  string `json:"kind"`
	Rows  int    `json:"rows"`
	Cols  int    `json:"cols"`
	Off   int64  `json:"off"`
	Len   int64  `json:"len"`
	Shape []int  `json:"shape,omitempty"`
	DType string `json:"dtype,omitempty"`
}

type Meta struct {
	FormatVersion   string  `json:"format_version"`
	Arch            string  `json:"arch"`
	Profile         string  `json:"profile"`
	BlockCount      int     `json:"block_count"`
	Dim             int     `json:"dim"`
	FFNDim          int     `json:"ffn_dim"`
	NHeads          int     `json:"n_heads"`
	NKV             int     `json:"n_kv"`
	Eps             float64 `json:"eps"`
	RopeBase        float64 `json:"rope_base"`
	KDSteps         int     `json:"kd_steps"`
	ExpertCount     *int    `json:"expert_count,omitempty"`
	ExpertUsedCount *int    `json:"expert_used_count,omitempty"`
	MoEDim          *int    `json:"moe_dim,omitempty"`
	HotExpertCount  *int    `json:"hot_expert_count,omitempty"`
	HasQKNorm       *bool   `json:"has_qk_norm,omitempty"`
	HeadDim         *int    `json:"head_dim,omitempty"`
	EOSTokenID      *int    `json:"eos_token_id,omitempty"`
	// Tokens and Merges are intentionally omitted from default struct unmarshaling
	// so `ReadHeader` stays fast and low-memory when inspecting 150K-vocab cartridges.
}

type Header struct {
	Meta          Meta               `json:"meta"`
	Index         []TensorIndexEntry `json:"index"`
	PayloadOffset int64              `json:"-"`
	FileSizeBytes int64              `json:"-"`
}

// ResolvedHeadDim returns meta.HeadDim if explicitly set, otherwise Dim / NHeads.
func (m Meta) ResolvedHeadDim() int {
	if m.HeadDim != nil && *m.HeadDim > 0 {
		return *m.HeadDim
	}
	if m.NHeads > 0 && m.Dim > 0 {
		return m.Dim / m.NHeads
	}
	return 128
}

// ReadHeader reads and validates the binary prefix + JSON header of a `.hpkia` file
// without mapping or reading tensor payloads.
func ReadHeader(path string) (*Header, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open hpkia: %w", err)
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("stat hpkia: %w", err)
	}
	fileSize := st.Size()
	if fileSize < 13 {
		return nil, fmt.Errorf("invalid hpkia file %q: too small (%d bytes)", path, fileSize)
	}

	var prefix [13]byte
	if _, err := io.ReadFull(f, prefix[:]); err != nil {
		return nil, fmt.Errorf("read hpkia prefix: %w", err)
	}
	if !bytes.Equal(prefix[:5], Magic) {
		return nil, fmt.Errorf("invalid hpkia magic in %q: got %q, want %q", path, prefix[:5], Magic)
	}

	headerLen := binary.LittleEndian.Uint64(prefix[5:13])
	if headerLen == 0 || headerLen > MaxHeaderBytes {
		return nil, fmt.Errorf("invalid hpkia header length: %d", headerLen)
	}
	payloadOff := int64(13) + int64(headerLen)
	if payloadOff > fileSize {
		return nil, fmt.Errorf("truncated hpkia header: need %d bytes, file has %d", payloadOff, fileSize)
	}

	rawHeader := make([]byte, headerLen)
	if _, err := io.ReadFull(f, rawHeader); err != nil {
		return nil, fmt.Errorf("read hpkia header json: %w", err)
	}

	var hdr Header
	if err := json.Unmarshal(rawHeader, &hdr); err != nil {
		return nil, fmt.Errorf("parse hpkia header json: %w", err)
	}
	hdr.PayloadOffset = payloadOff
	hdr.FileSizeBytes = fileSize

	if err := hdr.Validate(); err != nil {
		return nil, err
	}
	return &hdr, nil
}

// Validate checks structural invariants of the parsed header and tensor offsets.
func (h *Header) Validate() error {
	if h.Meta.Arch == "" {
		return errors.New("hpkia header missing meta.arch")
	}
	if h.Meta.Profile == "" {
		return errors.New("hpkia header missing meta.profile")
	}
	if h.Meta.BlockCount <= 0 {
		return fmt.Errorf("hpkia header invalid block_count: %d", h.Meta.BlockCount)
	}
	if len(h.Index) == 0 {
		return errors.New("hpkia header contains empty tensor index")
	}
	payloadSize := h.FileSizeBytes - h.PayloadOffset
	for i, e := range h.Index {
		if e.Name == "" || e.Kind == "" {
			return fmt.Errorf("hpkia index[%d] missing name or kind", i)
		}
		if e.Off < 0 || e.Len < 0 || e.Off+e.Len > payloadSize {
			return fmt.Errorf("hpkia index[%d] (%s) out of bounds: off=%d len=%d payload=%d", i, e.Name, e.Off, e.Len, payloadSize)
		}
	}
	return nil
}
