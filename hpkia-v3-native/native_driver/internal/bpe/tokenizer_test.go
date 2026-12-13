// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package bpe

import (
	"testing"
)

func TestTokenizerEncodeDecodeAndSpecials(t *testing.T) {
	vocab := []string{
		"a", "b", "ab", "c", "Ġ", "Ġa", "Ġab",
		"<|im_start|>", "<|im_end|>", "<think>", "</think>",
	}
	merges := []string{
		"Ġ a",
		"Ġa b",
		"a b",
	}
	tok := New(vocab, merges)

	ids := tok.Encode("<|im_start|>ab ab<|im_end|>")
	// <|im_start|>=7, "ab"=2, " ab"=6 ("Ġab"), <|im_end|>=8
	if len(ids) != 4 || ids[0] != 7 || ids[1] != 2 || ids[2] != 6 || ids[3] != 8 {
		t.Fatalf("unexpected encoded ids: %v", ids)
	}
	dec := tok.Decode([]int32{2, 6})
	if dec != "ab ab" {
		t.Fatalf("unexpected decoded string: %q", dec)
	}
	eos := tok.EOSIDs(99)
	if !eos[8] || !eos[99] {
		t.Fatalf("expected EOS ids 8 and 99, got %v", eos)
	}
}
