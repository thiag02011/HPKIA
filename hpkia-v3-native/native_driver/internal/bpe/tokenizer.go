// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package bpe

import (
	"regexp"
	"strings"
)

// Tokenizer implements GPT-2 byte-level BPE with 1:1 parity to Python `GGUFBPE`.
type Tokenizer struct {
	vocab       []string
	tok2id      map[string]int32
	bpeRanks    map[string]int
	byteEncoder [256]rune
	byteDecoder map[rune]byte
	specialRe   *regexp.Regexp
	patRe       *regexp.Regexp
	cache       map[string][]string
}

func New(tokens []string, merges []string) *Tokenizer {
	t := &Tokenizer{
		vocab:       tokens,
		tok2id:      make(map[string]int32, len(tokens)),
		bpeRanks:    make(map[string]int, len(merges)),
		byteDecoder: make(map[rune]byte, 256),
		specialRe:   regexp.MustCompile(`(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<think>|</think>|<\|begin_of_text\|>|<\|end_of_text\|>|<\|start_header_id\|>|<\|end_header_id\|>|<\|eot_id\|>)`),
		patRe:       regexp.MustCompile(`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+`),
		cache:       make(map[string][]string, 4096),
	}
	for i, tok := range tokens {
		t.tok2id[tok] = int32(i)
	}
	for rank, m := range merges {
		t.bpeRanks[m] = rank
	}
	t.buildByteMaps()
	return t
}

func (t *Tokenizer) buildByteMaps() {
	var bs []int
	for b := int('!'); b <= int('~'); b++ {
		bs = append(bs, b)
	}
	for b := 0xA1; b <= 0xAC; b++ {
		bs = append(bs, b)
	}
	for b := 0xAE; b <= 0xFF; b++ {
		bs = append(bs, b)
	}
	present := make([]bool, 256)
	cs := make([]int, len(bs))
	copy(cs, bs)
	for _, b := range bs {
		present[b] = true
	}
	n := 0
	for b := 0; b < 256; b++ {
		if !present[b] {
			bs = append(bs, b)
			cs = append(cs, 256+n)
			n++
		}
	}
	for i := range bs {
		r := rune(cs[i])
		t.byteEncoder[bs[i]] = r
		t.byteDecoder[r] = byte(bs[i])
	}
}

func (t *Tokenizer) bpe(token string) []string {
	if cached, ok := t.cache[token]; ok {
		return cached
	}
	runes := []rune(token)
	if len(runes) <= 1 {
		return []string{token}
	}
	word := make([]string, len(runes))
	for i, r := range runes {
		word[i] = string(r)
	}

	const inf = int(1e9)
	for len(word) > 1 {
		bestRank := inf
		bestFirst, bestSecond := "", ""
		for i := 0; i < len(word)-1; i++ {
			key := word[i] + " " + word[i+1]
			if r, ok := t.bpeRanks[key]; ok && r < bestRank {
				bestRank = r
				bestFirst = word[i]
				bestSecond = word[i+1]
			}
		}
		if bestRank == inf {
			break
		}
		next := make([]string, 0, len(word))
		for i := 0; i < len(word); {
			if i < len(word)-1 && word[i] == bestFirst && word[i+1] == bestSecond {
				next = append(next, bestFirst+bestSecond)
				i += 2
			} else {
				next = append(next, word[i])
				i++
			}
		}
		word = next
	}

	if len(t.cache) >= 65536 {
		clear(t.cache)
	}
	t.cache[token] = word
	return word
}

func (t *Tokenizer) Encode(text string) []int32 {
	var ids []int32
	locs := t.specialRe.FindAllStringIndex(text, -1)
	emitPlain := func(chunk string) {
		if chunk == "" {
			return
		}
		for _, m := range t.patRe.FindAllString(chunk, -1) {
			var sb strings.Builder
			sb.Grow(len(m) * 2)
			for i := 0; i < len(m); i++ {
				sb.WriteRune(t.byteEncoder[m[i]])
			}
			for _, piece := range t.bpe(sb.String()) {
				if id, ok := t.tok2id[piece]; ok {
					ids = append(ids, id)
				}
			}
		}
	}

	pos := 0
	for _, loc := range locs {
		if loc[0] > pos {
			emitPlain(text[pos:loc[0]])
		}
		sp := text[loc[0]:loc[1]]
		if id, ok := t.tok2id[sp]; ok {
			ids = append(ids, id)
		} else {
			emitPlain(sp)
		}
		pos = loc[1]
	}
	if pos < len(text) {
		emitPlain(text[pos:])
	}
	return ids
}

func (t *Tokenizer) Decode(ids []int32) string {
	var raw []byte
	for _, id := range ids {
		if id < 0 || int(id) >= len(t.vocab) {
			continue
		}
		for _, r := range t.vocab[id] {
			if b, ok := t.byteDecoder[r]; ok {
				raw = append(raw, b)
			}
		}
	}
	return string(raw)
}

func (t *Tokenizer) EOSIDs(extraEOS int) map[int32]bool {
	eos := make(map[int32]bool)
	for _, s := range []string{"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>"} {
		if id, ok := t.tok2id[s]; ok {
			eos[id] = true
		}
	}
	if extraEOS >= 0 {
		eos[int32(extraEOS)] = true
	}
	return eos
}
