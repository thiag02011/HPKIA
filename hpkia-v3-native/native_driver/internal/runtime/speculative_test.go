// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package runtime

import (
	"errors"
	"strings"
	"testing"
)

func TestSpeculativeAcceptPlan(t *testing.T) {
	// Case A: All 4 draft tokens accepted -> emits 4 draft + 1 bonus = 5 tokens, needs draft sync on last draft token.
	draft := []int32{10, 20, 30, 40}
	target := []int32{10, 20, 30, 40, 50}
	plan := buildAcceptPlan(draft, target)
	if plan.accepted != 4 {
		t.Fatalf("full accept: got accepted=%d, want 4", plan.accepted)
	}
	if !plan.needDraftSync {
		t.Fatalf("full accept: expected needDraftSync=true")
	}
	if len(plan.emit) != 5 || plan.emit[4] != 50 {
		t.Fatalf("full accept: got emit=%v, want [10 20 30 40 50]", plan.emit)
	}

	// Case B: Partial acceptance (2 match, 3rd mismatches: target predicts 99 instead of 30).
	targetPartial := []int32{10, 20, 99}
	plan2 := buildAcceptPlan(draft, targetPartial)
	if plan2.accepted != 2 {
		t.Fatalf("partial accept: got accepted=%d, want 2", plan2.accepted)
	}
	if plan2.needDraftSync {
		t.Fatalf("partial accept: expected needDraftSync=false")
	}
	if len(plan2.emit) != 3 || plan2.emit[0] != 10 || plan2.emit[1] != 20 || plan2.emit[2] != 99 {
		t.Fatalf("partial accept: got emit=%v, want [10 20 99]", plan2.emit)
	}

	// Case C: Zero acceptance (1st mismatches: target predicts 77 instead of 10).
	targetZero := []int32{77}
	plan3 := buildAcceptPlan(draft, targetZero)
	if plan3.accepted != 0 {
		t.Fatalf("zero accept: got accepted=%d, want 0", plan3.accepted)
	}
	if plan3.needDraftSync {
		t.Fatalf("zero accept: expected needDraftSync=false")
	}
	if len(plan3.emit) != 1 || plan3.emit[0] != 77 {
		t.Fatalf("zero accept: got emit=%v, want [77]", plan3.emit)
	}
}

func TestSpeculativeGreedyEquivalenceAndVocabGuard(t *testing.T) {
	dir := t.TempDir()
	cartPath := buildSyntheticHPKIA(t, dir, "mock_spec_p2.hpkia", "qwen2", "p2", "fp8", "rvq_g4_l2", "rvq_g4_l3", "", true, false)

	drvT := newMockDriver(6000)
	drvT.argmaxSeq = []int32{4, 4, 4, 4, 4, 4, 4, 4, 4, 4} // "world"
	target, err := NewDenseEngineWithDriver(drvT, v3RepoRoot(t))
	if err != nil {
		t.Fatalf("NewDenseEngineWithDriver target: %v", err)
	}
	defer target.Close()
	if err := target.Load(cartPath, 32, "q8_0"); err != nil {
		t.Fatalf("target.Load: %v", err)
	}

	drvD := newMockDriver(6000)
	drvD.argmaxSeq = []int32{4, 4, 4, 4, 4, 4, 4, 4, 4, 4} // matches target -> 100% acceptance
	draft, err := NewDenseEngineWithDriver(drvD, v3RepoRoot(t))
	if err != nil {
		t.Fatalf("NewDenseEngineWithDriver draft: %v", err)
	}
	defer draft.Close()
	if err := draft.Load(cartPath, 32, "q8_0"); err != nil {
		t.Fatalf("draft.Load: %v", err)
	}

	var baseOut strings.Builder
	baseStats, err := target.GenerateStream("hello", 6, 0.0, 0.95, 0, 1.0, nil, func(s string) error {
		baseOut.WriteString(s)
		return nil
	})
	if err != nil {
		t.Fatalf("base GenerateStream: %v", err)
	}

	drvT.argmaxIdx = 0
	drvD.argmaxIdx = 0
	var specOut strings.Builder
	specStats, err := SpeculativeGenerateStream(target, draft, "hello", 6, 0.0, 0.95, 0, 1.0, 3, nil, func(s string) error {
		specOut.WriteString(s)
		return nil
	})
	if err != nil {
		t.Fatalf("SpeculativeGenerateStream: %v", err)
	}
	if baseOut.String() != specOut.String() {
		t.Fatalf("greedy mismatch: base=%q vs spec=%q", baseOut.String(), specOut.String())
	}
	if specStats.CompletionTokens != baseStats.CompletionTokens {
		t.Fatalf("completion tokens mismatch: base=%d vs spec=%d", baseStats.CompletionTokens, specStats.CompletionTokens)
	}
	if specStats.DraftTokens == 0 || specStats.AcceptedTokens == 0 {
		t.Fatalf("expected non-zero draft/accepted stats, got draft=%d accepted=%d", specStats.DraftTokens, specStats.AcceptedTokens)
	}

	// Test mismatch path (draft proposes token 1 "hello", target always picks token 4 "world")
	drvT.argmaxIdx = 0
	drvD.argmaxSeq = []int32{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}
	drvD.argmaxIdx = 0
	var specMismatchOut strings.Builder
	mmStats, err := SpeculativeGenerateStream(target, draft, "hello", 6, 0.0, 0.95, 0, 1.0, 3, nil, func(s string) error {
		specMismatchOut.WriteString(s)
		return nil
	})
	if err != nil {
		t.Fatalf("SpeculativeGenerateStream mismatch path: %v", err)
	}
	if specMismatchOut.String() != baseOut.String() {
		t.Fatalf("greedy mismatch on rejection: base=%q vs spec=%q", baseOut.String(), specMismatchOut.String())
	}
	if mmStats.AcceptedTokens != 0 {
		t.Fatalf("expected 0 accepted tokens on full mismatch, got %d", mmStats.AcceptedTokens)
	}

	// Test stop sequence mid-batch ("hello", " ", "×", "é", "STOP", "world")
	drvT.argmaxSeq = []int32{1, 2, 3, 6, 5, 4}
	drvT.argmaxIdx = 0
	drvD.argmaxSeq = []int32{2, 3, 6, 5, 4}
	drvD.argmaxIdx = 0
	var stopOut strings.Builder
	_, err = SpeculativeGenerateStream(target, draft, "hello", 16, 0.0, 0.95, 0, 1.0, 4, []string{"STOP"}, func(s string) error {
		stopOut.WriteString(s)
		return nil
	})
	if err != nil {
		t.Fatalf("SpeculativeGenerateStream stop: %v", err)
	}
	if stopOut.String() != "hello ×é" {
		t.Fatalf("stop streamed text = %q, want %q", stopOut.String(), "hello ×é")
	}

	// Test cancellation mid-batch stops cleanly
	errStop := errors.New("cancel")
	emitted := 0
	drvT.argmaxSeq = []int32{4, 4, 4, 4, 4, 4, 4, 4}
	drvT.argmaxIdx = 0
	drvD.argmaxSeq = []int32{4, 4, 4, 4, 4, 4, 4, 4}
	drvD.argmaxIdx = 0
	_, err = SpeculativeGenerateStream(target, draft, "hello", 10, 0.0, 0.95, 0, 1.0, 4, nil, func(s string) error {
		emitted++
		if emitted >= 2 {
			return errStop
		}
		return nil
	})
	if !errors.Is(err, errStop) {
		t.Fatalf("expected cancel error, got %v", err)
	}
	if emitted != 2 {
		t.Fatalf("expected exact 2 emissions before cancel, got %d", emitted)
	}

	// Test sampled mode (temp=0.2, repPen=1.1) works cleanly
	drvT.logitsValue = []float32{-10, -10, -10, -10, 8.0, -10, -10, -10}
	drvD.argmaxIdx = 0
	var sampOut strings.Builder
	sampStats, err := SpeculativeGenerateStream(target, draft, "hello", 5, 0.2, 0.95, 0, 1.1, 3, nil, func(s string) error {
		sampOut.WriteString(s)
		return nil
	})
	if err != nil {
		t.Fatalf("sampled SpeculativeGenerateStream: %v", err)
	}
	if sampStats.CompletionTokens != 5 {
		t.Fatalf("sampled completion tokens=%d, want 5", sampStats.CompletionTokens)
	}

	// Padded vocab size difference (e.g. Qwen2.5-7B 152064 vs 0.5B 151936) with same tokens must succeed
	draft.vocabSize = target.vocabSize + 128
	if _, err := SpeculativeGenerateStream(target, draft, "hello", 4, 0.0, 0.95, 0, 1.0, 3, nil, nil); err != nil {
		t.Fatalf("expected padded vocab compatibility to succeed, got %v", err)
	}

	// Truly incompatible tokenizer (different token string) must fail cleanly
	origTok := draft.meta.Tokens[1]
	draft.meta.Tokens[1] = "<different_bpe>"
	if _, err := SpeculativeGenerateStream(target, draft, "hello", 4, 0.0, 0.95, 0, 1.0, 3, nil, nil); err == nil {
		t.Fatalf("expected error on incompatible tokenizer, got nil")
	}
	draft.meta.Tokens[1] = origTok
}


func TestDynamicLMHeadVocabSelectionAndPromptInjection(t *testing.T) {
	dir := t.TempDir()
	cartPath := buildSyntheticHPKIA(t, dir, "mock_dyn_p2.hpkia", "qwen2", "p2", "fp8", "rvq_g4_l2", "rvq_g4_l3", "", true, false)

	drv := newMockDriver(6000)
	drv.argmaxSeq = []int32{2, 2, 2, 2}
	eng, err := NewDenseEngineWithDriver(drv, v3RepoRoot(t))
	if err != nil {
		t.Fatalf("NewDenseEngineWithDriver: %v", err)
	}
	defer eng.Close()
	if err := eng.Load(cartPath, 32, "q8_0"); err != nil {
		t.Fatalf("Load: %v", err)
	}

	// Simulate large vocabSize=152064 for validation rules on count vs percentage
	origVocab := eng.vocabSize
	eng.vocabSize = 152064
	if _, err := eng.SetLMHeadVocab(500); err == nil {
		t.Fatalf("expected error for lmhead_vocab=500 (<1000), got nil")
	}
	eng.vocabSize = origVocab

	// Percentage mode on synthetic 8-token vocab: 0.5 -> base=4, prompt injects token 6
	gotBase, err := eng.SetLMHeadVocab(0.5)
	if err != nil {
		t.Fatalf("SetLMHeadVocab(0.5): %v", err)
	}
	if gotBase != 4 {
		t.Fatalf("gotBase=%d, want 4", gotBase)
	}
	if err := eng.prepareDynamicLMHead([]int32{1, 6}); err != nil {
		t.Fatalf("prepareDynamicLMHead: %v", err)
	}
	found6 := false
	for i := 0; i < eng.activeVocabActual; i++ {
		if eng.activeIDs[i] == 6 {
			found6 = true
		}
	}
	if !found6 {
		t.Fatalf("expected prompt token 6 to be injected into activeIDs, got %v (actual=%d)", eng.activeIDs, eng.activeVocabActual)
	}

	// Sampled mode with dynamic LM-head must map local index back to real vocab ID
	drv.logitsValue = []float32{-10, -10, -10, -10, 9.0, -10, -10, -10} // index 4 in activeIDs (which is EOS or token 6)
	tok, err := eng.sampleNext(0.2, 0.95, 0, 1.1, []int32{1})
	if err != nil {
		t.Fatalf("sampleNext dynamic: %v", err)
	}
	if tok != eng.activeIDs[4] {
		t.Fatalf("sampleNext dynamic returned %d, want activeIDs[4]=%d", tok, eng.activeIDs[4])
	}

	// Disable dynamic LM-head with 0
	fullV, err := eng.SetLMHeadVocab(0)
	if err != nil || fullV != origVocab || eng.activeVocabBase != 0 {
		t.Fatalf("disable dynamic failed: fullV=%d err=%v base=%d", fullV, err, eng.activeVocabBase)
	}
}
