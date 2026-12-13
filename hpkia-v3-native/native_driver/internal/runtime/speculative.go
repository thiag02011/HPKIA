// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package runtime

import (
	"encoding/binary"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"hpkia-v3-driver/native_driver/internal/cuda"
)

type acceptPlan struct {
	accepted      int
	emit          []int32
	needDraftSync bool
}

// buildAcceptPlan compares draft tokens against target predictions (up to len(draft)+1)
// and returns the exact sequence to emit plus whether the draft model needs 1 catch-up forward.
func buildAcceptPlan(draft []int32, targetPreds []int32) acceptPlan {
	accepted := 0
	for i := 0; i < len(draft) && i < len(targetPreds); i++ {
		if targetPreds[i] == draft[i] {
			accepted++
		} else {
			emit := make([]int32, 0, accepted+1)
			emit = append(emit, draft[:accepted]...)
			emit = append(emit, targetPreds[i])
			return acceptPlan{
				accepted:      accepted,
				emit:          emit,
				needDraftSync: false,
			}
		}
	}
	emit := make([]int32, 0, accepted+1)
	emit = append(emit, draft[:accepted]...)
	if accepted < len(targetPreds) {
		emit = append(emit, targetPreds[accepted])
	}
	return acceptPlan{
		accepted:      accepted,
		emit:          emit,
		needDraftSync: accepted == len(draft) && len(draft) > 0,
	}
}

// verifyDraftBatch evaluates batchIDs = [curTok, d0, d1, ..., d_{K-1}] starting at startPos
// in a single batched pass on the target model, stopping lm_head projection immediately on the
// first mismatch to avoid wasted work on rejected suffix positions.
func (e *DenseEngine) verifyDraftBatch(
	batchIDs []int32,
	startPos int32,
	temp, topP float64,
	topK int,
	repPen float64,
	seen []int32,
) ([]int32, error) {
	S := len(batchIDs)
	if S == 0 {
		return nil, nil
	}
	greedyFast := temp <= 0.0 && (repPen <= 0.0 || repPen == 1.0)
	preds := make([]int32, 0, S)
	localSeen := seen

	if e.maxPrefillS >= S && e.cublas != nil && S >= 2 && S <= 8 {
		if err := e.forwardBatchChunk(batchIDs, startPos, true, true); err != nil {
			return nil, err
		}
		if greedyFast {
			var argBuf [32]byte
			if err := e.drv.MemcpyDtoHAsync(argBuf[:S*4], e.dArgmaxBatch, e.decodeStream); err != nil {
				return nil, err
			}
			if err := e.drv.StreamSync(e.decodeStream); err != nil {
				return nil, err
			}
			for j := 0; j < S; j++ {
				tok := int32(binary.LittleEndian.Uint32(argBuf[j*4:]))
				preds = append(preds, tok)
				if j < S-1 && tok != batchIDs[j+1] {
					break
				}
			}
			return preds, nil
		}
		for j := 0; j < S; j++ {
			lPtr := e.dLogitsBatch + cuda.DevPtr(uint64(j)*uint64(e.vocabSize)*4)
			aPtr := e.dArgmaxBatch + cuda.DevPtr(uint64(j)*4)
			tok, err := e.sampleFromPtr(lPtr, aPtr, false, temp, topP, topK, repPen, localSeen)
			if err != nil {
				return nil, err
			}
			preds = append(preds, tok)
			if j < S-1 {
				if tok != batchIDs[j+1] {
					break
				}
				localSeen = append(localSeen, tok)
			}
		}
		return preds, nil
	}

	// Fallback when batched prefill is unavailable (e.g., token-mode or S==1)
	for j := 0; j < S; j++ {
		if err := e.ForwardToken(batchIDs[j], startPos+int32(j), true); err != nil {
			return nil, err
		}
		tok, err := e.sampleNext(temp, topP, topK, repPen, localSeen)
		if err != nil {
			return nil, err
		}
		preds = append(preds, tok)
		if j < S-1 {
			if tok != batchIDs[j+1] {
				break
			}
			localSeen = append(localSeen, tok)
		}
	}
	return preds, nil
}

func tokenizersCompatible(target, draft *DenseEngine) error {
	tToks := target.meta.Tokens
	dToks := draft.meta.Tokens
	minLen := len(tToks)
	if len(dToks) < minLen {
		minLen = len(dToks)
	}
	if minLen == 0 {
		return fmt.Errorf("speculative empty vocabulary: target=%d draft=%d", len(tToks), len(dToks))
	}
	// Qwen2.5-0.5B (151936) and Qwen2.5-7B (152064) share identical BPE IDs with different
	// trailing padding; verify key token IDs match across the shared vocabulary prefix.
	probes := []int{0, 1, minLen / 4, minLen / 2, (3 * minLen) / 4, minLen - 1}
	for _, idx := range probes {
		if idx >= 0 && idx < minLen && tToks[idx] != dToks[idx] {
			return fmt.Errorf("speculative tokenizer mismatch at id %d: target=%q draft=%q", idx, tToks[idx], dToks[idx])
		}
	}
	return nil
}

// SpeculativeGenerateStream runs lossless speculative decoding using a small draft model
// (e.g., Qwen2.5-0.5B p2) verified in parallel by a larger target model (e.g., Qwen2.5-7B p2).
func SpeculativeGenerateStream(
	target *DenseEngine,
	draft *DenseEngine,
	prompt string,
	maxTokens int,
	temp, topP float64,
	topK int,
	repPen float64,
	specK int,
	stops []string,
	onToken func(string) error,
) (GenStats, error) {
	if target == nil || !target.loaded {
		return GenStats{}, fmt.Errorf("target cartridge not loaded")
	}
	if draft == nil || !draft.loaded {
		return target.GenerateStream(prompt, maxTokens, temp, topP, topK, repPen, stops, onToken)
	}
	if err := tokenizersCompatible(target, draft); err != nil {
		return GenStats{}, err
	}
	if specK <= 0 {
		specK = 5
	}
	if specK > 16 {
		specK = 16
	}

	ids := target.tok.Encode(prompt)
	if len(ids) == 0 {
		ids = []int32{0}
	}
	effMaxSeq := target.maxSeq
	if draft.maxSeq < effMaxSeq {
		effMaxSeq = draft.maxSeq
	}
	maxPrompt := effMaxSeq - 32
	if maxPrompt < 1 {
		maxPrompt = 1
	}
	if len(ids) > maxPrompt {
		ids = ids[len(ids)-maxPrompt:]
	}
	if maxTokens <= 0 {
		maxTokens = 512
	}
	avail := effMaxSeq - len(ids) - 2
	if avail < 1 {
		avail = 1
	}
	if maxTokens > avail {
		maxTokens = avail
	}

	t0 := time.Now()
	if err := target.prepareDynamicLMHead(ids); err != nil {
		return GenStats{}, err
	}
	if err := draft.prepareDynamicLMHead(ids); err != nil {
		return GenStats{}, err
	}
	if err := target.PrefillTokens(ids); err != nil {
		return GenStats{}, err
	}
	if err := draft.PrefillTokens(ids); err != nil {
		return GenStats{}, err
	}
	seen := append([]int32(nil), ids...)
	curTok, err := target.sampleNext(temp, topP, topK, repPen, seen)
	if err != nil {
		return GenStats{}, err
	}
	tPrefillEnd := time.Now()

	maxStopLen := 0
	var activeStops []string
	for _, s := range stops {
		if s != "" {
			activeStops = append(activeStops, s)
			if len(s) > maxStopLen {
				maxStopLen = len(s)
			}
		}
	}

	var gen []int32
	emittedLen := 0
	emitOne := func(tok int32) (stopNow bool, err error) {
		if target.eosIDs[tok] {
			return true, nil
		}
		gen = append(gen, tok)
		seen = append(seen, tok)
		decoded := target.tok.Decode(gen)
		for _, s := range activeStops {
			if idx := strings.Index(decoded, s); idx != -1 {
				if idx > emittedLen && onToken != nil {
					if err := onToken(decoded[emittedLen:idx]); err != nil {
						return true, err
					}
				}
				emittedLen = idx
				return true, nil
			}
		}
		safeEnd := len(decoded)
		if maxStopLen > 1 {
			safeEnd -= (maxStopLen - 1)
		}
		for safeEnd > emittedLen && safeEnd < len(decoded) && !utf8.RuneStart(decoded[safeEnd]) {
			safeEnd--
		}
		if safeEnd > emittedLen && onToken != nil {
			if err := onToken(decoded[emittedLen:safeEnd]); err != nil {
				return true, err
			}
			emittedLen = safeEnd
		}
		return len(gen) >= maxTokens, nil
	}

	// Emit the initial token predicted from prompt prefill
	stopNow, err := emitOne(curTok)
	if err != nil {
		return GenStats{}, err
	}

	curPos := int32(len(ids))
	totalDraft := 0
	totalAccepted := 0
	draftToks := make([]int32, 0, specK)
	verifyBatch := make([]int32, 0, specK+1)
	draftSeen := make([]int32, 0, len(seen)+maxTokens)

	for !stopNow && len(gen) < maxTokens && int(curPos) < effMaxSeq-1 {
		rem := maxTokens - len(gen)
		maxSteps := effMaxSeq - 1 - int(curPos)
		k := specK
		if rem-1 < k {
			k = rem - 1
		}
		if maxSteps-1 < k {
			k = maxSteps - 1
		}

		// If only 1 token left, run standard single target step
		if k <= 0 {
			if err := target.ForwardToken(curTok, curPos, true); err != nil {
				return GenStats{}, err
			}
			nextTok, err := target.sampleNext(temp, topP, topK, repPen, seen)
			if err != nil {
				return GenStats{}, err
			}
			stopNow, err = emitOne(nextTok)
			if err != nil {
				return GenStats{}, err
			}
			curTok = nextTok
			curPos++
			break
		}

		// 1. Draft K candidate tokens aligning repeat_penalty with target's accumulated seen history
		draftToks = draftToks[:0]
		draftSeen = append(draftSeen[:0], seen...)
		dIn := curTok
		for step := 0; step < k; step++ {
			if err := draft.ForwardToken(dIn, curPos+int32(step), true); err != nil {
				return GenStats{}, err
			}
			dTok, err := draft.sampleNext(0.0, 1.0, 0, repPen, draftSeen)
			if err != nil {
				return GenStats{}, err
			}
			if dTok < 0 || int(dTok) >= target.vocabSize {
				break
			}
			draftToks = append(draftToks, dTok)
			draftSeen = append(draftSeen, dTok)
			dIn = dTok
			if target.eosIDs[dTok] {
				break
			}
		}
		totalDraft += len(draftToks)

		// 2. Verify [curTok, draftToks...] in 1 batched pass on target model
		verifyBatch = append(verifyBatch[:0], curTok)
		verifyBatch = append(verifyBatch, draftToks...)
		preds, err := target.verifyDraftBatch(verifyBatch, curPos, temp, topP, topK, repPen, seen)
		if err != nil {
			return GenStats{}, err
		}

		plan := buildAcceptPlan(draftToks, preds)
		totalAccepted += plan.accepted

		// 3. Emit accepted draft tokens + target correction/bonus token
		for _, tok := range plan.emit {
			stopNow, err = emitOne(tok)
			if err != nil {
				return GenStats{}, err
			}
			if stopNow {
				break
			}
		}
		if stopNow {
			break
		}

		// 4. Keep draft KV-cache aligned when all K draft tokens were accepted
		if plan.needDraftSync {
			lastDraftPos := curPos + int32(len(draftToks))
			if err := draft.ForwardToken(draftToks[len(draftToks)-1], lastDraftPos, false); err != nil {
				return GenStats{}, err
			}
		}

		curTok = plan.emit[len(plan.emit)-1]
		curPos += int32(len(plan.emit))
	}

	// Flush remaining buffered bytes before stop sequences
	if len(gen) > 0 && onToken != nil {
		decoded := target.tok.Decode(gen)
		hitStop := false
		for _, s := range activeStops {
			if strings.Contains(decoded, s) {
				hitStop = true
				break
			}
		}
		if !hitStop && len(decoded) > emittedLen {
			if err := onToken(decoded[emittedLen:]); err != nil {
				return GenStats{}, err
			}
		}
	}

	return GenStats{
		PromptTokens:     len(ids),
		CompletionTokens: len(gen),
		PrefillNS:        tPrefillEnd.Sub(t0).Nanoseconds(),
		EvalNS:           time.Since(tPrefillEnd).Nanoseconds(),
		DraftTokens:      totalDraft,
		AcceptedTokens:   totalAccepted,
	}, nil
}
