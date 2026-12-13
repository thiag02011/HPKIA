// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package pagedkv

import (
	"errors"
	"testing"
)

func TestBlockManagerAllocationAndExhaustion(t *testing.T) {
	bm := NewBlockManager(3)
	if bm.TotalBlockCount() != 3 || bm.FreeBlockCount() != 3 {
		t.Fatalf("unexpected initial counts: total=%d free=%d", bm.TotalBlockCount(), bm.FreeBlockCount())
	}

	b0, err := bm.AllocateBlock()
	if err != nil || b0 != 0 || bm.RefCount(b0) != 1 {
		t.Fatalf("AllocateBlock 0 failed: blk=%d ref=%d err=%v", b0, bm.RefCount(b0), err)
	}
	b1, _ := bm.AllocateBlock()
	b2, _ := bm.AllocateBlock()
	if bm.FreeBlockCount() != 0 {
		t.Fatalf("expected 0 free blocks, got %d", bm.FreeBlockCount())
	}

	// Exhausted pool returns ErrOutOfBlocks
	if _, err := bm.AllocateBlock(); !errors.Is(err, ErrOutOfBlocks) {
		t.Fatalf("expected ErrOutOfBlocks, got %v", err)
	}

	// Retain and release refcounting
	if err := bm.RetainBlock(b1); err != nil || bm.RefCount(b1) != 2 {
		t.Fatalf("RetainBlock failed: ref=%d err=%v", bm.RefCount(b1), err)
	}
	bm.ReleaseBlock(b1)
	if bm.RefCount(b1) != 1 || bm.FreeBlockCount() != 0 {
		t.Fatalf("block with refcount=1 must not be recycled yet")
	}
	bm.ReleaseBlock(b1)
	if bm.RefCount(b1) != 0 || bm.FreeBlockCount() != 1 {
		t.Fatalf("block with refcount=0 must be recycled")
	}

	// Invalid retain / out-of-range refcount & release safety
	if err := bm.RetainBlock(-1); !errors.Is(err, ErrInvalidBlock) {
		t.Fatalf("expected ErrInvalidBlock for -1, got %v", err)
	}
	if err := bm.RetainBlock(b1); !errors.Is(err, ErrInvalidBlock) {
		t.Fatalf("expected ErrInvalidBlock for unallocated block, got %v", err)
	}
	if bm.RefCount(99) != 0 {
		t.Fatal("out-of-bounds RefCount must return 0")
	}
	bm.ReleaseBlock(99) // no panic
	_ = b2
}

func TestBlockManagerEnsureCapacityForkPrefixAndFree(t *testing.T) {
	bm := NewBlockManager(6)

	// 33 tokens -> ceil(33/16) = 3 blocks
	tbl1, err := bm.EnsureCapacity(101, 33)
	if err != nil || len(tbl1) != 3 || bm.FreeBlockCount() != 3 {
		t.Fatalf("EnsureCapacity(33) failed: tbl=%v free=%d err=%v", tbl1, bm.FreeBlockCount(), err)
	}

	// Fork first 2 blocks (32-token shared system prompt) into sequence 202 (zero extra blocks!)
	if err := bm.ForkPrefix(101, 202, 2); err != nil {
		t.Fatalf("ForkPrefix failed: %v", err)
	}
	if bm.FreeBlockCount() != 3 {
		t.Fatalf("ForkPrefix should share blocks without allocating new ones, free=%d", bm.FreeBlockCount())
	}
	if bm.RefCount(tbl1[0]) != 2 || bm.RefCount(tbl1[1]) != 2 || bm.RefCount(tbl1[2]) != 1 {
		t.Fatalf("unexpected shared refcounts: %d %d %d", bm.RefCount(tbl1[0]), bm.RefCount(tbl1[1]), bm.RefCount(tbl1[2]))
	}

	// Extend sequence 202 to 48 tokens -> allocates only 1 additional private block
	tbl2, err := bm.EnsureCapacity(202, 48)
	if err != nil || len(tbl2) != 3 || bm.FreeBlockCount() != 2 {
		t.Fatalf("EnsureCapacity(202, 48) failed: tbl=%v free=%d err=%v", tbl2, bm.FreeBlockCount(), err)
	}
	if tbl2[0] != tbl1[0] || tbl2[1] != tbl1[1] || tbl2[2] == tbl1[2] {
		t.Fatalf("prefix blocks should be shared and tail block private: tbl1=%v tbl2=%v", tbl1, tbl2)
	}

	// Freeing seq 101 releases only its private tail block; shared prefix stays alive for seq 202
	bm.FreeSequence(101)
	if bm.FreeBlockCount() != 3 || bm.RefCount(tbl1[0]) != 1 || bm.RefCount(tbl1[2]) != 0 {
		t.Fatalf("FreeSequence(101) refcount mismatch: free=%d r0=%d r2=%d", bm.FreeBlockCount(), bm.RefCount(tbl1[0]), bm.RefCount(tbl1[2]))
	}

	// Freeing seq 202 releases everything back to pool
	bm.FreeSequence(202)
	if bm.FreeBlockCount() != 6 {
		t.Fatalf("expected all 6 blocks returned after freeing both seqs, got %d", bm.FreeBlockCount())
	}

	// Fork unknown sequence fails
	if err := bm.ForkPrefix(999, 303, 1); !errors.Is(err, ErrUnknownSeq) {
		t.Fatalf("expected ErrUnknownSeq, got %v", err)
	}
	// Negative capacity init clamps cleanly
	if z := NewBlockManager(-5); z.TotalBlockCount() != 0 {
		t.Fatalf("expected 0 total blocks for negative input, got %d", z.TotalBlockCount())
	}
}
