// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package pagedkv

import (
	"errors"
	"fmt"
)

const BlockTokens = 16

var (
	ErrOutOfBlocks  = errors.New("pagedkv: out of physical KV blocks")
	ErrInvalidBlock = errors.New("pagedkv: invalid physical block id")
	ErrUnknownSeq   = errors.New("pagedkv: unknown sequence id")
)

// BlockManager mirrors `include/hpkia/paged_kv.hpp` for 16-token physical KV blocks
// with reference-counted prefix sharing and Continuous Batching support.
type BlockManager struct {
	totalBlocks int
	freeBlocks  []int
	refCounts   []int
	pageTables  map[uint64][]int
}

func NewBlockManager(totalBlocks int) *BlockManager {
	if totalBlocks < 0 {
		totalBlocks = 0
	}
	free := make([]int, totalBlocks)
	for i := 0; i < totalBlocks; i++ {
		free[i] = totalBlocks - 1 - i
	}
	return &BlockManager{
		totalBlocks: totalBlocks,
		freeBlocks:  free,
		refCounts:   make([]int, totalBlocks),
		pageTables:  make(map[uint64][]int),
	}
}

func (m *BlockManager) AllocateBlock() (int, error) {
	if len(m.freeBlocks) == 0 {
		return -1, ErrOutOfBlocks
	}
	blk := m.freeBlocks[len(m.freeBlocks)-1]
	m.freeBlocks = m.freeBlocks[:len(m.freeBlocks)-1]
	m.refCounts[blk] = 1
	return blk, nil
}

func (m *BlockManager) RetainBlock(blk int) error {
	if blk < 0 || blk >= m.totalBlocks || m.refCounts[blk] <= 0 {
		return fmt.Errorf("%w: %d", ErrInvalidBlock, blk)
	}
	m.refCounts[blk]++
	return nil
}

func (m *BlockManager) ReleaseBlock(blk int) {
	if blk < 0 || blk >= m.totalBlocks || m.refCounts[blk] <= 0 {
		return
	}
	m.refCounts[blk]--
	if m.refCounts[blk] == 0 {
		m.freeBlocks = append(m.freeBlocks, blk)
	}
}

func (m *BlockManager) EnsureCapacity(seqID uint64, seqLen int) ([]int, error) {
	needed := (seqLen + BlockTokens - 1) / BlockTokens
	tbl := m.pageTables[seqID]
	for len(tbl) < needed {
		blk, err := m.AllocateBlock()
		if err != nil {
			m.pageTables[seqID] = tbl
			return nil, err
		}
		tbl = append(tbl, blk)
	}
	m.pageTables[seqID] = tbl
	return tbl, nil
}

func (m *BlockManager) ForkPrefix(srcSeqID, dstSeqID uint64, prefixBlocks int) error {
	src, ok := m.pageTables[srcSeqID]
	if !ok {
		return fmt.Errorf("%w: %d", ErrUnknownSeq, srcSeqID)
	}
	if _, exists := m.pageTables[dstSeqID]; exists {
		m.FreeSequence(dstSeqID)
	}
	n := prefixBlocks
	if n > len(src) {
		n = len(src)
	}
	dst := make([]int, 0, n)
	for i := 0; i < n; i++ {
		if err := m.RetainBlock(src[i]); err != nil {
			return err
		}
		dst = append(dst, src[i])
	}
	m.pageTables[dstSeqID] = dst
	return nil
}

func (m *BlockManager) FreeSequence(seqID uint64) {
	tbl, ok := m.pageTables[seqID]
	if !ok {
		return
	}
	for _, blk := range tbl {
		m.ReleaseBlock(blk)
	}
	delete(m.pageTables, seqID)
}

func (m *BlockManager) FreeBlockCount() int  { return len(m.freeBlocks) }
func (m *BlockManager) TotalBlockCount() int { return m.totalBlocks }
func (m *BlockManager) RefCount(blk int) int {
	if blk < 0 || blk >= m.totalBlocks {
		return 0
	}
	return m.refCounts[blk]
}
