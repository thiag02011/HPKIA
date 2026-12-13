// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package usecases

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"hpkia/internal/application/ports"
	"hpkia/internal/domain"
	"hpkia/pkg/hpkiaformat"
)

type NodeService struct {
	hwProbe    ports.HardwareProbePort
	worker     ports.EngineWorkerPort
	cartridges ports.CartridgeRepositoryPort
	jobs       ports.JobRepositoryPort

	mu             sync.Mutex
	activeAlias    string
	activePath     string
	activeArch     string
	activeStat     ports.WorkerStatus
	defaultMaxSeq  int
	defaultKVDType string
}

// SetRuntimeDefaults sets default max_seq and kv_dtype overrides used by
// EnsureLoaded whenever a request does not specify explicit overrides.
func (s *NodeService) SetRuntimeDefaults(maxSeq int, kvDType string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if maxSeq > 0 {
		s.defaultMaxSeq = maxSeq
	}
	if strings.TrimSpace(kvDType) != "" {
		s.defaultKVDType = strings.ToLower(strings.TrimSpace(kvDType))
	}
}

func NewNodeService(
	hw ports.HardwareProbePort,
	wk ports.EngineWorkerPort,
	cr ports.CartridgeRepositoryPort,
	jr ports.JobRepositoryPort,
) *NodeService {
	return &NodeService{
		hwProbe:    hw,
		worker:     wk,
		cartridges: cr,
		jobs:       jr,
	}
}

func (s *NodeService) InspectHardware(ctx context.Context) (domain.HardwareSnapshot, error) {
	hw, err := s.hwProbe.Inspect(ctx)
	if err != nil {
		return domain.HardwareSnapshot{}, err
	}
	if s.jobs != nil {
		_ = s.jobs.SaveHardware(ctx, hw)
	}
	return hw, nil
}

// RegisterCartridge parses a `.hpkia` binary header and registers it in SQLite WAL.
func (s *NodeService) RegisterCartridge(ctx context.Context, alias string, hpkiaPath string) (domain.CartridgeArtifact, error) {
	absPath, err := filepath.Abs(hpkiaPath)
	if err != nil {
		return domain.CartridgeArtifact{}, err
	}
	hdr, err := hpkiaformat.ReadHeader(absPath)
	if err != nil {
		return domain.CartridgeArtifact{}, err
	}
	if alias == "" {
		base := filepath.Base(absPath)
		alias = strings.TrimSuffix(base, filepath.Ext(base))
	}
	if err := ValidateModelAlias(alias); err != nil {
		return domain.CartridgeArtifact{}, err
	}

	prof := domain.CompressionProfile(hdr.Meta.Profile)
	if !domain.IsValidProfile(prof) {
		return domain.CartridgeArtifact{}, fmt.Errorf("unsupported profile %q in %s", hdr.Meta.Profile, absPath)
	}

	srcHash := shortHash("src|" + absPath)
	src := domain.ModelSource{
		ID:         "src_" + srcHash,
		SourceURI:  "file://" + filepath.ToSlash(absPath),
		Arch:       hdr.Meta.Arch,
		BlockCount: hdr.Meta.BlockCount,
		HiddenDim:  hdr.Meta.Dim,
		NKV:        hdr.Meta.NKV,
		HeadDim:    hdr.Meta.ResolvedHeadDim(),
		SHA256:     shortHash(fmt.Sprintf("%s|%d|%d", absPath, hdr.FileSizeBytes, hdr.PayloadOffset)),
		LocalPath:  absPath,
		SizeBytes:  hdr.FileSizeBytes,
	}
	if err := s.cartridges.UpsertSource(ctx, src); err != nil {
		return domain.CartridgeArtifact{}, fmt.Errorf("upsert source: %w", err)
	}

	hasV11 := prof == domain.ProfileP3D || prof == domain.ProfileP3DPlus || prof == domain.ProfileV11GPTQ
	art := domain.CartridgeArtifact{
		ID:            "cart_" + shortHash("cart|"+absPath),
		SourceID:      src.ID,
		ModelAlias:    alias,
		Profile:       prof,
		HasV11GPTQ:    hasV11,
		KDSteps:       hdr.Meta.KDSteps,
		FormatVersion: hdr.Meta.FormatVersion,
		FilePath:      absPath,
		FileSizeBytes: hdr.FileSizeBytes,
		SHA256:        src.SHA256,
		CreatedAt:     time.Now().UTC(),
	}
	if art.FormatVersion == "" {
		art.FormatVersion = "2.0"
	}
	if err := s.cartridges.SaveCartridge(ctx, art); err != nil {
		return domain.CartridgeArtifact{}, fmt.Errorf("save cartridge: %w", err)
	}
	return art, nil
}

// ScanDirectory registers all valid `*.hpkia` files found directly inside dir.
func (s *NodeService) ScanDirectory(ctx context.Context, dir string) ([]domain.CartridgeArtifact, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []domain.CartridgeArtifact
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(strings.ToLower(e.Name()), ".hpkia") {
			continue
		}
		full := filepath.Join(dir, e.Name())
		art, err := s.RegisterCartridge(ctx, "", full)
		if err != nil {
			continue // skip corrupt or legacy non-v2 files
		}
		out = append(out, art)
	}
	return out, nil
}

func (s *NodeService) ListCartridges(ctx context.Context) ([]domain.CartridgeArtifact, error) {
	return s.cartridges.ListCartridges(ctx)
}

func (s *NodeService) ActiveStatus(ctx context.Context) (string, ports.WorkerStatus, error) {
	s.mu.Lock()
	alias := s.activeAlias
	s.mu.Unlock()
	st, err := s.worker.Status(ctx)
	return alias, st, err
}

// EnsureLoaded guarantees that the cartridge for `alias` is loaded on the GPU worker.
func (s *NodeService) EnsureLoaded(ctx context.Context, alias string, maxSeqOverride int, kvOverride string, prefillOverride domain.PrefillMode) (ports.WorkerStatus, error) {
	if err := ValidateModelAlias(alias); err != nil {
		return ports.WorkerStatus{}, err
	}
	art, err := s.cartridges.FindByAlias(ctx, alias)
	if err != nil {
		return ports.WorkerStatus{}, err
	}
	if art == nil {
		return ports.WorkerStatus{}, fmt.Errorf("model %q not found in catalog", alias)
	}
	if _, err := os.Stat(art.FilePath); err != nil {
		return ports.WorkerStatus{}, fmt.Errorf("cartridge file missing on disk: %s", art.FilePath)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.activePath == art.FilePath && s.activeStat.Loaded {
		if st, err := s.worker.Status(ctx); err == nil && st.Loaded {
			s.activeStat = st
			return st, nil
		}
		s.activePath = ""
		s.activeStat = ports.WorkerStatus{}
	}

	hw, err := s.InspectHardware(ctx)
	if err != nil {
		return ports.WorkerStatus{}, err
	}
	src, err := s.cartridges.GetSource(ctx, art.SourceID)
	if err != nil {
		return ports.WorkerStatus{}, err
	}

	if maxSeqOverride <= 0 && s.defaultMaxSeq > 0 {
		maxSeqOverride = s.defaultMaxSeq
	}
	if (kvOverride == "" || kvOverride == "auto") && s.defaultKVDType != "" {
		kvOverride = s.defaultKVDType
	}

	plan := domain.NegotiateRuntimePlan(hw, src, *art, maxSeqOverride, kvOverride, prefillOverride, "")
	// Let the worker apply its exact post-weight CUDA memory check when no explicit override was passed.
	if maxSeqOverride <= 0 {
		plan.MaxSeq = 0
	}
	if kvOverride == "" || kvOverride == "auto" {
		plan.KVDType = "auto"
	}
	if prefillOverride == "" || prefillOverride == domain.PrefillAuto {
		plan.PrefillMode = domain.PrefillAuto
	}

	st, err := s.worker.StartRuntime(ctx, plan)
	if err != nil {
		return ports.WorkerStatus{}, err
	}
	if s.jobs != nil {
		_ = s.jobs.RecordSession(ctx, domain.InferenceSession{
			ID:                fmt.Sprintf("sess_%d", time.Now().UnixNano()),
			CartridgeID:       art.ID,
			HardwareID:        hw.ID,
			NegotiatedMaxSeq:  st.MaxSeq,
			NegotiatedKVDType: st.KVDType,
			PrefillMode:       string(st.PrefillMode),
			CUDAFreeMB:        st.FreeVRAMMB,
			StartedAt:         time.Now().UTC(),
		})
	}
	s.activeAlias = art.ModelAlias
	s.activePath = art.FilePath
	s.activeArch = st.Arch
	s.activeStat = st
	return st, nil
}

func (s *NodeService) GenerateRaw(
	ctx context.Context,
	alias string,
	prompt string,
	params domain.GenerationParams,
	numCtx int,
	onToken func(tok string) error,
) (domain.GenerationStats, error) {
	if _, err := s.EnsureLoaded(ctx, alias, numCtx, "auto", domain.PrefillAuto); err != nil {
		return domain.GenerationStats{}, err
	}
	return s.worker.GenerateStream(ctx, prompt, params, onToken)
}

func (s *NodeService) GenerateChat(
	ctx context.Context,
	alias string,
	messages []domain.ChatMessage,
	params domain.GenerationParams,
	numCtx int,
	onToken func(tok string) error,
) (domain.GenerationStats, error) {
	st, err := s.EnsureLoaded(ctx, alias, numCtx, "auto", domain.PrefillAuto)
	if err != nil {
		return domain.GenerationStats{}, err
	}
	prompt, defaultStops := domain.FormatChatPromptWithTools(st.Arch, messages, params.Tools, params.ThinkingMode)
	merged := params
	merged.Stop = mergeStops(defaultStops, params.Stop)
	stats, genErr := s.worker.GenerateStream(ctx, prompt, merged, onToken)
	if genErr != nil {
		s.mu.Lock()
		s.activePath = ""
		s.activeStat = ports.WorkerStatus{}
		s.mu.Unlock()
	}
	return stats, genErr
}

func ValidateModelAlias(alias string) error {
	if alias == "" {
		return errors.New("model alias cannot be empty")
	}
	if strings.Contains(alias, "..") || strings.ContainsAny(alias, `/\`) {
		return fmt.Errorf("invalid model alias %q: path traversal characters are forbidden", alias)
	}
	return nil
}

func mergeStops(a, b []string) []string {
	seen := make(map[string]struct{}, len(a)+len(b))
	out := make([]string, 0, len(a)+len(b))
	for _, s := range append(a, b...) {
		if s == "" {
			continue
		}
		if _, ok := seen[s]; !ok {
			seen[s] = struct{}{}
			out = append(out, s)
		}
	}
	return out
}

func shortHash(v string) string {
	sum := sha256.Sum256([]byte(v))
	return hex.EncodeToString(sum[:8])
}
