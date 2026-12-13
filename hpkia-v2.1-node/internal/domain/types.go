// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package domain

import (
	"encoding/json"
	"strings"
	"time"
)

type GPUVendor string

const (
	VendorNVIDIA GPUVendor = "nvidia"
	VendorAMD    GPUVendor = "amd"
	VendorCPU    GPUVendor = "cpu"
)

type CompressionProfile string

const (
	ProfileP1      CompressionProfile = "p1"
	ProfileP2      CompressionProfile = "p2"
	ProfileP3A     CompressionProfile = "p3a"
	ProfileP3B     CompressionProfile = "p3b"
	ProfileP3BPlus CompressionProfile = "p3b_plus"
	ProfileP3C     CompressionProfile = "p3c"
	ProfileP3D     CompressionProfile = "p3d"
	ProfileP3DPlus CompressionProfile = "p3d_plus"
	ProfileV11GPTQ CompressionProfile = "v11_gptq"
	ProfileMoEAsym CompressionProfile = "moe_asym"
)

func IsValidProfile(p CompressionProfile) bool {
	switch p {
	case ProfileP1, ProfileP2, ProfileP3A, ProfileP3B, ProfileP3BPlus,
		ProfileP3C, ProfileP3D, ProfileP3DPlus, ProfileV11GPTQ, ProfileMoEAsym:
		return true
	default:
		return false
	}
}

type PrefillMode string

const (
	PrefillAuto     PrefillMode = "auto"
	PrefillFull     PrefillMode = "full"
	PrefillChunk512 PrefillMode = "chunk512"
)

const (
	WDDMSafeReserveMB        = 350
	PrefillFullThresholdMB   = 400
	RuntimeContextOverheadMB = 550
)

type HardwareSnapshot struct {
	ID           string    `json:"id" db:"id"`
	GPUName      string    `json:"gpu_name" db:"gpu_name"`
	Vendor       GPUVendor `json:"vendor" db:"vendor"`
	OSDriverMode string    `json:"os_driver_mode" db:"os_driver_mode"` // "windows_wddm" | "linux_headless"
	VRAMTotalMB  int       `json:"vram_total_mb" db:"vram_total_mb"`
	VRAMFreeMB   int       `json:"vram_free_mb" db:"vram_free_mb"`
	VRAMUsableMB int       `json:"vram_usable_mb" db:"vram_usable_mb"`
	DetectedAt   time.Time `json:"detected_at" db:"detected_at"`
}

type ModelSource struct {
	ID         string `json:"id" db:"id"`
	SourceURI  string `json:"source_uri" db:"source_uri"`
	Arch       string `json:"arch" db:"arch"` // "qwen2", "qwen3", "llama", "mistral", "qwen2moe"
	BlockCount int    `json:"block_count" db:"block_count"`
	HiddenDim  int    `json:"hidden_dim" db:"hidden_dim"`
	NKV        int    `json:"n_kv" db:"n_kv"`
	HeadDim    int    `json:"head_dim" db:"head_dim"`
	SHA256     string `json:"sha256" db:"sha256"`
	LocalPath  string `json:"local_path" db:"local_path"`
	SizeBytes  int64  `json:"size_bytes" db:"size_bytes"`
}

type CartridgeArtifact struct {
	ID            string             `json:"id" db:"id"`
	SourceID      string             `json:"source_id" db:"source_id"`
	ModelAlias    string             `json:"model_alias" db:"model_alias"`
	Profile       CompressionProfile `json:"profile" db:"profile"`
	HasV11GPTQ    bool               `json:"has_v11_gptq" db:"has_v11_gptq"`
	KDSteps       int                `json:"kd_steps" db:"kd_steps"`
	FormatVersion string             `json:"format_version" db:"format_version"`
	FilePath      string             `json:"file_path" db:"file_path"`
	FileSizeBytes int64              `json:"file_size_bytes" db:"file_size_bytes"`
	SHA256        string             `json:"sha256" db:"sha256"`
	CreatedAt     time.Time          `json:"created_at" db:"created_at"`
}

type OptimizationSpec struct {
	Profile        CompressionProfile `json:"profile"`
	EnableV11GPTQ  bool               `json:"enable_v11_gptq"`
	KDSteps        int                `json:"kd_steps"`
	KDTrainFrom    int                `json:"kd_train_from"` // -1 = auto
	KDLearningRate float64            `json:"kd_lr"`
	OutputPath     string             `json:"output_path"`
}

type RuntimePlan struct {
	CartridgePath string      `json:"cartridge_path"`
	Arch          string      `json:"arch,omitempty"`
	MaxSeq        int         `json:"max_seq"`
	KVDType       string      `json:"kv_dtype"`     // "fp8" | "bf16"
	PrefillMode   PrefillMode `json:"prefill_mode"` // "full" | "chunk512"
	MoEDynThresh  float64     `json:"moe_dyn_thresh"`
	DraftPath     string      `json:"draft_path,omitempty"`
	DraftK        int         `json:"draft_k,omitempty"`
	EstFreeMB     int         `json:"est_free_mb"`
}

type ToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type ToolCall struct {
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function ToolCallFunction `json:"function"`
}

type ChatMessage struct {
	Role       string     `json:"role"`
	Content    string     `json:"content"`
	Name       string     `json:"name,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
}

// UnmarshalJSON accepts string, null, or OpenAI multi-part content arrays
// (e.g. [{"type":"text","text":"..."}]) used by OpenCode / AI SDK clients.
func (m *ChatMessage) UnmarshalJSON(data []byte) error {
	type rawMsg struct {
		Role       string          `json:"role"`
		Content    json.RawMessage `json:"content"`
		Name       string          `json:"name,omitempty"`
		ToolCallID string          `json:"tool_call_id,omitempty"`
		ToolCalls  []ToolCall      `json:"tool_calls,omitempty"`
	}
	var rm rawMsg
	if err := json.Unmarshal(data, &rm); err != nil {
		return err
	}
	m.Role = rm.Role
	m.Name = rm.Name
	m.ToolCallID = rm.ToolCallID
	m.ToolCalls = rm.ToolCalls
	m.Content = ""
	raw := strings.TrimSpace(string(rm.Content))
	if raw == "" || raw == "null" {
		return nil
	}
	var s string
	if err := json.Unmarshal(rm.Content, &s); err == nil {
		m.Content = s
		return nil
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(rm.Content, &parts); err == nil {
		var sb strings.Builder
		for _, p := range parts {
			if p.Text != "" {
				sb.WriteString(p.Text)
			}
		}
		m.Content = sb.String()
		return nil
	}
	m.Content = raw
	return nil
}

type GenerationParams struct {
	MaxTokens     int               `json:"max_tokens"`
	Temperature   float64           `json:"temperature"`
	TopP          float64           `json:"top_p"`
	TopK          int               `json:"top_k"`
	RepeatPenalty float64           `json:"repeat_penalty"`
	Stop          []string          `json:"stop,omitempty"`
	ThinkingMode  string            `json:"thinking_mode,omitempty"` // "auto" | "on" | "off"
	Seed          int64             `json:"seed,omitempty"`
	Tools         []json.RawMessage `json:"tools,omitempty"`
}

type GenerationStats struct {
	PromptTokens     int   `json:"prompt_tokens"`
	CompletionTokens int   `json:"completion_tokens"`
	PrefillNS        int64 `json:"prefill_ns"`
	EvalNS           int64 `json:"eval_ns"`
}

type OptimizationJob struct {
	ID           string    `json:"id" db:"id"`
	SourceID     string    `json:"source_id" db:"source_id"`
	CartridgeID  string    `json:"cartridge_id" db:"cartridge_id"`
	Status       string    `json:"status" db:"status"` // "pending" | "running" | "succeeded" | "failed"
	StagesJSON   string    `json:"stages_json" db:"stages_json"`
	ErrorMessage string    `json:"error_message" db:"error_message"`
	DurationSec  float64   `json:"duration_sec" db:"duration_sec"`
	StartedAt    time.Time `json:"started_at" db:"started_at"`
	FinishedAt   time.Time `json:"finished_at" db:"finished_at"`
}

type InferenceSession struct {
	ID                string    `json:"id" db:"id"`
	CartridgeID       string    `json:"cartridge_id" db:"cartridge_id"`
	HardwareID        string    `json:"hardware_id" db:"hardware_id"`
	NegotiatedMaxSeq  int       `json:"negotiated_max_seq" db:"negotiated_max_seq"`
	NegotiatedKVDType string    `json:"negotiated_kv_dtype" db:"negotiated_kv_dtype"`
	PrefillMode       string    `json:"prefill_mode" db:"prefill_mode"`
	CUDAFreeMB        int       `json:"cuda_free_mb" db:"cuda_free_mb"`
	AvgTTFTMS         float64   `json:"avg_ttft_ms" db:"avg_ttft_ms"`
	AvgDecodeTPS      float64   `json:"avg_decode_tps" db:"avg_decode_tps"`
	StartedAt         time.Time `json:"started_at" db:"started_at"`
}

type BenchmarkResult struct {
	ID            string    `json:"id" db:"id"`
	CartridgeID   string    `json:"cartridge_id" db:"cartridge_id"`
	HardwareID    string    `json:"hardware_id" db:"hardware_id"`
	SuiteName     string    `json:"suite_name" db:"suite_name"`
	HumanEvalP1   float64   `json:"humaneval_pass1" db:"humaneval_pass1"`
	GSM8KEM       float64   `json:"gsm8k_em" db:"gsm8k_em"`
	RULER8KScore  float64   `json:"ruler8k_score" db:"ruler8k_score"`
	Prefill512TPS float64   `json:"prefill_512_tps" db:"prefill_512_tps"`
	DecodeTPS     float64   `json:"decode_tps" db:"decode_tps"`
	RawReportJSON string    `json:"raw_report_json" db:"raw_report_json"`
	CreatedAt     time.Time `json:"created_at" db:"created_at"`
}

// SelectDefaultProfile chooses an empirically safe default profile for the detected VRAM and model width.
func SelectDefaultProfile(hw HardwareSnapshot, hiddenDim int, arch string) CompressionProfile {
	if arch == "qwen2moe" {
		return ProfileMoEAsym
	}
	if hiddenDim > 0 && hiddenDim <= 2048 {
		return ProfileP2
	}
	switch {
	case hw.VRAMFreeMB >= 7400:
		return ProfileP3C
	case hw.VRAMFreeMB >= 5400:
		return ProfileP3DPlus
	default:
		return ProfileP3D
	}
}

// NegotiateRuntimePlan computes a hardware-aware runtime plan matching dense_runtime.py policies.
func NegotiateRuntimePlan(
	hw HardwareSnapshot,
	src ModelSource,
	c CartridgeArtifact,
	maxSeqOverride int,
	kvOverride string,
	prefillOverride PrefillMode,
	draftPath string,
) RuntimePlan {
	cartMB := int(c.FileSizeBytes / (1024 * 1024))
	reserveMB := RuntimeContextOverheadMB
	if hw.OSDriverMode == "windows_wddm" {
		reserveMB += WDDMSafeReserveMB
	}
	availAfterWeights := hw.VRAMFreeMB - cartMB - reserveMB
	if availAfterWeights < 0 {
		availAfterWeights = 0
	}

	nLayers := src.BlockCount
	if nLayers <= 0 {
		nLayers = 40
	}
	nKV := src.NKV
	if nKV <= 0 {
		nKV = 8
	}
	headDim := src.HeadDim
	if headDim <= 0 {
		headDim = 128
	}

	seqForKVCheck := maxSeqOverride
	if seqForKVCheck <= 0 {
		seqForKVCheck = 2048
	}
	kvBF16BytesPerTok := 2 * nLayers * nKV * headDim * 2
	kvBF16MB := (kvBF16BytesPerTok * seqForKVCheck) / (1024 * 1024)

	kvDType := kvOverride
	if kvDType == "" || kvDType == "auto" {
		if availAfterWeights >= 2000 && (availAfterWeights-kvBF16MB) >= PrefillFullThresholdMB {
			kvDType = "bf16"
		} else {
			kvDType = "fp8"
		}
	}

	bytesPerElem := 1
	if kvDType == "bf16" {
		bytesPerElem = 2
	}
	kvBytesPerTok := 2 * nLayers * nKV * headDim * bytesPerElem
	if kvBytesPerTok <= 0 {
		kvBytesPerTok = 1
	}

	maxSeq := maxSeqOverride
	if maxSeq <= 0 {
		maxPossible := (availAfterWeights * 1024 * 1024) / kvBytesPerTok
		maxSeq = 256
		for _, candidate := range []int{8192, 4096, 2048, 1024, 512, 256} {
			if maxPossible >= candidate {
				maxSeq = candidate
				break
			}
		}
	}

	prefill := prefillOverride
	if prefill == "" || prefill == PrefillAuto {
		estKVMB := (maxSeq * kvBytesPerTok) / (1024 * 1024)
		if availAfterWeights-estKVMB >= PrefillFullThresholdMB {
			prefill = PrefillFull
		} else {
			prefill = PrefillChunk512
		}
	}

	dynThresh := -1.0
	if c.Profile == ProfileMoEAsym && c.KDSteps == 0 {
		dynThresh = 0.04
	}

	return RuntimePlan{
		CartridgePath: c.FilePath,
		Arch:          src.Arch,
		MaxSeq:        maxSeq,
		KVDType:       kvDType,
		PrefillMode:   prefill,
		MoEDynThresh:  dynThresh,
		DraftPath:     draftPath,
		EstFreeMB:     availAfterWeights,
	}
}
