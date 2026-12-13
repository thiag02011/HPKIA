// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package domain

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestIsValidProfile(t *testing.T) {
	valid := []CompressionProfile{
		ProfileP1, ProfileP2, ProfileP3A, ProfileP3B, ProfileP3BPlus,
		ProfileP3C, ProfileP3D, ProfileP3DPlus, ProfileV11GPTQ, ProfileMoEAsym,
	}
	for _, p := range valid {
		if !IsValidProfile(p) {
			t.Fatalf("expected %q to be valid", p)
		}
	}
	for _, bad := range []CompressionProfile{"", "q4_k_m", "p9", "P3D"} {
		if IsValidProfile(bad) {
			t.Fatalf("expected %q to be invalid", bad)
		}
	}
}

func TestSelectDefaultProfileAllBranches(t *testing.T) {
	cases := []struct {
		name      string
		hw        HardwareSnapshot
		hiddenDim int
		arch      string
		want      CompressionProfile
	}{
		{"moe arch", HardwareSnapshot{VRAMFreeMB: 7000}, 2048, "qwen2moe", ProfileMoEAsym},
		{"narrow 3B", HardwareSnapshot{VRAMFreeMB: 7000}, 2048, "qwen2", ProfileP2},
		{"narrow 0.5B", HardwareSnapshot{VRAMFreeMB: 4000}, 896, "qwen2", ProfileP2},
		{"14B ample VRAM", HardwareSnapshot{VRAMFreeMB: 7400}, 5120, "qwen3", ProfileP3C},
		{"14B mid 8GB WDDM", HardwareSnapshot{VRAMFreeMB: 6200}, 5120, "qwen3", ProfileP3DPlus},
		{"14B tight VRAM", HardwareSnapshot{VRAMFreeMB: 5000}, 5120, "qwen3", ProfileP3D},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := SelectDefaultProfile(tc.hw, tc.hiddenDim, tc.arch); got != tc.want {
				t.Fatalf("got %s, want %s", got, tc.want)
			}
		})
	}
}

func TestNegotiateRuntimePlanComprehensive(t *testing.T) {
	src14B := ModelSource{Arch: "qwen3", BlockCount: 40, HiddenDim: 5120, NKV: 8, HeadDim: 128}

	t.Run("ample VRAM picks BF16 8192 Full", func(t *testing.T) {
		hw := HardwareSnapshot{VRAMTotalMB: 8151, VRAMFreeMB: 7600, OSDriverMode: "windows_wddm"}
		cart := CartridgeArtifact{Profile: ProfileP3D, FileSizeBytes: 4401 * 1024 * 1024, FilePath: "p3d.hpkia"}
		plan := NegotiateRuntimePlan(hw, src14B, cart, 0, "auto", PrefillAuto, "")
		if plan.KVDType != "bf16" || plan.MaxSeq != 8192 || plan.PrefillMode != PrefillFull {
			t.Fatalf("unexpected plan: %+v", plan)
		}
		if plan.MoEDynThresh != -1.0 {
			t.Fatalf("expected dense MoEDynThresh=-1.0, got %v", plan.MoEDynThresh)
		}
	})

	t.Run("tight VRAM steps down to FP8 and Chunk512", func(t *testing.T) {
		hw := HardwareSnapshot{VRAMTotalMB: 8151, VRAMFreeMB: 6950, OSDriverMode: "windows_wddm"}
		// 6950 - 5839 - 900 (550+350) = 211 MB -> 211 MB / 80 KB = 2700 -> maxSeq=2048 (160MB KV) -> 51MB left (<400) -> Chunk512
		cart := CartridgeArtifact{Profile: ProfileP3C, FileSizeBytes: 5839 * 1024 * 1024, FilePath: "p3c.hpkia"}
		plan := NegotiateRuntimePlan(hw, src14B, cart, 0, "auto", PrefillAuto, "")
		if plan.KVDType != "fp8" {
			t.Fatalf("expected fp8, got %s", plan.KVDType)
		}
		if plan.MaxSeq != 2048 {
			t.Fatalf("expected stepped down 2048, got %d", plan.MaxSeq)
		}
		if plan.PrefillMode != PrefillChunk512 {
			t.Fatalf("expected Chunk512 when headroom < 400MB, got %s", plan.PrefillMode)
		}
	})

	t.Run("very tight VRAM floors at 256", func(t *testing.T) {
		hw := HardwareSnapshot{VRAMFreeMB: 5500, OSDriverMode: "windows_wddm"}
		cart := CartridgeArtifact{Profile: ProfileP3C, FileSizeBytes: 5839 * 1024 * 1024}
		plan := NegotiateRuntimePlan(hw, src14B, cart, 0, "auto", PrefillAuto, "")
		if plan.MaxSeq != 256 || plan.EstFreeMB != 0 || plan.PrefillMode != PrefillChunk512 {
			t.Fatalf("expected floor 256 / 0 MB / Chunk512, got %+v", plan)
		}
	})

	t.Run("explicit overrides and Linux headless no WDDM reserve", func(t *testing.T) {
		hw := HardwareSnapshot{VRAMFreeMB: 6500, OSDriverMode: "linux_headless"}
		cart := CartridgeArtifact{Profile: ProfileP3DPlus, FileSizeBytes: 4815 * 1024 * 1024}
		plan := NegotiateRuntimePlan(hw, ModelSource{}, cart, 4096, "fp8", PrefillFull, "draft.hpkia")
		if plan.MaxSeq != 4096 || plan.KVDType != "fp8" || plan.PrefillMode != PrefillFull || plan.DraftPath != "draft.hpkia" {
			t.Fatalf("overrides not respected: %+v", plan)
		}
		if plan.EstFreeMB != 6500-4815-RuntimeContextOverheadMB {
			t.Fatalf("unexpected Linux headless EstFreeMB: %d", plan.EstFreeMB)
		}
	})

	t.Run("MoE dynThresh policy pre-KD vs post-KD", func(t *testing.T) {
		hw := HardwareSnapshot{VRAMFreeMB: 7500, OSDriverMode: "linux_headless"}
		preKD := NegotiateRuntimePlan(hw, src14B, CartridgeArtifact{Profile: ProfileMoEAsym, KDSteps: 0}, 2048, "fp8", PrefillFull, "")
		if preKD.MoEDynThresh != 0.04 {
			t.Fatalf("expected pre-KD MoE dynThresh 0.04, got %v", preKD.MoEDynThresh)
		}
		postKD := NegotiateRuntimePlan(hw, src14B, CartridgeArtifact{Profile: ProfileMoEAsym, KDSteps: 50}, 2048, "fp8", PrefillFull, "")
		if postKD.MoEDynThresh != -1.0 {
			t.Fatalf("expected post-KD MoE dynThresh -1.0 (dyn0), got %v", postKD.MoEDynThresh)
		}
	})
}

func TestFormatChatPromptArchitectures(t *testing.T) {
	msgs := []ChatMessage{
		{Role: "system", Content: "Be concise."},
		{Role: "user", Content: "2+2?"},
	}

	t.Run("qwen3 default no_think", func(t *testing.T) {
		p, stops := FormatChatPrompt("qwen3", msgs, "")
		if !strings.HasSuffix(p, "<|im_start|>assistant\n<think>\n\n</think>\n\n") {
			t.Fatalf("unexpected qwen3 no_think prompt: %q", p)
		}
		if len(stops) != 2 || stops[0] != "<|im_end|>" {
			t.Fatalf("unexpected stops: %v", stops)
		}
	})

	t.Run("qwen3 thinking on", func(t *testing.T) {
		p, _ := FormatChatPrompt("qwen3", msgs, "on")
		if strings.Contains(p, "</think>") || !strings.HasSuffix(p, "<|im_start|>assistant\n") {
			t.Fatalf("unexpected qwen3 think=on prompt: %q", p)
		}
	})

	t.Run("qwen2 chatml", func(t *testing.T) {
		p, _ := FormatChatPrompt("qwen2", msgs, "off")
		if strings.Contains(p, "<think>") || !strings.Contains(p, "<|im_start|>system\nBe concise.<|im_end|>\n") {
			t.Fatalf("unexpected qwen2 prompt: %q", p)
		}
	})

	t.Run("llama3 template", func(t *testing.T) {
		p, stops := FormatChatPrompt("llama", msgs, "off")
		if !strings.HasPrefix(p, "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe concise.<|eot_id|>") {
			t.Fatalf("unexpected llama prompt: %q", p)
		}
		if !strings.HasSuffix(p, "<|start_header_id|>assistant<|end_header_id|>\n\n") {
			t.Fatalf("missing assistant header in llama prompt: %q", p)
		}
		if len(stops) != 2 || stops[0] != "<|eot_id|>" {
			t.Fatalf("unexpected llama stops: %v", stops)
		}
	})
}

func TestOpenCodeDeveloperToolRolesAndToolsInjection(t *testing.T) {
	rawMsgs := `[
		{"role":"developer","content":[{"type":"text","text":"You are OpenCode."}]},
		{"role":"user","content":"Read main.go"},
		{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"path\":\"main.go\"}"}}]},
		{"role":"tool","tool_call_id":"call_1","content":"package main"}
	]`
	var msgs []ChatMessage
	if err := json.Unmarshal([]byte(rawMsgs), &msgs); err != nil {
		t.Fatalf("unmarshal messages: %v", err)
	}
	if msgs[0].Content != "You are OpenCode." || msgs[2].Content != "" || len(msgs[2].ToolCalls) != 1 {
		t.Fatalf("unexpected unmarshaled msgs: %+v", msgs)
	}
	tools := []json.RawMessage{
		json.RawMessage(`{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}`),
	}
	prompt, _ := FormatChatPromptWithTools("qwen2", msgs, tools, "off")
	for _, want := range []string{
		"<|im_start|>system\nYou are OpenCode.",
		"<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}}\n</tools>",
		"<|im_start|>assistant\n<tool_call>\n{\"name\":\"read\",\"arguments\":{\"path\":\"main.go\"}}\n</tool_call><|im_end|>\n",
		"<|im_start|>user\n<tool_response>\npackage main\n</tool_response><|im_end|>\n",
	} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("prompt missing %q\nfull prompt:\n%s", want, prompt)
		}
	}
}
