// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	goruntime "runtime"

	"hpkia-v3-driver/native_driver/internal/cuda"
	"hpkia-v3-driver/native_driver/internal/runtime"
	"hpkia-v3-driver/native_driver/internal/worker"
)

type denseAdapter struct {
	eng   *runtime.DenseEngine
	draft *runtime.DenseEngine
}

func (a *denseAdapter) Load(path string, maxSeqReq int, kvDTypeReq string) error {
	return a.eng.Load(path, maxSeqReq, kvDTypeReq)
}
func (a *denseAdapter) Unload() {
	if a.draft != nil {
		a.draft.Unload()
	}
	a.eng.Unload()
}
func (a *denseAdapter) LoadDraft(path string, maxSeqReq int, kvDTypeReq string) error {
	if a.draft == nil {
		return fmt.Errorf("draft engine not initialized")
	}
	return a.draft.Load(path, maxSeqReq, kvDTypeReq)
}
func (a *denseAdapter) UnloadDraft() {
	if a.draft != nil {
		a.draft.Unload()
	}
}
func (a *denseAdapter) DraftLoaded() bool {
	return a.draft != nil && a.draft.IsLoaded()
}
func (a *denseAdapter) DraftPath() string {
	if a.draft == nil {
		return ""
	}
	return a.draft.CartPath()
}
func (a *denseAdapter) SetLMHeadVocab(spec float64) (int, error) {
	return a.eng.SetLMHeadVocab(spec)
}
func (a *denseAdapter) SetDraftLMHeadVocab(spec float64) (int, error) {
	if a.draft == nil {
		return 0, fmt.Errorf("draft engine not initialized")
	}
	return a.draft.SetLMHeadVocab(spec)
}
func (a *denseAdapter) ActiveLMHeadVocab() int {
	return a.eng.ActiveLMHeadVocab()
}
func (a *denseAdapter) ActiveDraftLMHeadVocab() int {
	if a.draft == nil {
		return 0
	}
	return a.draft.ActiveLMHeadVocab()
}
func (a *denseAdapter) GenerateStreamSpeculative(
	prompt string,
	maxTokens int,
	temp, topP float64,
	topK int,
	repPen float64,
	specK int,
	stops []string,
	onToken func(string) error,
) (worker.GenStats, error) {
	st, err := runtime.SpeculativeGenerateStream(a.eng, a.draft, prompt, maxTokens, temp, topP, topK, repPen, specK, stops, onToken)
	return worker.GenStats{
		PromptTokens:     st.PromptTokens,
		CompletionTokens: st.CompletionTokens,
		PrefillNS:        st.PrefillNS,
		EvalNS:           st.EvalNS,
		DraftTokens:      st.DraftTokens,
		AcceptedTokens:   st.AcceptedTokens,
	}, err
}
func (a *denseAdapter) IsLoaded() bool   { return a.eng.IsLoaded() }
func (a *denseAdapter) CartPath() string { return a.eng.CartPath() }
func (a *denseAdapter) Arch() string     { return a.eng.Arch() }
func (a *denseAdapter) Profile() string  { return a.eng.Profile() }
func (a *denseAdapter) MaxSeq() int      { return a.eng.MaxSeq() }
func (a *denseAdapter) KVFP8() bool           { return a.eng.KVFP8() }
func (a *denseAdapter) KVDType() string       { return a.eng.KVDType() }
func (a *denseAdapter) FreeVRAMMB() int       { return a.eng.FreeVRAMMB() }
func (a *denseAdapter) PrefillMode() string   { return a.eng.PrefillMode() }
func (a *denseAdapter) CUDAGraphActive() bool { return a.eng.CUDAGraphActive() }
func (a *denseAdapter) MaxPrefillBatch() int  { return a.eng.MaxPrefillBatch() }
func (a *denseAdapter) GenerateStream(
	prompt string,
	maxTokens int,
	temp, topP float64,
	topK int,
	repPen float64,
	stops []string,
	onToken func(string) error,
) (worker.GenStats, error) {
	st, err := a.eng.GenerateStream(prompt, maxTokens, temp, topP, topK, repPen, stops, onToken)
	return worker.GenStats{
		PromptTokens:     st.PromptTokens,
		CompletionTokens: st.CompletionTokens,
		PrefillNS:        st.PrefillNS,
		EvalNS:           st.EvalNS,
	}, err
}

func main() {
	exePath, _ := os.Executable()
	defaultRoot := filepath.Join(filepath.Dir(exePath), "..")
	if _, err := os.Stat(filepath.Join(defaultRoot, "src", "kernels", "rvq_gemv_24bit.cu")); err != nil {
		defaultRoot = ".."
	}
	v3Root := flag.String("v3-root", defaultRoot, "Path to hpkia-v3-native root containing include/ and src/kernels/")
	nvrtcDir := flag.String("nvrtc-dir", "", "Directory containing nvrtc64_120_0.dll")
	flag.Parse()

	if *nvrtcDir == "" {
		if envDir := os.Getenv("HPKIA_CUDA_DIR"); envDir != "" {
			*nvrtcDir = envDir
		} else if goruntime.GOOS == "linux" {
			var cands []string
			if ch := os.Getenv("CUDA_HOME"); ch != "" {
				cands = append(cands, filepath.Join(ch, "lib64"))
			}
			if cp := os.Getenv("CUDA_PATH"); cp != "" {
				cands = append(cands, filepath.Join(cp, "lib64"))
			}
			cands = append(cands, "/usr/local/cuda/lib64", "/usr/local/cuda-12/lib64", "/usr/local/cuda-13/lib64", "/usr/lib/x86_64-linux-gnu", filepath.Dir(exePath))
			for _, c := range cands {
				if _, err := os.Stat(filepath.Join(c, "libnvrtc.so.12")); err == nil {
					*nvrtcDir = c
					break
				}
				if _, err := os.Stat(filepath.Join(c, "libnvrtc.so.13")); err == nil {
					*nvrtcDir = c
					break
				}
				if _, err := os.Stat(filepath.Join(c, "libnvrtc.so")); err == nil {
					*nvrtcDir = c
					break
				}
			}
		} else {
			var cands []string
			cands = append(cands, filepath.Dir(exePath))
			if cp := os.Getenv("CUDA_PATH"); cp != "" {
				cands = append(cands, filepath.Join(cp, "bin"))
			}
			if matches, err := filepath.Glob(`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12*\bin`); err == nil {
				for i := len(matches) - 1; i >= 0; i-- {
					cands = append(cands, matches[i])
				}
			}
			for _, c := range cands {
				if _, err := os.Stat(filepath.Join(c, "nvrtc64_120_0.dll")); err == nil {
					*nvrtcDir = c
					break
				}
			}
		}
	}

	drv, err := cuda.Open(*nvrtcDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[hpkia-worker-v3] CUDA Driver init error: %v\n", err)
		os.Exit(1)
	}
	defer drv.Close()

	eng, err := runtime.NewDenseEngine(drv, *v3Root)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[hpkia-worker-v3] engine init error: %v\n", err)
		os.Exit(1)
	}
	defer eng.Close()

	draftEng, err := runtime.NewDenseEngine(drv, *v3Root)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[hpkia-worker-v3] draft engine init error: %v\n", err)
		os.Exit(1)
	}
	defer draftEng.Close()

	srv := worker.NewServerWithEngine(&denseAdapter{eng: eng, draft: draftEng})
	if err := srv.ServeIO(os.Stdin, os.Stdout); err != nil {
		fmt.Fprintf(os.Stderr, "[hpkia-worker-v3] io error: %v\n", err)
		os.Exit(1)
	}
}
