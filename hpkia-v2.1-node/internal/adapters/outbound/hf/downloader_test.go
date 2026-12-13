// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package hf

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseHFURIValidAndInvalid(t *testing.T) {
	u, fn, err := parseHFURI("hf://unsloth/Qwen3-14B-GGUF:Qwen3-14B-Q4_K_M.gguf")
	if err != nil || fn != "Qwen3-14B-Q4_K_M.gguf" || u != "https://huggingface.co/unsloth/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf" {
		t.Fatalf("colon syntax failed: u=%q fn=%q err=%v", u, fn, err)
	}
	u2, fn2, err := parseHFURI("hf://bartowski/Qwen_Qwen3-14B-GGUF/sub/Qwen_Qwen3-14B-IQ2_M.gguf")
	if err != nil || fn2 != "Qwen_Qwen3-14B-IQ2_M.gguf" || u2 != "https://huggingface.co/bartowski/Qwen_Qwen3-14B-GGUF/resolve/main/sub/Qwen_Qwen3-14B-IQ2_M.gguf" {
		t.Fatalf("slash syntax failed: u=%q fn=%q err=%v", u2, fn2, err)
	}
	for _, bad := range []string{"hf://onlyowner", "hf://owner/repo", "hf://owner:", "hf://a/b/c:file.gguf"} {
		if _, _, err := parseHFURI(bad); err == nil {
			t.Fatalf("expected parseHFURI error for %q", bad)
		}
	}
}

func TestReadGGUFMetaAllScalarAndArrayTypes(t *testing.T) {
	var buf bytes.Buffer
	buf.WriteString("GGUF")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(3))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(0))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(16))

	writeStr := func(s string) {
		_ = binary.Write(&buf, binary.LittleEndian, uint64(len(s)))
		buf.WriteString(s)
	}
	writeKV := func(k string, vt uint32, val any) {
		writeStr(k)
		_ = binary.Write(&buf, binary.LittleEndian, vt)
		if s, ok := val.(string); ok {
			writeStr(s)
		} else {
			_ = binary.Write(&buf, binary.LittleEndian, val)
		}
	}

	writeKV("general.architecture", ggufTypeString, "qwen3")
	writeKV("qwen3.block_count", ggufTypeUint32, uint32(40))
	writeKV("qwen3.embedding_length", ggufTypeInt32, int32(5120))
	writeKV("qwen3.attention.head_count", ggufTypeUint16, uint16(40))
	writeKV("qwen3.attention.head_count_kv", ggufTypeUint8, uint8(8))
	writeKV("qwen3.attention.key_length", ggufTypeUint64, uint64(128))
	writeKV("extra.i8", ggufTypeInt8, int8(-1))
	writeKV("extra.i16", ggufTypeInt16, int16(-2))
	writeKV("extra.i64", ggufTypeInt64, int64(99))
	writeKV("extra.f32", ggufTypeFloat32, float32(1.5))
	writeKV("extra.f64", ggufTypeFloat64, float64(2.5))
	writeKV("extra.bool", ggufTypeBool, uint8(1))

	// Fixed-size numeric array
	writeStr("arr.f32")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufTypeArray))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufTypeFloat32))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(3))
	_ = binary.Write(&buf, binary.LittleEndian, [3]float32{1, 2, 3})

	// String array
	writeStr("tokenizer.ggml.tokens")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufTypeArray))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufTypeString))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(2))
	writeStr("hello")
	writeStr("world")

	// Nested array
	writeStr("arr.nested")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufTypeArray))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufTypeArray))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(1))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufTypeUint8))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(2))
	buf.Write([]byte{7, 8})

	// Extra string
	writeKV("general.name", ggufTypeString, "Qwen3-14B")

	path := filepath.Join(t.TempDir(), "all_types.gguf")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	meta, err := ReadGGUFMeta(path)
	if err != nil {
		t.Fatalf("ReadGGUFMeta: %v", err)
	}
	if meta.Arch != "qwen3" || meta.BlockCount != 40 || meta.HiddenDim != 5120 || meta.NHeads != 40 || meta.NKV != 8 || meta.HeadDim != 128 {
		t.Fatalf("unexpected meta: %+v", meta)
	}
}

func TestReadGGUFMetaErrorsAndHelpers(t *testing.T) {
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad.gguf")
	_ = os.WriteFile(bad, []byte("NOPE1234"), 0o644)
	if _, err := ReadGGUFMeta(bad); err == nil {
		t.Fatal("expected error for bad GGUF magic")
	}
	if _, err := ReadGGUFMeta(filepath.Join(dir, "missing.gguf")); err == nil {
		t.Fatal("expected error for missing GGUF")
	}

	if asInt(int8(3)) != 3 || asInt(int16(4)) != 4 || asInt(int64(5)) != 5 || asInt("x") != 0 {
		t.Fatal("asInt helper mismatch")
	}
	if ggufScalarBytes(ggufTypeUint8) != 1 || ggufScalarBytes(ggufTypeUint16) != 2 || ggufScalarBytes(ggufTypeFloat32) != 4 || ggufScalarBytes(ggufTypeFloat64) != 8 || ggufScalarBytes(ggufTypeString) != 0 {
		t.Fatal("ggufScalarBytes mismatch")
	}
}

func TestResolveOllamaBlobLibraryAndHF(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_MODELS", root)

	// Create fake blob
	blobDir := filepath.Join(root, "blobs")
	_ = os.MkdirAll(blobDir, 0o755)
	blobFile := filepath.Join(blobDir, "sha256-deadbeef")
	_ = os.WriteFile(blobFile, []byte("fake-gguf-blob"), 0o644)

	// Library manifest (`ollama://qwen2.5:3b`)
	mfDir := filepath.Join(root, "manifests", "registry.ollama.ai", "library", "qwen2.5")
	_ = os.MkdirAll(mfDir, 0o755)
	_ = os.WriteFile(filepath.Join(mfDir, "3b"), []byte(`{
		"layers": [
			{"mediaType": "application/vnd.ollama.image.license", "digest": "sha256-1111"},
			{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:deadbeef"}
		]
	}`), 0o644)

	got, err := resolveOllamaBlob("qwen2.5:3b")
	if err != nil || got != blobFile {
		t.Fatalf("resolveOllamaBlob library failed: got=%q err=%v", got, err)
	}

	// HF manifest (`ollama://hf.co/bartowski/repo:IQ2_M`)
	hfMfDir := filepath.Join(root, "manifests", "hf.co", "bartowski", "repo")
	_ = os.MkdirAll(hfMfDir, 0o755)
	_ = os.WriteFile(filepath.Join(hfMfDir, "IQ2_M"), []byte(`{
		"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:deadbeef"}]
	}`), 0o644)
	gotHF, err := resolveOllamaBlob("hf.co/bartowski/repo:IQ2_M")
	if err != nil || gotHF != blobFile {
		t.Fatalf("resolveOllamaBlob hf.co failed: got=%q err=%v", gotHF, err)
	}

	if _, err := resolveOllamaBlob(""); err == nil {
		t.Fatal("expected error for empty spec")
	}
	if _, err := resolveOllamaBlob("nonexistent:latest"); err == nil {
		t.Fatal("expected error for missing manifest")
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestDownloaderResumableAndResolveAndFetch(t *testing.T) {
	payload := []byte("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
	wantHash := sha256.Sum256(payload)
	wantHex := hex.EncodeToString(wantHash[:])

	var sawAuth string
	var sawRange string
	dl := NewDownloader()
	dl.HFToken = "tok-123"
	dl.OnLog = func(string) {}
	dl.Client = &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			sawAuth = r.Header.Get("Authorization")
			sawRange = r.Header.Get("Range")
			if strings.Contains(r.URL.Path, "404") {
				return &http.Response{StatusCode: 404, Body: io.NopCloser(strings.NewReader("not found"))}, nil
			}
			if sawRange == "bytes=10-" {
				return &http.Response{
					StatusCode:    http.StatusPartialContent,
					ContentLength: int64(len(payload) - 10),
					Body:          io.NopCloser(bytes.NewReader(payload[10:])),
				}, nil
			}
			return &http.Response{
				StatusCode:    http.StatusOK,
				ContentLength: int64(len(payload)),
				Body:          io.NopCloser(bytes.NewReader(payload)),
			}, nil
		}),
	}

	destDir := t.TempDir()

	// 1. Fresh download via hf://
	src, err := dl.ResolveAndFetch(context.Background(), "hf://org/repo:model.gguf", destDir)
	if err != nil {
		t.Fatalf("ResolveAndFetch hf:// failed: %v", err)
	}
	if sawAuth != "Bearer tok-123" {
		t.Fatalf("expected HF Bearer auth header, got %q", sawAuth)
	}
	if src.SHA256 != wantHex || src.SizeBytes != int64(len(payload)) {
		t.Fatalf("hash/size mismatch: got sha=%s size=%d", src.SHA256, src.SizeBytes)
	}

	// 2. Resumed download via https:// with existing .part file
	resumeDir := t.TempDir()
	partFile := filepath.Join(resumeDir, "resumed.gguf.part")
	_ = os.WriteFile(partFile, payload[:10], 0o644)
	src2, err := dl.ResolveAndFetch(context.Background(), "https://example.com/resumed.gguf", resumeDir)
	if err != nil {
		t.Fatalf("resumed download failed: %v", err)
	}
	if sawRange != "bytes=10-" {
		t.Fatalf("expected Range bytes=10-, got %q", sawRange)
	}
	if src2.SHA256 != wantHex {
		t.Fatalf("resumed file sha mismatch: got %s want %s", src2.SHA256, wantHex)
	}

	// 3. Already-present file skips HTTP
	if _, err := dl.ResolveAndFetch(context.Background(), "https://example.com/resumed.gguf", resumeDir); err != nil {
		t.Fatalf("skip existing failed: %v", err)
	}

	// 4. 404 error
	if _, err := dl.ResolveAndFetch(context.Background(), "https://example.com/404.gguf", t.TempDir()); err == nil {
		t.Fatal("expected error for HTTP 404")
	}

	// 5. Local file & missing local file
	localSrc, err := dl.ResolveAndFetch(context.Background(), src.LocalPath, destDir)
	if err != nil || localSrc.SHA256 != wantHex {
		t.Fatalf("local source resolve failed: err=%v src=%+v", err, localSrc)
	}
	if _, err := dl.ResolveAndFetch(context.Background(), filepath.Join(destDir, "nope.gguf"), destDir); err == nil {
		t.Fatal("expected error for missing local file")
	}
}
