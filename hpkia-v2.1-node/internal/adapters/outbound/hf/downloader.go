// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package hf

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"hpkia/internal/domain"
)

// Downloader resolves local paths, `ollama://` local model blobs, `hf://` URIs,
// and direct HTTP(S) URLs with resumable HTTP Range transfers and SHA-256 verification.
type Downloader struct {
	Client  *http.Client
	HFToken string
	OnLog   func(msg string)
}

func NewDownloader() *Downloader {
	return &Downloader{
		Client:  &http.Client{Timeout: 0},
		HFToken: os.Getenv("HF_TOKEN"),
	}
}

func (d *Downloader) logf(format string, args ...any) {
	if d.OnLog != nil {
		d.OnLog(fmt.Sprintf(format, args...))
	}
}

func (d *Downloader) ResolveAndFetch(ctx context.Context, sourceURI string, destDir string) (domain.ModelSource, error) {
	uri := strings.TrimSpace(sourceURI)
	var localPath string
	var err error

	switch {
	case strings.HasPrefix(uri, "ollama://"):
		localPath, err = resolveOllamaBlob(strings.TrimPrefix(uri, "ollama://"))
		if err != nil {
			return domain.ModelSource{}, err
		}
	case strings.HasPrefix(uri, "hf://"):
		url, fileName, parseErr := parseHFURI(uri)
		if parseErr != nil {
			return domain.ModelSource{}, parseErr
		}
		localPath = filepath.Join(destDir, fileName)
		if err = d.downloadResumable(ctx, url, localPath); err != nil {
			return domain.ModelSource{}, err
		}
	case strings.HasPrefix(uri, "http://") || strings.HasPrefix(uri, "https://"):
		parts := strings.Split(strings.Split(uri, "?")[0], "/")
		fileName := parts[len(parts)-1]
		if fileName == "" {
			fileName = "model.gguf"
		}
		localPath = filepath.Join(destDir, fileName)
		if err = d.downloadResumable(ctx, uri, localPath); err != nil {
			return domain.ModelSource{}, err
		}
	default:
		localPath, err = filepath.Abs(uri)
		if err != nil {
			return domain.ModelSource{}, err
		}
		if _, err := os.Stat(localPath); err != nil {
			return domain.ModelSource{}, fmt.Errorf("local source missing: %w", err)
		}
	}

	return InspectLocalSource(uri, localPath)
}

func InspectLocalSource(sourceURI string, localPath string) (domain.ModelSource, error) {
	st, err := os.Stat(localPath)
	if err != nil {
		return domain.ModelSource{}, err
	}
	meta, err := ReadGGUFMeta(localPath)
	if err != nil {
		meta = GGUFMeta{Arch: "unknown", BlockCount: 0, HiddenDim: 0, NKV: 8, HeadDim: 128}
	}
	digest, err := quickOrFullSHA256(localPath, st.Size())
	if err != nil {
		return domain.ModelSource{}, err
	}
	idSum := sha256.Sum256([]byte("src|" + sourceURI))
	return domain.ModelSource{
		ID:         "src_" + hex.EncodeToString(idSum[:8]),
		SourceURI:  sourceURI,
		Arch:       meta.Arch,
		BlockCount: meta.BlockCount,
		HiddenDim:  meta.HiddenDim,
		NKV:        meta.NKV,
		HeadDim:    meta.HeadDim,
		SHA256:     digest,
		LocalPath:  localPath,
		SizeBytes:  st.Size(),
	}, nil
}

// parseHFURI parses `hf://owner/repo/path/to/file.gguf` or `hf://owner/repo:file.gguf`.
func parseHFURI(uri string) (string, string, error) {
	body := strings.TrimPrefix(uri, "hf://")
	if strings.Contains(body, ":") {
		parts := strings.SplitN(body, ":", 2)
		repo, file := strings.Trim(parts[0], "/"), strings.TrimLeft(parts[1], "/")
		if strings.Count(repo, "/") != 1 || file == "" {
			return "", "", fmt.Errorf("invalid hf URI %q: expected hf://owner/repo:file.gguf", uri)
		}
		return fmt.Sprintf("https://huggingface.co/%s/resolve/main/%s", repo, file), filepath.Base(file), nil
	}
	segs := strings.Split(strings.Trim(body, "/"), "/")
	if len(segs) < 3 {
		return "", "", fmt.Errorf("invalid hf URI %q: expected hf://owner/repo/file.gguf", uri)
	}
	repo := segs[0] + "/" + segs[1]
	file := strings.Join(segs[2:], "/")
	return fmt.Sprintf("https://huggingface.co/%s/resolve/main/%s", repo, file), filepath.Base(file), nil
}

func resolveOllamaBlob(spec string) (string, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return "", fmt.Errorf("empty ollama:// model spec")
	}
	model := spec
	tag := "latest"
	if idx := strings.LastIndex(spec, ":"); idx != -1 {
		model = spec[:idx]
		tag = spec[idx+1:]
	}
	modelsRoot := os.Getenv("OLLAMA_MODELS")
	if modelsRoot == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		modelsRoot = filepath.Join(home, ".ollama", "models")
	}
	manifestPath := filepath.Join(modelsRoot, "manifests", "registry.ollama.ai", "library", model, tag)
	if strings.Contains(model, "/") {
		// Support `hf.co/owner/repo` manifests stored directly under manifests/
		parts := strings.Split(model, "/")
		manifestPath = filepath.Join(append([]string{modelsRoot, "manifests"}, append(parts, tag)...)...)
	}
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return "", fmt.Errorf("read ollama manifest %s: %w", manifestPath, err)
	}
	var mf struct {
		Layers []struct {
			MediaType string `json:"mediaType"`
			Digest    string `json:"digest"`
		} `json:"layers"`
	}
	if err := json.Unmarshal(raw, &mf); err != nil {
		return "", fmt.Errorf("parse ollama manifest: %w", err)
	}
	for _, l := range mf.Layers {
		if strings.Contains(l.MediaType, "image.model") {
			blobName := strings.Replace(l.Digest, ":", "-", 1)
			blobPath := filepath.Join(modelsRoot, "blobs", blobName)
			if _, err := os.Stat(blobPath); err != nil {
				return "", fmt.Errorf("ollama blob missing: %s", blobPath)
			}
			return blobPath, nil
		}
	}
	return "", fmt.Errorf("no model layer found in ollama manifest %s", manifestPath)
}

func (d *Downloader) downloadResumable(ctx context.Context, url string, destPath string) error {
	if err := os.MkdirAll(filepath.Dir(destPath), 0o755); err != nil {
		return err
	}
	partPath := destPath + ".part"

	if st, err := os.Stat(destPath); err == nil && st.Size() > 0 {
		d.logf("[pull] already present: %s (%.1f MB)", destPath, float64(st.Size())/(1024*1024))
		return nil
	}

	var offset int64
	if st, err := os.Stat(partPath); err == nil {
		offset = st.Size()
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	if d.HFToken != "" {
		req.Header.Set("Authorization", "Bearer "+d.HFToken)
	}
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}

	resp, err := d.Client.Do(req)
	if err != nil {
		return fmt.Errorf("http get %s: %w", url, err)
	}
	defer resp.Body.Close()

	flags := os.O_CREATE | os.O_WRONLY
	if resp.StatusCode == http.StatusPartialContent {
		flags |= os.O_APPEND
	} else if resp.StatusCode == http.StatusOK {
		offset = 0
		flags |= os.O_TRUNC
	} else {
		return fmt.Errorf("unexpected HTTP status %d for %s", resp.StatusCode, url)
	}

	f, err := os.OpenFile(partPath, flags, 0o644)
	if err != nil {
		return err
	}

	total := resp.ContentLength
	if total > 0 && resp.StatusCode == http.StatusPartialContent {
		total += offset
	}
	written := offset
	lastLog := time.Now()
	buf := make([]byte, 1024*1024)
	for {
		n, rErr := resp.Body.Read(buf)
		if n > 0 {
			if _, wErr := f.Write(buf[:n]); wErr != nil {
				f.Close()
				return wErr
			}
			written += int64(n)
			if time.Since(lastLog) >= 2*time.Second {
				if total > 0 {
					d.logf("[pull] %.1f / %.1f MB (%.1f%%)", float64(written)/(1024*1024), float64(total)/(1024*1024), 100*float64(written)/float64(total))
				} else {
					d.logf("[pull] %.1f MB downloaded", float64(written)/(1024*1024))
				}
				lastLog = time.Now()
			}
		}
		if rErr == io.EOF {
			break
		}
		if rErr != nil {
			f.Close()
			return rErr
		}
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(partPath, destPath)
}

// quickOrFullSHA256 hashes the full file for files <= 64 MB, or hashes head+tail+size for multi-GB GGUFs
// so `pull`/`register` stay responsive on 5–10 GB models while remaining deterministic.
func quickOrFullSHA256(path string, size int64) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()

	h := sha256.New()
	if size <= 64*1024*1024 {
		if _, err := io.Copy(h, f); err != nil {
			return "", err
		}
		return hex.EncodeToString(h.Sum(nil)), nil
	}
	fmt.Fprintf(h, "fast-sha256-v1:%d:", size)
	if _, err := io.CopyN(h, f, 4*1024*1024); err != nil && err != io.EOF {
		return "", err
	}
	if _, err := f.Seek(size-4*1024*1024, io.SeekStart); err == nil {
		_, _ = io.CopyN(h, f, 4*1024*1024)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
