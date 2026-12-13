// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package worker

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"

	"hpkia/internal/application/ports"
	"hpkia/internal/domain"
)

// NDJSONWorker supervises an external GPU worker process speaking the HPKIA
// NDJSON IPC protocol over stdin/stdout (pyworker_v2.py today; v3.0 C++ binary tomorrow).
type NDJSONWorker struct {
	command []string
	workDir string

	mu      sync.Mutex
	cmd     *exec.Cmd
	stdin   io.WriteCloser
	scanner *bufio.Scanner
	status  ports.WorkerStatus
}

type ipcResponse struct {
	OK            bool                   `json:"ok"`
	Type          string                 `json:"type"`
	Text          string                 `json:"text,omitempty"`
	Error         string                 `json:"error,omitempty"`
	EngineVersion string                 `json:"engine_version,omitempty"`
	Status        *ports.WorkerStatus    `json:"status,omitempty"`
	Stats         *domain.GenerationStats `json:"stats,omitempty"`
}

func NewNDJSONWorker(command []string, workDir string) *NDJSONWorker {
	return &NDJSONWorker{
		command: command,
		workDir: workDir,
	}
}

func (w *NDJSONWorker) ensureStartedLocked() error {
	if w.cmd != nil && w.cmd.Process != nil {
		return nil
	}
	if len(w.command) == 0 {
		return errors.New("worker command is empty")
	}
	cmd := exec.Command(w.command[0], w.command[1:]...)
	if w.workDir != "" {
		cmd.Dir = w.workDir
	}
	cmd.Stderr = os.Stderr

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return fmt.Errorf("worker stdin pipe: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return fmt.Errorf("worker stdout pipe: %w", err)
	}
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start worker %v: %w", w.command, err)
	}

	sc := bufio.NewScanner(stdout)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)

	w.cmd = cmd
	w.stdin = stdin
	w.scanner = sc

	// Wait for initial `ready` frame.
	resp, err := w.readFrameLocked()
	if err != nil {
		w.killLocked()
		return fmt.Errorf("worker handshake failed: %w", err)
	}
	if !resp.OK || resp.Type != "ready" {
		w.killLocked()
		return fmt.Errorf("unexpected worker handshake: ok=%v type=%q err=%q", resp.OK, resp.Type, resp.Error)
	}
	return nil
}

func (w *NDJSONWorker) sendLocked(payload any) error {
	b, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	b = append(b, '\n')
	_, err = w.stdin.Write(b)
	return err
}

func (w *NDJSONWorker) readFrameLocked() (ipcResponse, error) {
	if !w.scanner.Scan() {
		if err := w.scanner.Err(); err != nil {
			return ipcResponse{}, err
		}
		return ipcResponse{}, io.EOF
	}
	var resp ipcResponse
	if err := json.Unmarshal(w.scanner.Bytes(), &resp); err != nil {
		return ipcResponse{}, fmt.Errorf("invalid worker json frame: %w", err)
	}
	return resp, nil
}

func (w *NDJSONWorker) killLocked() {
	if w.stdin != nil {
		_ = w.stdin.Close()
		w.stdin = nil
	}
	if w.cmd != nil && w.cmd.Process != nil {
		_ = w.cmd.Process.Kill()
		_ = w.cmd.Wait()
	}
	w.cmd = nil
	w.scanner = nil
	w.status = ports.WorkerStatus{}
}

func (w *NDJSONWorker) StartRuntime(ctx context.Context, plan domain.RuntimePlan) (ports.WorkerStatus, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if err := ctx.Err(); err != nil {
		return ports.WorkerStatus{}, err
	}
	if err := w.ensureStartedLocked(); err != nil {
		return ports.WorkerStatus{}, err
	}

	req := map[string]any{
		"cmd":            "load",
		"cartridge_path": plan.CartridgePath,
		"max_seq":        plan.MaxSeq,
		"kv_dtype":       plan.KVDType,
		"prefill_mode":   string(plan.PrefillMode),
		"moe_dyn_thresh": plan.MoEDynThresh,
	}
	if plan.MaxSeq <= 0 {
		req["max_seq"] = "auto"
	}
	if plan.KVDType == "" {
		req["kv_dtype"] = "auto"
	}
	if plan.PrefillMode == "" {
		req["prefill_mode"] = "auto"
	}

	if err := w.sendLocked(req); err != nil {
		w.killLocked()
		return ports.WorkerStatus{}, fmt.Errorf("send load: %w", err)
	}
	resp, err := w.readFrameLocked()
	if err != nil {
		w.killLocked()
		return ports.WorkerStatus{}, fmt.Errorf("read load response: %w", err)
	}
	if !resp.OK || resp.Status == nil {
		return ports.WorkerStatus{}, fmt.Errorf("worker load error: %s", resp.Error)
	}
	w.status = *resp.Status
	return w.status, nil
}

func (w *NDJSONWorker) Status(ctx context.Context) (ports.WorkerStatus, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.cmd == nil {
		return ports.WorkerStatus{Loaded: false}, nil
	}
	if err := ctx.Err(); err != nil {
		return ports.WorkerStatus{}, err
	}
	if err := w.sendLocked(map[string]any{"cmd": "status"}); err != nil {
		return ports.WorkerStatus{}, err
	}
	resp, err := w.readFrameLocked()
	if err != nil {
		return ports.WorkerStatus{}, err
	}
	if !resp.OK || resp.Status == nil {
		return ports.WorkerStatus{}, fmt.Errorf("worker status error: %s", resp.Error)
	}
	w.status = *resp.Status
	return w.status, nil
}

func (w *NDJSONWorker) GenerateStream(
	ctx context.Context,
	prompt string,
	params domain.GenerationParams,
	onToken func(tok string) error,
) (domain.GenerationStats, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.cmd == nil || !w.status.Loaded {
		return domain.GenerationStats{}, errors.New("worker has no loaded cartridge")
	}
	maxTokens := params.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 4096
	}
	topP := params.TopP
	if topP <= 0 {
		topP = 0.95
	}
	repPen := params.RepeatPenalty
	if repPen <= 0 {
		repPen = 1.1
	}

	req := map[string]any{
		"cmd":            "generate",
		"prompt":         prompt,
		"max_tokens":     maxTokens,
		"temperature":    params.Temperature,
		"top_p":          topP,
		"top_k":          params.TopK,
		"repeat_penalty": repPen,
		"stop":           params.Stop,
	}
	if err := w.sendLocked(req); err != nil {
		w.killLocked()
		return domain.GenerationStats{}, fmt.Errorf("send generate: %w", err)
	}

	for {
		if err := ctx.Err(); err != nil {
			// Restart clean worker on abrupt client cancellation to avoid desyncing frames.
			w.killLocked()
			return domain.GenerationStats{}, err
		}
		resp, err := w.readFrameLocked()
		if err != nil {
			w.killLocked()
			return domain.GenerationStats{}, fmt.Errorf("read stream frame: %w", err)
		}
		if !resp.OK {
			return domain.GenerationStats{}, fmt.Errorf("worker generate error: %s", resp.Error)
		}
		switch resp.Type {
		case "token":
			if onToken != nil && resp.Text != "" {
				if err := onToken(resp.Text); err != nil {
					w.killLocked()
					return domain.GenerationStats{}, err
				}
			}
		case "done":
			if resp.Stats != nil {
				return *resp.Stats, nil
			}
			return domain.GenerationStats{}, nil
		default:
			return domain.GenerationStats{}, fmt.Errorf("unexpected stream frame type: %q", resp.Type)
		}
	}
}

func (w *NDJSONWorker) Shutdown(ctx context.Context) error {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.cmd == nil {
		return nil
	}
	_ = w.sendLocked(map[string]any{"cmd": "shutdown"})
	_, _ = w.readFrameLocked()
	w.killLocked()
	return nil
}
