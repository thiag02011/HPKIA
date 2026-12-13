// Copyright 2026 HPKIA Authors
// SPDX-License-Identifier: Apache-2.0

package db

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"hpkia/internal/domain"
	"hpkia/migrations"

	_ "modernc.org/sqlite"
)

type SQLiteStore struct {
	db *sql.DB
}

func OpenSQLite(dbPath string) (*SQLiteStore, error) {
	if dbPath != ":memory:" {
		if err := os.MkdirAll(filepath.Dir(dbPath), 0o755); err != nil {
			return nil, fmt.Errorf("create db dir: %w", err)
		}
	}
	dsn := dbPath
	if dbPath != ":memory:" {
		dsn = fmt.Sprintf("file:%s?_pragma=journal_mode(WAL)&_pragma=foreign_keys(ON)&_pragma=busy_timeout(5000)", dbPath)
	}
	conn, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open sqlite: %w", err)
	}
	conn.SetMaxOpenConns(1) // SQLite single-writer safety

	if dbPath == ":memory:" {
		if _, err := conn.Exec("PRAGMA foreign_keys = ON;"); err != nil {
			conn.Close()
			return nil, err
		}
	}
	if _, err := conn.Exec(migrations.InitialSchemaSQL); err != nil {
		conn.Close()
		return nil, fmt.Errorf("apply initial migration: %w", err)
	}
	return &SQLiteStore{db: conn}, nil
}

func (s *SQLiteStore) Close() error {
	return s.db.Close()
}

func (s *SQLiteStore) SaveHardware(ctx context.Context, hw domain.HardwareSnapshot) error {
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO hardware_profiles (id, gpu_name, vendor, os_driver_mode, vram_total_mb, vram_usable_mb, detected_at)
		VALUES (?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(id) DO UPDATE SET
			gpu_name = excluded.gpu_name,
			os_driver_mode = excluded.os_driver_mode,
			vram_total_mb = excluded.vram_total_mb,
			vram_usable_mb = excluded.vram_usable_mb,
			detected_at = excluded.detected_at
	`, hw.ID, hw.GPUName, string(hw.Vendor), hw.OSDriverMode, hw.VRAMTotalMB, hw.VRAMUsableMB, hw.DetectedAt.UTC().Format(time.RFC3339))
	return err
}

func (s *SQLiteStore) UpsertSource(ctx context.Context, src domain.ModelSource) error {
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO model_sources (id, source_uri, arch, block_count, hidden_dim, n_kv, head_dim, sha256, local_path, size_bytes)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(source_uri) DO UPDATE SET
			arch = excluded.arch,
			block_count = excluded.block_count,
			hidden_dim = excluded.hidden_dim,
			n_kv = excluded.n_kv,
			head_dim = excluded.head_dim,
			sha256 = excluded.sha256,
			local_path = excluded.local_path,
			size_bytes = excluded.size_bytes
	`, src.ID, src.SourceURI, src.Arch, src.BlockCount, src.HiddenDim, src.NKV, src.HeadDim, src.SHA256, src.LocalPath, src.SizeBytes)
	return err
}

func (s *SQLiteStore) GetSource(ctx context.Context, id string) (domain.ModelSource, error) {
	var src domain.ModelSource
	err := s.db.QueryRowContext(ctx, `
		SELECT id, source_uri, arch, block_count, hidden_dim, n_kv, head_dim, sha256, local_path, size_bytes
		FROM model_sources WHERE id = ?
	`, id).Scan(
		&src.ID, &src.SourceURI, &src.Arch, &src.BlockCount, &src.HiddenDim,
		&src.NKV, &src.HeadDim, &src.SHA256, &src.LocalPath, &src.SizeBytes,
	)
	return src, err
}

func (s *SQLiteStore) SaveCartridge(ctx context.Context, c domain.CartridgeArtifact) error {
	hasV11 := 0
	if c.HasV11GPTQ {
		hasV11 = 1
	}
	created := c.CreatedAt
	if created.IsZero() {
		created = time.Now().UTC()
	}
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO cartridge_artifacts (
			id, source_id, model_alias, profile, has_v11_gptq, kd_steps,
			format_version, file_path, file_size_bytes, sha256, created_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(file_path) DO UPDATE SET
			model_alias = excluded.model_alias,
			profile = excluded.profile,
			has_v11_gptq = excluded.has_v11_gptq,
			kd_steps = excluded.kd_steps,
			file_size_bytes = excluded.file_size_bytes,
			sha256 = excluded.sha256
	`, c.ID, c.SourceID, c.ModelAlias, string(c.Profile), hasV11, c.KDSteps,
		c.FormatVersion, c.FilePath, c.FileSizeBytes, c.SHA256, created.UTC().Format(time.RFC3339))
	return err
}

func (s *SQLiteStore) FindByAlias(ctx context.Context, alias string) (*domain.CartridgeArtifact, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, source_id, model_alias, profile, has_v11_gptq, kd_steps,
		       format_version, file_path, file_size_bytes, sha256, created_at
		FROM cartridge_artifacts
		WHERE model_alias = ?
		ORDER BY kd_steps DESC, created_at DESC
		LIMIT 1
	`, alias)
	return scanCartridge(row)
}

func (s *SQLiteStore) FindByAliasAndProfile(ctx context.Context, alias string, profile domain.CompressionProfile) (*domain.CartridgeArtifact, error) {
	row := s.db.QueryRowContext(ctx, `
		SELECT id, source_id, model_alias, profile, has_v11_gptq, kd_steps,
		       format_version, file_path, file_size_bytes, sha256, created_at
		FROM cartridge_artifacts
		WHERE model_alias = ? AND profile = ?
		ORDER BY kd_steps DESC, created_at DESC
		LIMIT 1
	`, alias, string(profile))
	return scanCartridge(row)
}

func (s *SQLiteStore) ListCartridges(ctx context.Context) ([]domain.CartridgeArtifact, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, source_id, model_alias, profile, has_v11_gptq, kd_steps,
		       format_version, file_path, file_size_bytes, sha256, created_at
		FROM cartridge_artifacts
		ORDER BY created_at DESC
	`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var list []domain.CartridgeArtifact
	for rows.Next() {
		var c domain.CartridgeArtifact
		var prof, createdStr string
		var hasV11 int
		if err := rows.Scan(
			&c.ID, &c.SourceID, &c.ModelAlias, &prof, &hasV11, &c.KDSteps,
			&c.FormatVersion, &c.FilePath, &c.FileSizeBytes, &c.SHA256, &createdStr,
		); err != nil {
			return nil, err
		}
		c.Profile = domain.CompressionProfile(prof)
		c.HasV11GPTQ = hasV11 != 0
		c.CreatedAt, _ = time.Parse(time.RFC3339, createdStr)
		list = append(list, c)
	}
	return list, rows.Err()
}

func (s *SQLiteStore) CreateJob(ctx context.Context, job domain.OptimizationJob) error {
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO optimization_jobs (id, source_id, cartridge_id, status, stages_json, error_message, duration_sec, started_at)
		VALUES (?, ?, NULLIF(?, ''), ?, ?, ?, ?, ?)
	`, job.ID, job.SourceID, job.CartridgeID, job.Status, job.StagesJSON, job.ErrorMessage, job.DurationSec, job.StartedAt.UTC().Format(time.RFC3339))
	return err
}

func (s *SQLiteStore) UpdateJob(ctx context.Context, job domain.OptimizationJob) error {
	var finished any
	if !job.FinishedAt.IsZero() {
		finished = job.FinishedAt.UTC().Format(time.RFC3339)
	}
	_, err := s.db.ExecContext(ctx, `
		UPDATE optimization_jobs
		SET cartridge_id = NULLIF(?, ''), status = ?, error_message = ?, duration_sec = ?, finished_at = ?
		WHERE id = ?
	`, job.CartridgeID, job.Status, job.ErrorMessage, job.DurationSec, finished, job.ID)
	return err
}

func (s *SQLiteStore) RecordBenchmark(ctx context.Context, res domain.BenchmarkResult) error {
	created := res.CreatedAt
	if created.IsZero() {
		created = time.Now().UTC()
	}
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO benchmark_runs (
			id, cartridge_id, hardware_id, suite_name, humaneval_pass1,
			gsm8k_em, ruler8k_score, prefill_512_tps, decode_tps, raw_report_json, created_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`, res.ID, res.CartridgeID, res.HardwareID, res.SuiteName, res.HumanEvalP1,
		res.GSM8KEM, res.RULER8KScore, res.Prefill512TPS, res.DecodeTPS, res.RawReportJSON, created.UTC().Format(time.RFC3339))
	return err
}

func (s *SQLiteStore) RecordSession(ctx context.Context, sess domain.InferenceSession) error {
	started := sess.StartedAt
	if started.IsZero() {
		started = time.Now().UTC()
	}
	kv := sess.NegotiatedKVDType
	if kv != "bf16" {
		kv = "fp8"
	}
	pm := sess.PrefillMode
	if pm != "chunk512" {
		pm = "full"
	}
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO inference_sessions (
			id, cartridge_id, hardware_id, negotiated_max_seq, negotiated_kv_dtype,
			prefill_mode, cuda_free_mb, avg_ttft_ms, avg_decode_tps, started_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`, sess.ID, sess.CartridgeID, sess.HardwareID, sess.NegotiatedMaxSeq, kv, pm,
		sess.CUDAFreeMB, sess.AvgTTFTMS, sess.AvgDecodeTPS, started.UTC().Format(time.RFC3339))
	return err
}

func (s *SQLiteStore) ListJobs(ctx context.Context, limit int) ([]domain.OptimizationJob, error) {
	if limit <= 0 {
		limit = 20
	}
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, source_id, COALESCE(cartridge_id, ''), status, stages_json, error_message, duration_sec, started_at, COALESCE(finished_at, '')
		FROM optimization_jobs
		ORDER BY started_at DESC
		LIMIT ?
	`, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var out []domain.OptimizationJob
	for rows.Next() {
		var j domain.OptimizationJob
		var startedStr, finishedStr string
		if err := rows.Scan(
			&j.ID, &j.SourceID, &j.CartridgeID, &j.Status, &j.StagesJSON,
			&j.ErrorMessage, &j.DurationSec, &startedStr, &finishedStr,
		); err != nil {
			return nil, err
		}
		j.StartedAt, _ = time.Parse(time.RFC3339, startedStr)
		if finishedStr != "" {
			j.FinishedAt, _ = time.Parse(time.RFC3339, finishedStr)
		}
		out = append(out, j)
	}
	return out, rows.Err()
}

func (s *SQLiteStore) ListBenchmarks(ctx context.Context, limit int) ([]domain.BenchmarkResult, error) {
	if limit <= 0 {
		limit = 20
	}
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, cartridge_id, hardware_id, suite_name, humaneval_pass1,
		       gsm8k_em, ruler8k_score, prefill_512_tps, decode_tps, raw_report_json, created_at
		FROM benchmark_runs
		ORDER BY created_at DESC
		LIMIT ?
	`, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var out []domain.BenchmarkResult
	for rows.Next() {
		var b domain.BenchmarkResult
		var createdStr string
		if err := rows.Scan(
			&b.ID, &b.CartridgeID, &b.HardwareID, &b.SuiteName, &b.HumanEvalP1,
			&b.GSM8KEM, &b.RULER8KScore, &b.Prefill512TPS, &b.DecodeTPS, &b.RawReportJSON, &createdStr,
		); err != nil {
			return nil, err
		}
		b.CreatedAt, _ = time.Parse(time.RFC3339, createdStr)
		out = append(out, b)
	}
	return out, rows.Err()
}

func scanCartridge(row *sql.Row) (*domain.CartridgeArtifact, error) {
	var c domain.CartridgeArtifact
	var prof, createdStr string
	var hasV11 int
	err := row.Scan(
		&c.ID, &c.SourceID, &c.ModelAlias, &prof, &hasV11, &c.KDSteps,
		&c.FormatVersion, &c.FilePath, &c.FileSizeBytes, &c.SHA256, &createdStr,
	)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	c.Profile = domain.CompressionProfile(prof)
	c.HasV11GPTQ = hasV11 != 0
	c.CreatedAt, _ = time.Parse(time.RFC3339, createdStr)
	return &c, nil
}
