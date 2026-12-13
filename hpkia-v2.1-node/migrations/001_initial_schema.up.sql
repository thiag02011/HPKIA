-- Copyright 2026 HPKIA Authors
-- SPDX-License-Identifier: Apache-2.0

-- 001_initial_schema.up.sql
-- HPKIA v2.1 Control Plane Catalog & Telemetry Schema (SQLite WAL / PostgreSQL ANSI compatible)

CREATE TABLE IF NOT EXISTS hardware_profiles (
    id              TEXT PRIMARY KEY,
    gpu_name        TEXT NOT NULL,
    vendor          TEXT NOT NULL CHECK (vendor IN ('nvidia', 'amd', 'cpu')),
    os_driver_mode  TEXT NOT NULL,
    vram_total_mb   INTEGER NOT NULL,
    vram_usable_mb  INTEGER NOT NULL,
    detected_at     TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_sources (
    id              TEXT PRIMARY KEY,
    source_uri      TEXT NOT NULL UNIQUE,
    arch            TEXT NOT NULL,
    block_count     INTEGER NOT NULL,
    hidden_dim      INTEGER NOT NULL,
    n_kv            INTEGER NOT NULL DEFAULT 8,
    head_dim        INTEGER NOT NULL DEFAULT 128,
    sha256          TEXT NOT NULL,
    local_path      TEXT NOT NULL,
    size_bytes      INTEGER NOT NULL,
    created_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS cartridge_artifacts (
    id              TEXT PRIMARY KEY,
    source_id       TEXT NOT NULL REFERENCES model_sources(id) ON DELETE CASCADE,
    model_alias     TEXT NOT NULL,
    profile         TEXT NOT NULL CHECK (profile IN ('p1', 'p2', 'p3a', 'p3b', 'p3b_plus', 'p3c', 'p3d', 'p3d_plus', 'v11_gptq', 'moe_asym')),
    has_v11_gptq    INTEGER NOT NULL DEFAULT 0,
    kd_steps        INTEGER NOT NULL DEFAULT 0,
    format_version  TEXT NOT NULL DEFAULT '2.0',
    file_path       TEXT NOT NULL UNIQUE,
    file_size_bytes INTEGER NOT NULL,
    sha256          TEXT NOT NULL,
    created_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_cartridge_alias_profile
    ON cartridge_artifacts(model_alias, profile, kd_steps);

CREATE TABLE IF NOT EXISTS optimization_jobs (
    id              TEXT PRIMARY KEY,
    source_id       TEXT NOT NULL REFERENCES model_sources(id) ON DELETE CASCADE,
    cartridge_id    TEXT REFERENCES cartridge_artifacts(id) ON DELETE SET NULL,
    status          TEXT NOT NULL CHECK (status IN ('pending', 'running', 'succeeded', 'failed')),
    stages_json     TEXT NOT NULL,
    error_message   TEXT NOT NULL DEFAULT '',
    duration_sec    REAL NOT NULL DEFAULT 0,
    started_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at     TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON optimization_jobs(status, started_at DESC);

CREATE TABLE IF NOT EXISTS inference_sessions (
    id                  TEXT PRIMARY KEY,
    cartridge_id        TEXT NOT NULL REFERENCES cartridge_artifacts(id) ON DELETE CASCADE,
    hardware_id         TEXT NOT NULL REFERENCES hardware_profiles(id) ON DELETE CASCADE,
    negotiated_max_seq  INTEGER NOT NULL,
    negotiated_kv_dtype TEXT NOT NULL CHECK (negotiated_kv_dtype IN ('fp8', 'bf16')),
    prefill_mode        TEXT NOT NULL CHECK (prefill_mode IN ('full', 'chunk512')),
    cuda_free_mb        INTEGER NOT NULL,
    avg_ttft_ms         REAL NOT NULL DEFAULT 0,
    avg_decode_tps      REAL NOT NULL DEFAULT 0,
    started_at          TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS benchmark_runs (
    id              TEXT PRIMARY KEY,
    cartridge_id    TEXT NOT NULL REFERENCES cartridge_artifacts(id) ON DELETE CASCADE,
    hardware_id     TEXT NOT NULL REFERENCES hardware_profiles(id) ON DELETE CASCADE,
    suite_name      TEXT NOT NULL,
    humaneval_pass1 REAL NOT NULL DEFAULT 0,
    gsm8k_em        REAL NOT NULL DEFAULT 0,
    ruler8k_score   REAL NOT NULL DEFAULT 0,
    prefill_512_tps REAL NOT NULL DEFAULT 0,
    decode_tps      REAL NOT NULL DEFAULT 0,
    raw_report_json TEXT NOT NULL,
    created_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_bench_cartridge ON benchmark_runs(cartridge_id, created_at DESC);
