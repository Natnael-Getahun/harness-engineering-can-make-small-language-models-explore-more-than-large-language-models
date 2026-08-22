-- Database schema for the experiment results.
-- SQLite. Single file, one source of truth, no parallel file-tree bookkeeping.
-- Every write happens live, at the moment the event occurs.

-- one row per full analysis run (one harness x one dataset x one repeat x one daemon-config)
CREATE TABLE IF NOT EXISTS runs (
    run_id                      TEXT PRIMARY KEY,
    harness                     TEXT NOT NULL,   -- 'axum' | 'claude_code' | 'codex' | 'opencode'
    model_tag                   TEXT NOT NULL,   -- e.g. 'gemma4:31b-cloud', 'glm-5.2'
    model_reported_version      TEXT,
    dataset_id                  TEXT NOT NULL,
    dataset_name_shown          TEXT,             -- the anonymized name/labels actually given
    repeat_index                INTEGER NOT NULL,
    daemon_config_type          TEXT,             -- 'fixed' | 'auto' | NULL (axum only)
    concurrency_cap             INTEGER,          -- axum only
    total_daemon_target         INTEGER,          -- axum only, fixed configs
    models_at_a_time_available  INTEGER,          -- actual Ollama slots available this run (2 or 3)
    harness_code_commit         TEXT,
    cli_tool_version            TEXT,
    commandments_version_hash   TEXT,
    started_at                  TEXT,
    ended_at                    TEXT,
    status                      TEXT,             -- 'running' | 'completed' | 'failed' | 'aborted'
    total_input_tokens          INTEGER,
    total_output_tokens         INTEGER,
    total_cost_usd              REAL
);

-- one row per LLM call, any role
CREATE TABLE IF NOT EXISTS agent_calls (
    call_id                 TEXT PRIMARY KEY,
    run_id                  TEXT REFERENCES runs(run_id),
    agent_role              TEXT NOT NULL,      -- 'kratos' | 'daemon' | 'delphi' | 'moira' | 'extraction'
    daemon_id               TEXT,               -- nullable, daemon-role calls only
    wave_index              INTEGER,            -- axum only
    sequence_index          INTEGER NOT NULL,   -- ordinal position within the run
    model_used              TEXT,
    context_length_at_call  INTEGER,
    input_tokens            INTEGER,
    output_tokens           INTEGER,
    latency_ms              INTEGER,
    cost_usd                REAL,
    status                  TEXT,               -- 'success' | 'error' | 'context_length_exceeded' | 'queue_rejected' | 'retried'
    retry_count             INTEGER DEFAULT 0,
    lines_in                INTEGER,            -- section VII
    lines_out               INTEGER,
    timestamp               TEXT NOT NULL
);

-- one row per time any role compacts its context 
CREATE TABLE IF NOT EXISTS context_compactions (
    compaction_id           TEXT PRIMARY KEY,
    run_id                  TEXT REFERENCES runs(run_id),
    agent_role              TEXT,
    context_length_before   INTEGER,
    context_length_after    INTEGER,
    timestamp               TEXT
);

-- one row per executed code snippet
CREATE TABLE IF NOT EXISTS code_executions (
    execution_id            TEXT PRIMARY KEY,
    run_id                  TEXT REFERENCES runs(run_id),
    daemon_id               TEXT,
    sequence_index          INTEGER,
    code_snippet            TEXT NOT NULL,
    timestamp               TEXT NOT NULL,
    execution_status        TEXT,               -- 'success' | 'error' | 'timeout'
    stdout                  TEXT,
    stderr                  TEXT,
    execution_time_ms       INTEGER
);

-- one row per detected move, extracted live as code executes 
CREATE TABLE IF NOT EXISTS moves (
    move_id                 TEXT PRIMARY KEY,
    run_id                  TEXT REFERENCES runs(run_id),
    daemon_id               TEXT,
    move_category           TEXT NOT NULL,      -- must match The Ledger's taxonomy exactly
    source_execution_id     TEXT,
    extraction_method       TEXT,               -- 'static' | 'llm_fallback'
    daemon_sequence_index   INTEGER,            -- for coverage-over-time
    timestamp               TEXT NOT NULL
);

-- one row per daemon spawned
CREATE TABLE IF NOT EXISTS daemon_lifecycle (
    daemon_id               TEXT PRIMARY KEY,
    run_id                  TEXT REFERENCES runs(run_id),
    wave_index              INTEGER,
    concurrent_slot_index   INTEGER,
    spawned_at              TEXT,
    completed_at            TEXT,
    completion_reason       TEXT,               -- 'return_condition_met' | 'context_length_exceeded' | 'aborted' | 'error'
    wait_time_before_start_ms   INTEGER,
    turns_to_completion         INTEGER
);

-- transient infra failures, kept separate from analytical signal 
CREATE TABLE IF NOT EXISTS network_events (
    event_id                TEXT PRIMARY KEY,
    run_id                  TEXT REFERENCES runs(run_id),
    call_id                 TEXT,
    event_type              TEXT,               -- 'timeout' | 'connection_error' | 'queue_full_rejected'
    retry_attempt           INTEGER,
    timestamp               TEXT
);

-- raw CLI output stored for later extraction (Spec §X — don't lose anything)
CREATE TABLE IF NOT EXISTS cli_transcripts (
    transcript_id           TEXT PRIMARY KEY,
    run_id                  TEXT REFERENCES runs(run_id),
    harness                 TEXT NOT NULL,   -- 'claude_code' | 'codex' | 'opencode'
    raw_output              TEXT NOT NULL,    -- the full stdout+stderr from the CLI
    timestamp               TEXT NOT NULL
);

-- Indexes for efficient querying
CREATE INDEX IF NOT EXISTS idx_agent_calls_run ON agent_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_agent_calls_role ON agent_calls(agent_role);
CREATE INDEX IF NOT EXISTS idx_code_executions_run ON code_executions(run_id);
CREATE INDEX IF NOT EXISTS idx_moves_run ON moves(run_id);
CREATE INDEX IF NOT EXISTS idx_moves_category ON moves(move_category);
CREATE INDEX IF NOT EXISTS idx_daemon_lifecycle_run ON daemon_lifecycle(run_id);
CREATE INDEX IF NOT EXISTS idx_network_events_run ON network_events(run_id);
