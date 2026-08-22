"""
SQLite store for run data.

Single file, one source of truth, no parallel file-tree bookkeeping.
Every write happens live at the moment the event occurs.

Thread-safety: All writes are serialized via a threading.Lock. This is
required because Kratos launches daemon waves via ThreadPoolExecutor and
multiple threads call insert_* concurrently. Without the lock, SQLite
interleaves transactions and silently drops rows (the old 'except: pass'
behaviour). The lock is lightweight, since daemon writes are brief and infrequent
relative to the LLM calls that dominate wall-clock time.
"""
import sqlite3
import uuid
import json
import os
import threading
import logging
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

log = logging.getLogger(__name__)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _uuid() -> str:
    return str(uuid.uuid4())


class Store:
    """SQLite-backed store for all research data.

    Thread-safe: all writes are serialized via a per-instance lock.
    WAL mode is enabled for concurrent readers during writes.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._write_lock = threading.Lock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=10000")
        self._migrate()

    def _migrate(self):
        """Run schema.sql to create all tables."""
        schema_path = os.path.join(os.path.dirname(__file__), "schema.sql")
        with open(schema_path) as f:
            self.conn.executescript(f.read())
        self._safe_commit()

    def _safe_commit(self):
        """Commit, but if the transaction is in a bad state (e.g. another
        concurrent thread rolled it back), rollback and retry once.
        This prevents 'cannot commit - no transaction is active' crashes."""
        try:
            self.conn.commit()
        except Exception:
            try:
                self.conn.rollback()
                self.conn.commit()
            except Exception:
                log.warning("DB commit failed after rollback", exc_info=True)

    def close(self):
        self.conn.close()

    # Runs

    def create_run(
        self,
        harness: str,
        model_tag: str,
        dataset_id: str,
        repeat_index: int,
        dataset_name_shown: str = "",
        daemon_config_type: str = "",
        concurrency_cap: int = 0,
        total_daemon_target: int = 0,
        models_at_a_time_available: int = 0,
        commandments_version_hash: str = "",
    ) -> str:
        run_id = f"run_{_uuid()[:8]}"
        with self._write_lock:
            self.conn.execute(
                """INSERT INTO runs
                   (run_id, harness, model_tag, dataset_id, dataset_name_shown,
                    repeat_index, daemon_config_type, concurrency_cap,
                    total_daemon_target, models_at_a_time_available,
                    commandments_version_hash, status, started_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)""",
                (run_id, harness, model_tag, dataset_id, dataset_name_shown,
                 repeat_index, daemon_config_type, concurrency_cap,
                 total_daemon_target, models_at_a_time_available,
                 commandments_version_hash, _utcnow()),
            )
            self._safe_commit()
        return run_id

    def complete_run(
        self,
        run_id: str,
        status: str = "completed",
        total_input_tokens: int = 0,
        total_output_tokens: int = 0,
        total_cost_usd: float = 0.0,
    ):
        with self._write_lock:
            self.conn.execute(
                """UPDATE runs SET status=?, ended_at=?,
                   total_input_tokens=?, total_output_tokens=?, total_cost_usd=?
                   WHERE run_id=?""",
                (status, _utcnow(), total_input_tokens, total_output_tokens,
                 total_cost_usd, run_id),
            )
            self._safe_commit()

    def get_run(self, run_id: str) -> Optional[Dict]:
        row = self.conn.execute(
            "SELECT * FROM runs WHERE run_id=?", (run_id,)
        ).fetchone()
        return dict(row) if row else None

    # Agent calls

    def insert_agent_call(
        self,
        run_id: str,
        agent_role: str,
        sequence_index: int,
        model_used: str = "",
        daemon_id: str = "",
        wave_index: int = -1,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: int = 0,
        cost_usd: float = 0.0,
        status: str = "success",
        retry_count: int = 0,
        lines_in: int = 0,
        lines_out: int = 0,
        context_length_at_call: int = 0,
    ) -> str:
        call_id = f"call_{_uuid()[:8]}"
        with self._write_lock:
            self.conn.execute(
                """INSERT INTO agent_calls
                   (call_id, run_id, agent_role, daemon_id, wave_index,
                    sequence_index, model_used, context_length_at_call,
                    input_tokens, output_tokens, latency_ms, cost_usd,
                    status, retry_count, lines_in, lines_out, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (call_id, run_id, agent_role, daemon_id, wave_index,
                 sequence_index, model_used, context_length_at_call,
                 input_tokens, output_tokens, latency_ms, cost_usd,
                 status, retry_count, lines_in, lines_out, _utcnow()),
            )
            self._safe_commit()
        return call_id

    # Context compactions

    def insert_compaction(
        self,
        run_id: str,
        agent_role: str,
        context_length_before: int,
        context_length_after: int,
    ) -> str:
        comp_id = f"comp_{_uuid()[:8]}"
        with self._write_lock:
            self.conn.execute(
                """INSERT INTO context_compactions
                   (compaction_id, run_id, agent_role,
                    context_length_before, context_length_after, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (comp_id, run_id, agent_role,
                 context_length_before, context_length_after, _utcnow()),
            )
            self._safe_commit()
        return comp_id

    # Code executions

    def insert_code_execution(
        self,
        run_id: str,
        code_snippet: str,
        daemon_id: str = "",
        sequence_index: int = 0,
        execution_status: str = "success",
        stdout: str = "",
        stderr: str = "",
        execution_time_ms: int = 0,
    ) -> str:
        exec_id = f"exec_{_uuid()[:8]}"
        with self._write_lock:
            self.conn.execute(
                """INSERT INTO code_executions
                   (execution_id, run_id, daemon_id, sequence_index,
                    code_snippet, timestamp, execution_status,
                    stdout, stderr, execution_time_ms)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (exec_id, run_id, daemon_id, sequence_index,
                 code_snippet, _utcnow(), execution_status,
                 stdout, stderr, execution_time_ms),
            )
            self._safe_commit()
        return exec_id

    # Moves

    def insert_move(
        self,
        run_id: str,
        move_category: str,
        daemon_id: str = "",
        source_execution_id: str = "",
        extraction_method: str = "static",
        daemon_sequence_index: int = 0,
    ) -> str:
        move_id = f"move_{_uuid()[:8]}"
        with self._write_lock:
            self.conn.execute(
                """INSERT INTO moves
                   (move_id, run_id, daemon_id, move_category,
                    source_execution_id, extraction_method,
                    daemon_sequence_index, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (move_id, run_id, daemon_id, move_category,
                 source_execution_id, extraction_method,
                 daemon_sequence_index, _utcnow()),
            )
            self._safe_commit()
        return move_id

    def get_unique_moves_for_run(self, run_id: str) -> List[str]:
        """Return distinct move categories for a run."""
        rows = self.conn.execute(
            "SELECT DISTINCT move_category FROM moves WHERE run_id=?",
            (run_id,),
        ).fetchall()
        return [r["move_category"] for r in rows]

    # Daemon lifecycle

    def insert_daemon_lifecycle(
        self,
        daemon_id: str,
        run_id: str,
        wave_index: int = 0,
        concurrent_slot_index: int = 0,
    ):
        with self._write_lock:
            self.conn.execute(
                """INSERT INTO daemon_lifecycle
                   (daemon_id, run_id, wave_index, concurrent_slot_index,
                    spawned_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (daemon_id, run_id, wave_index, concurrent_slot_index,
                 _utcnow()),
            )
            self._safe_commit()

    def complete_daemon_lifecycle(
        self,
        daemon_id: str,
        completion_reason: str = "return_condition_met",
        turns_to_completion: int = 0,
        wait_time_before_start_ms: int = 0,
    ):
        with self._write_lock:
            self.conn.execute(
                """UPDATE daemon_lifecycle
                   SET completed_at=?, completion_reason=?,
                       turns_to_completion=?, wait_time_before_start_ms=?
                   WHERE daemon_id=?""",
                (_utcnow(), completion_reason, turns_to_completion,
                 wait_time_before_start_ms, daemon_id),
            )
            self._safe_commit()

    # Network events

    def insert_network_event(
        self,
        run_id: str,
        event_type: str,
        call_id: str = "",
        retry_attempt: int = 0,
    ) -> str:
        event_id = f"net_{_uuid()[:8]}"
        with self._write_lock:
            self.conn.execute(
                """INSERT INTO network_events
                   (event_id, run_id, call_id, event_type,
                    retry_attempt, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (event_id, run_id, call_id, event_type,
                 retry_attempt, _utcnow()),
            )
            self._safe_commit()
        return event_id

    # CLI transcripts (raw output stored for extraction)

    def insert_cli_transcript(
        self,
        run_id: str,
        harness: str,
        raw_output: str,
    ) -> str:
        """Store the full raw output from a CLI harness run.
        This is the ground truth. Code extraction runs on this, and
        if extraction misses something, we can re-run it from here."""
        transcript_id = f"transcript_{_uuid()[:8]}"
        with self._write_lock:
            self.conn.execute(
                """INSERT INTO cli_transcripts
                   (transcript_id, run_id, harness, raw_output, timestamp)
                   VALUES (?, ?, ?, ?, ?)""",
                (transcript_id, run_id, harness, raw_output, _utcnow()),
            )
            self._safe_commit()
        return transcript_id

    def get_cli_transcript(self, run_id: str) -> Optional[str]:
        """Retrieve the raw CLI output for a run."""
        row = self.conn.execute(
            "SELECT raw_output FROM cli_transcripts WHERE run_id=? ORDER BY timestamp DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        return row["raw_output"] if row else None

    # Aggregate queries

    def coverage_over_time(self, run_id: str) -> List[Dict]:
        """Cumulative unique moves over daemon sequence index."""
        rows = self.conn.execute(
            """SELECT daemon_sequence_index, move_category
               FROM moves WHERE run_id=?
               ORDER BY daemon_sequence_index, timestamp""",
            (run_id,),
        ).fetchall()
        seen = set()
        curve = []
        for r in rows:
            seen.add(r["move_category"])
            curve.append({
                "daemon_index": r["daemon_sequence_index"],
                "cumulative_unique": len(seen),
            })
        return curve

    def token_breakdown_by_role(self, run_id: str) -> List[Dict]:
        rows = self.conn.execute(
            """SELECT agent_role,
                      SUM(input_tokens) as total_input,
                      SUM(output_tokens) as total_output,
                      COUNT(*) as call_count
               FROM agent_calls WHERE run_id=?
               GROUP BY agent_role""",
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def execution_error_rate(self, run_id: str) -> Dict:
        total = self.conn.execute(
            "SELECT COUNT(*) as c FROM code_executions WHERE run_id=?",
            (run_id,),
        ).fetchone()["c"]
        errors = self.conn.execute(
            "SELECT COUNT(*) as c FROM code_executions WHERE run_id=? AND execution_status != 'success'",
            (run_id,),
        ).fetchone()["c"]
        return {"total": total, "errors": errors,
                "rate": errors / total if total else 0.0}

    def context_length_exceeded_rate(self, run_id: str) -> Dict:
        total = self.conn.execute(
            "SELECT COUNT(*) as c FROM agent_calls WHERE run_id=?",
            (run_id,),
        ).fetchone()["c"]
        exceeded = self.conn.execute(
            "SELECT COUNT(*) as c FROM agent_calls WHERE run_id=? AND status='context_length_exceeded'",
            (run_id,),
        ).fetchone()["c"]
        return {"total": total, "exceeded": exceeded,
                "rate": exceeded / total if total else 0.0}

    def export_concatenated_code(self, run_id: str) -> str:
        """Regenerate the concatenated .py from code_executions rows."""
        rows = self.conn.execute(
            """SELECT code_snippet, daemon_id, timestamp
               FROM code_executions WHERE run_id=?
               ORDER BY sequence_index""",
            (run_id,),
        ).fetchall()
        parts = [f"# AXUM Analysis Export — run {run_id}\n"]
        for r in rows:
            parts.append(f"\n# === Daemon {r['daemon_id']} | {r['timestamp']} ===\n")
            parts.append(r["code_snippet"])
            parts.append(f"\n# === End Daemon {r['daemon_id']} ===\n")
        return "\n".join(parts)
