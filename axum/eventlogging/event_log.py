"""
Human-readable event log alongside DB writes.

One stream, no dashboard. A database write and a human-readable line,
emitted at the same moment from the same event, never reconstructed
separately.

Log format:
  [run_id][dataset][wave, daemon][role→action][tokens]
"""
import sys
from datetime import datetime, timezone
from typing import Optional, TextIO


class EventLog:
    """
    Structured event logger that writes to both a file and stderr.
    Every event is emitted as a single human-readable line that can be
    grepped/tailed for live visibility.

    Format: [run_id][dataset][context][message]
    """

    def __init__(self, log_path: str, run_id: str = "", dataset: str = ""):
        self.run_id = run_id
        self.dataset = dataset
        self._file: Optional[TextIO] = open(log_path, "a", buffering=1)

    def set_context(self, run_id: str, dataset: str = ""):
        self.run_id = run_id
        self.dataset = dataset

    def _emit(self, context: str, message: str):
        """Write one line to log file + stderr."""
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        parts = []
        if self.run_id:
            parts.append(f"[{self.run_id}]")
        if self.dataset:
            parts.append(f"[{self.dataset}]")
        if context:
            parts.append(f"[{context}]")
        parts.append(message)
        line = "".join(parts)
        full = f"[{ts}] {line}"
        sys.stderr.write(full + "\n")
        if self._file:
            self._file.write(full + "\n")

    # Kratos events

    def kratos_decision(self, message: str):
        self._emit("kratos", message)

    def kratos_thinking(self, text: str):
        """Log first 2 lines of Kratos's reasoning text between tool calls."""
        lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
        if lines:
            short = " | ".join(lines[:2])
            if len(short) > 150:
                short = short[:150] + "..."
            self._emit("kratos", f"[thinking] {short}")

    def kratos_launch_daemon(self, daemon_id: str, task: str, wave: int, slot: int):
        short_task = task[:80] + "..." if len(task) > 80 else task
        self._emit(
            f"wave {wave}, slot {slot}",
            f"[kratos→daemon {daemon_id}] {short_task}",
        )

    def kratos_consult_delphi(self, question: str):
        short_q = question[:80] + "..." if len(question) > 80 else question
        self._emit("kratos", f"[kratos→delphi] {short_q}")

    def kratos_check_moira(self, verdict: str):
        self._emit("kratos", f"[moira verdict: {verdict}]")

    # Daemon events

    def daemon_started(self, daemon_id: str, wave: int, slot: int):
        self._emit(f"daemon {daemon_id}", f"[started] wave={wave} slot={slot}")

    def daemon_thinking(self, daemon_id: str, text: str):
        """Log first 2 lines of the daemon's reasoning text."""
        lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
        if lines:
            short = " | ".join(lines[:2])
            if len(short) > 150:
                short = short[:150] + "..."
            self._emit(f"daemon {daemon_id}", f"[thinking] {short}")

    def daemon_code_output(self, daemon_id: str, stdout_excerpt: str, status: str):
        """Log a short excerpt of code execution output."""
        short = stdout_excerpt.strip().replace("\n", " ")[:150]
        if short:
            self._emit(f"daemon {daemon_id}", f"[output][{status}] {short}")

    def daemon_report(self, daemon_id: str, what_it_found: str):
        """Log a short excerpt of the daemon's completion report findings."""
        short = what_it_found.strip().replace("\n", " ")[:150]
        if short:
            self._emit(f"daemon {daemon_id}", f"[report] {short}")

    def daemon_executed(self, daemon_id: str, lines: int, status: str, duration_ms: int):
        self._emit(
            f"daemon {daemon_id}",
            f"[executed {lines} lines][status: {status}][{duration_ms}ms]",
        )

    def daemon_moves(self, daemon_id: str, moves: list):
        self._emit(f"daemon {daemon_id}", f"[moves: {', '.join(moves)}]")

    def daemon_completed(self, daemon_id: str, reason: str, turns: int):
        self._emit(
            f"daemon {daemon_id}",
            f"[completed: {reason}][turns: {turns}]",
        )

    def daemon_error(self, daemon_id: str, error: str):
        self._emit(f"daemon {daemon_id}", f"[ERROR: {error}]")

    # Token and call events

    def llm_call(self, role: str, input_tokens: int, output_tokens: int, latency_ms: int, daemon_id: str = ""):
        ctx = f"{role}"
        if daemon_id:
            ctx = f"daemon {daemon_id}"
        self._emit(ctx, f"[{input_tokens} in / {output_tokens} out tokens][{latency_ms}ms]")

    # Context management

    def context_compaction(self, role: str, before: int, after: int):
        self._emit(role, f"[context_compaction][before: {before} tokens][after: {after} tokens]")

    def context_length_exceeded(self, role: str, daemon_id: str = ""):
        ctx = role
        if daemon_id:
            ctx = f"daemon {daemon_id}"
        self._emit(ctx, "[context_length_exceeded]")

    # Network and retry events

    def network_error(self, event_type: str, retry: int = 0, call_id: str = ""):
        self._emit("infra", f"[{event_type}][retry: {retry}][call: {call_id}]")

    # Wave events

    def wave_started(self, wave_index: int, daemon_count: int, concurrency: int):
        self._emit(
            f"wave {wave_index}",
            f"[launched {daemon_count} daemons, concurrency={concurrency}]",
        )

    def wave_completed(self, wave_index: int):
        self._emit(f"wave {wave_index}", "[wave completed]")

    # Run lifecycle

    def run_started(self, harness: str, model: str, dataset: str, config: str = ""):
        self._emit("", f"[START] harness={harness} model={model} dataset={dataset} config={config}")

    def run_completed(self, total_input: int, total_output: int, duration_s: float):
        self._emit(
            "",
            f"[END] tokens: {total_input} in / {total_output} out, duration: {duration_s:.1f}s",
        )

    def run_failed(self, error: str):
        self._emit("", f"[FAILED] {error}")

    # Moira and Delphi events

    def moira_initialized(self, principles: str):
        short = principles[:120] + "..." if len(principles) > 120 else principles
        self._emit("moira", f"[initialized][principles: {short}]")

    def delphi_response(self, scenarios_count: int):
        self._emit("delphi", f"[returned {scenarios_count} scenarios]")

    def close(self):
        if self._file:
            self._file.close()
            self._file = None
