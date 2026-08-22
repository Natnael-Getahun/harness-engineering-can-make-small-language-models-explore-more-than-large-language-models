#!/usr/bin/env python3
"""Recover opencode runs whose analysis.py code was missed by extraction.

opencode writes analysis.py to its sandbox/repo CWD (not the workspace dir),
so the file monitor never fires. The runner only parsed JSON write/edit
events as a fallback when no other code block was found, so a single trivial
import block short-circuited the real code.

This script re-reads the stored transcripts, reconstructs the FULL final
analysis.py (initial write + sequential edit patches from tool metadata),
deletes the garbage exec/move rows, and re-inserts the recovered code + moves.

Only runs where the stored code is meaningfully shorter than the reconstructed
code are touched. Healthy runs are left alone.

Usage:
    python scripts/recover_opencode_extraction.py [--db data/axum_research.db]
    python scripts/recover_opencode_extraction.py --run-id run_a4d96a21 --dry-run
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from axum.db.store import Store
from axum.taxonomy.move_schema import extract_moves_static


def _tool_events(output: str):
    for line in output.strip().split("\n"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if event.get("type") != "tool_use":
            continue
        yield event


def reconstruct_analysis_py(output: str):
    """Reconstruct the final analysis.py by replaying events in order.

    opencode interleaves write and edit tool calls. The file grows via edit
    patches applied after an initial write, so we process events
    chronologically: each write REPLACES the file, each edit patches it.
    Returns (final_code, status_message) or (None, error_message).
    """
    events = []
    for event in _tool_events(output):
        part = event.get("part", {})
        tool = part.get("tool", "")
        inp = part.get("state", {}).get("input", {})
        if tool == "write":
            fp = inp.get("filePath", "") or inp.get("file_path", "")
            content = inp.get("content", "")
            if fp.endswith(".py") and content:
                events.append(("write", content))
        elif tool == "edit":
            meta = part.get("state", {}).get("metadata", {}) or {}
            patch = None
            for key in ("filediff", "diff"):
                val = meta.get(key)
                if isinstance(val, dict):
                    patch = val.get("patch")
                elif isinstance(val, str):
                    patch = val
                if patch:
                    break
            if patch:
                events.append(("edit", patch))

    if not events:
        return None, "no write/edit events"

    current = None
    n_write = n_edit = 0
    for kind, payload in events:
        if kind == "write":
            current = payload
            n_write += 1
        else:
            applied = _apply_unified_patch(current, payload)
            if applied is None:
                return None, f"edit after write {n_write} could not be applied"
            current = applied
            n_edit += 1
    return current, f"reconstructed {len(current)} chars from {n_write} write + {n_edit} edit events"


def _apply_unified_patch(content: str, patch: str):
    """Apply a unified diff patch to content. Returns new content or None."""
    hunks = []
    minus, plus = [], []
    for ln in patch.split("\n"):
        if ln.startswith("@@"):
            if minus or plus:
                hunks.append((minus, plus))
                minus, plus = [], []
        elif ln.startswith("-") and not ln.startswith("---"):
            minus.append(ln[1:])
        elif ln.startswith("+") and not ln.startswith("+++"):
            plus.append(ln[1:])
        elif ln.startswith(" ") and not ln.startswith("+++"):
            minus.append(ln[1:])
            plus.append(ln[1:])
    if minus or plus:
        hunks.append((minus, plus))

    cur = content
    for m, p in hunks:
        if not m:
            continue
        mtext = "\n".join(m)
        idx = cur.find(mtext)
        if idx == -1:
            return None
        cur = cur[:idx] + "\n".join(p) + cur[idx + len(mtext):]
    return cur


def _last_write_event(output: str):
    """Return the content of the last Python write event (latest full state)."""
    last = None
    for event in _tool_events(output):
        part = event.get("part", {})
        if part.get("tool") != "write":
            continue
        inp = part.get("state", {}).get("input", {})
        fp = inp.get("filePath", "") or inp.get("file_path", "")
        content = inp.get("content", "")
        if fp.endswith(".py") and content:
            last = content
    return last


def _on_disk_final(run_id: str):
    """Return the final analysis.py from disk if present (authoritative)."""
    import glob as _glob
    cands = [
        os.path.expanduser(f"~/axum-workspace/{run_id}/analysis.py"),
        os.path.expanduser(f"~/axum-workspace/{run_id}/work/analysis.py"),
    ]
    cands += sorted(_glob.glob(os.path.expanduser(f"~/axum-workspace/{run_id}/**/analysis.py"), recursive=True))
    best = None
    for p in cands:
        if os.path.isfile(p):
            size = os.path.getsize(p)
            if best is None or size > len(best):
                with open(p, "rb") as f:
                    best = f.read().decode("utf-8", errors="replace")
    return best


def _recover_run(store: Store, run_id: str, dry_run: bool = False):
    row = store.conn.execute(
        "SELECT raw_output FROM cli_transcripts WHERE run_id=? ORDER BY timestamp DESC LIMIT 1",
        (run_id,),
    ).fetchone()
    if not row:
        return None, "no transcript"
    raw = row["raw_output"]

    # Authoritative source: on-disk final file if it still exists.
    code = _on_disk_final(run_id)
    src = "disk"
    if not code:
        if not raw or not raw.lstrip().startswith("{"):
            return None, "transcript not JSONL and no disk file"
        code, msg = reconstruct_analysis_py(raw)
        src = "transcript"
        if not code:
            # Fallback: the last write event is the latest known full state.
            last_write = _last_write_event(raw)
            if last_write:
                code, src = last_write, "transcript(last-write)"
            else:
                return None, f"reconstruct failed: {msg}"

    stored_max = store.conn.execute(
        "SELECT MAX(LENGTH(code_snippet)) FROM code_executions WHERE run_id=?", (run_id,)
    ).fetchone()[0] or 0
    new_max = len(code)

    # Healthy runs (stored code >= reconstructed) are left alone.
    if stored_max >= new_max - 200:
        return None, f"ok (stored {stored_max} >= {src} {new_max}), no change"

    if dry_run:
        return code, f"would replace stored {stored_max} chars with {src} {new_max} chars ({code.count(chr(10))+1} lines)"

    # Delete garbage execs + their moves, then re-insert recovered code.
    with store._write_lock:
        exec_ids = [r["execution_id"] for r in store.conn.execute(
            "SELECT execution_id FROM code_executions WHERE run_id=?", (run_id,)
        ).fetchall()]
        if exec_ids:
            ph = ",".join("?" * len(exec_ids))
            store.conn.execute(f"DELETE FROM moves WHERE source_execution_id IN ({ph})", exec_ids)
        store.conn.execute("DELETE FROM moves WHERE run_id=?", (run_id,))
        store.conn.execute("DELETE FROM code_executions WHERE run_id=?", (run_id,))
        store._safe_commit()

    seen_moves = set()
    exec_id = store.insert_code_execution(
        run_id=run_id, code_snippet=code, daemon_id="cli",
        sequence_index=0, execution_status="success",
        stdout="", stderr="", execution_time_ms=0,
    )
    for mc in extract_moves_static(code):
        if mc not in seen_moves:
            seen_moves.add(mc)
            store.insert_move(run_id=run_id, move_category=mc,
                daemon_id="cli", source_execution_id=exec_id,
                extraction_method="static", daemon_sequence_index=0)
    return code, f"inserted full file ({new_max} chars), {len(seen_moves)} unique moves"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join("data", "axum_research.db"))
    ap.add_argument("--run-id", help="recover a single run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    store = Store(args.db)

    if args.run_id:
        run_ids = [args.run_id]
    else:
        rows = store.conn.execute("""SELECT DISTINCT run_id FROM runs
                                     WHERE status='completed' AND harness!='axum'
                                     ORDER BY run_id""").fetchall()
        run_ids = [r["run_id"] for r in rows]

    for rid in run_ids:
        code, msg = _recover_run(store, rid, dry_run=args.dry_run)
        status = f"OK ({len(code)} chars)" if code else "SKIP"
        print(f"{rid:16s} {status:26s} {msg}")


if __name__ == "__main__":
    main()
