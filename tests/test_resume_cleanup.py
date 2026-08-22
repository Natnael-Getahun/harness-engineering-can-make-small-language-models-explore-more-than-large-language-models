#!/usr/bin/env python3
"""Test that resume cleanup correctly removes incomplete runs and orphaned data."""
import os
import sys
import sqlite3
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from axum.run_matrix import (
    generate_full_matrix, get_pending_runs_with_resume,
    cleanup_incomplete_runs, get_completed_run_ids,
)

DB_PATH = os.path.join(tempfile.mkdtemp(), "test_resume.db")

def count(conn, table, where=""):
    q = f"SELECT COUNT(*) FROM {table}"
    if where:
        q += f" WHERE {where}"
    return conn.execute(q).fetchone()[0]


def setup():
    """Create a fresh DB with schema and some test data."""
    from axum.db.store import Store
    store = Store(DB_PATH)
    conn = sqlite3.connect(DB_PATH)

    # Insert 3 completed runs (matching matrix cells A_fra_c1_r0, r1, r2)
    for r in range(3):
        run_id = f"test_completed_r{r}"
        conn.execute(
            "INSERT INTO runs (run_id, harness, model_tag, dataset_id, "
            "repeat_index, daemon_config_type, total_daemon_target, status) "
            "VALUES (?, 'axum', 'gemma4:31b-cloud', 'framingham', ?, 'fixed', 1, 'completed')",
            (run_id, r),
        )
        # Give each some child data
        conn.execute(
            "INSERT INTO moves (move_id, run_id, move_category, timestamp) "
            "VALUES (?, ?, 'eda/data_preview', '2026-01-01T00:00:00')",
            (f"move_{r}", run_id),
        )
        conn.execute(
            "INSERT INTO agent_calls (call_id, run_id, agent_role, sequence_index, timestamp) "
            "VALUES (?, ?, 'kratos', 1, '2026-01-01T00:00:00')",
            (f"call_{r}", run_id),
        )

    # Insert 2 incomplete runs (status='running', crashed)
    for r in range(2):
        run_id = f"test_incomplete_r{r}"
        conn.execute(
            "INSERT INTO runs (run_id, harness, model_tag, dataset_id, "
            "repeat_index, daemon_config_type, total_daemon_target, status) "
            "VALUES (?, 'axum', 'gemma4:31b-cloud', 'framingham', ?, 'fixed', 1, 'running')",
            (run_id, r),
        )
        # Give them child data that should be cleaned
        conn.execute(
            "INSERT INTO moves (move_id, run_id, move_category, timestamp) "
            "VALUES (?, ?, 'eda/data_preview', '2026-01-01T00:00:00')",
            (f"move_inc_{r}", run_id),
        )
        conn.execute(
            "INSERT INTO agent_calls (call_id, run_id, agent_role, sequence_index, timestamp) "
            "VALUES (?, ?, 'daemon', 1, '2026-01-01T00:00:00')",
            (f"call_inc_{r}", run_id),
        )
        conn.execute(
            "INSERT INTO code_executions (execution_id, run_id, code_snippet, timestamp) "
            "VALUES (?, ?, 'print(1)', '2026-01-01T00:00:00')",
            (f"exec_inc_{r}", run_id),
        )

    # Insert orphaned child data (no matching run_id)
    conn.execute(
        "INSERT INTO moves (move_id, run_id, move_category, timestamp) "
        "VALUES ('orphan_move', 'orphan_run_id', 'eda/data_preview', '2026-01-01T00:00:00')"
    )
    conn.execute(
        "INSERT INTO agent_calls (call_id, run_id, agent_role, sequence_index, timestamp) "
        "VALUES ('orphan_call', 'orphan_run_id', 'kratos', 1, '2026-01-01T00:00:00')"
    )

    conn.commit()
    return conn


def test_cleanup():
    conn = setup()

    print("=== BEFORE CLEANUP ===")
    print(f"  runs:              {count(conn, 'runs')}")
    print(f"  moves:             {count(conn, 'moves')}")
    print(f"  agent_calls:       {count(conn, 'agent_calls')}")
    print(f"  code_executions:   {count(conn, 'code_executions')}")
    orphan_where = "run_id='orphan_run_id'"
    completed_where = "status='completed'"
    running_where = "status='running'"
    print(f"  moves (orphaned):  {count(conn, 'moves', orphan_where)}")
    print(f"  runs (completed):  {count(conn, 'runs', completed_where)}")
    print(f"  runs (running):    {count(conn, 'runs', running_where)}")

    # Run cleanup
    removed = cleanup_incomplete_runs(DB_PATH)
    print(f"\n=== CLEANUP removed {removed} incomplete runs ===")

    print(f"\n=== AFTER CLEANUP ===")
    print(f"  runs:              {count(conn, 'runs')}")
    print(f"  moves:             {count(conn, 'moves')}")
    print(f"  agent_calls:       {count(conn, 'agent_calls')}")
    print(f"  code_executions:   {count(conn, 'code_executions')}")
    print(f"  moves (orphaned):  {count(conn, 'moves', orphan_where)}")
    print(f"  runs (completed):  {count(conn, 'runs', completed_where)}")
    print(f"  runs (running):    {count(conn, 'runs', running_where)}")

    # Assertions
    assert count(conn, 'runs') == 3, f"Expected 3 runs, got {count(conn, 'runs')}"
    assert count(conn, 'runs', running_where) == 0, "Should be no running runs"
    assert count(conn, 'moves') == 3, f"Expected 3 moves (3 completed only), got {count(conn, 'moves')}"
    assert count(conn, 'agent_calls') == 3, f"Expected 3 agent_calls, got {count(conn, 'agent_calls')}"
    assert count(conn, 'code_executions') == 0, f"Expected 0 code_executions, got {count(conn, 'code_executions')}"
    assert count(conn, 'moves', orphan_where) == 0, "Orphaned moves should be cleaned"

    print("\n=== ALL ASSERTIONS PASSED ===")
    conn.close()


def test_resume_integration():
    """Test that get_pending_runs_with_resume cleans up and returns correct pending list."""
    global DB_PATH
    DB_PATH = os.path.join(tempfile.mkdtemp(), "test_resume2.db")
    conn = setup()

    # Before resume: 5 runs (3 completed + 2 running)
    assert count(conn, 'runs') == 5
    conn.close()

    cells = generate_full_matrix()
    pending = get_pending_runs_with_resume(cells, DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    print(f"\n=== RESUME INTEGRATION ===")
    print(f"  Total matrix cells: {len(cells)}")
    print(f"  Pending after resume: {len(pending)}")
    print(f"  Runs in DB: {count(conn, 'runs')}")
    print(f"  Moves in DB: {count(conn, 'moves')}")

    # 3 completed runs should be recognized, 2 incomplete cleaned, pending = 252
    assert len(pending) == 252, f"Expected 252 pending, got {len(pending)}"
    assert count(conn, 'runs') == 3, f"Expected 3 completed runs, got {count(conn, 'runs')}"
    assert count(conn, 'moves') == 3, f"Expected 3 moves (completed only), got {count(conn, 'moves')}"

    print("\n=== INTEGRATION TEST PASSED ===")
    conn.close()


if __name__ == "__main__":
    test_cleanup()
    test_resume_integration()
    print("\nAll tests passed!")
