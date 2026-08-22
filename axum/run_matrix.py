"""
Run matrix for the full experiment.

Generates and tracks all ~255 run cells across three arms:
  Arm A: Axum, Gemma 4 31B, daemon-configuration sweep (18 runs)
  Arm B: Gemma 4 31B across baseline harnesses (45 runs)
  Arm C: MiniMax M3 across baseline harnesses (60 runs)
"""
import csv
import os
import json

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict


@dataclass
class RunCell:
    """One cell in the run matrix."""
    run_id: str
    arm: str                  # 'A' | 'B' | 'C'
    harness: str              # 'axum' | 'claude_code' | 'codex' | 'opencode' | 'pi'
    model_tag: str            # 'gemma4:31b-cloud' | 'minimax-m3:cloud'
    dataset_id: str           # 'sleep' | 'mtcars' | 'ames_housing'
    repeat_index: int
    daemon_config_type: str   # 'fixed' | 'auto' | ''
    concurrency_cap: int      # axum only
    total_daemon_target: int  # axum only, daemons per wave (0 = Kratos decides)
    status: str = 'pending'   # 'pending' | 'running' | 'completed' | 'failed'


# Dataset Definitions

# Map from our short dataset_id to the benchmark DB's dataset_id.
# The benchmark DB (data/explorebench.db) uses full canonical names.
# This mapping ensures scoring queries find the right population rows.
DATASET_BENCHMARK_ID = {
    "framingham": "framingham_heart_study_teaching_subset",
    "mtcars": "mtcars",
    "ames_housing": "ames_housing",
}

DATASETS = {
    "framingham": {
        "name": "framingham_heart_study",
        "description": "Framingham Heart Study — Longitudinal cardiovascular risk factor data. Floor of complexity.",
        "goal": "Analyze this health dataset to identify key risk factors for a binary "
                "health outcome. Build a logistic regression model, check assumptions, "
                "and evaluate predictive performance. Report odds ratios and model diagnostics.",
        "csv_dir": os.path.join(REPO_ROOT, "data", "datasets", "framingham_anon"),
    },
    "mtcars": {
        "name": "compact_vehicleSpecifications",
        "description": "mtcars — 32 cars, 11 attributes. Mid-range complexity.",
        "goal": "Analyze what factors most strongly predict fuel efficiency "
                "in this vehicle dataset. Build a regression model, check assumptions, "
                "and identify the key predictors. Report both the model and its diagnostics.",
        "csv_dir": os.path.join(REPO_ROOT, "data", "datasets", "mtcars_anon"),
    },
    "ames_housing": {
        "name": "residential_property_sales",
        "description": "Ames Housing — 2,930 sales, 79 predictors. Ceiling complexity.",
        "goal": "Build a predictive model for residential sale prices. Handle missing "
                "values, encode categoricals, check for multicollinearity, and evaluate "
                "model performance with cross-validation. Report feature importance.",
        "csv_dir": os.path.join(REPO_ROOT, "data", "datasets", "ames_housing_anon"),
    },
}


# Arm A: Axum daemon-configuration sweep

ARM_A_CONFIGS = [
    {"config": 1, "concurrency_cap": 2, "total_daemon_target": 1,
     "type": "fixed", "notes": "1 daemon per wave — the absolute baseline"},
    {"config": 2, "concurrency_cap": 2, "total_daemon_target": 2,
     "type": "fixed", "notes": "2 daemons per wave — minimal concurrency"},
    {"config": 3, "concurrency_cap": 2, "total_daemon_target": 3,
     "type": "fixed", "notes": "3 daemons per wave — small team"},
    {"config": 4, "concurrency_cap": 2, "total_daemon_target": 4,
     "type": "fixed", "notes": "4 daemons per wave — moderate breadth"},
    {"config": 5, "concurrency_cap": 2, "total_daemon_target": 5,
     "type": "fixed", "notes": "5 daemons per wave — standard batch"},
    {"config": 6, "concurrency_cap": 2, "total_daemon_target": 10,
     "type": "fixed", "notes": "10 daemons per wave — large batch, coverage at moderate scale"},
    {"config": 7, "concurrency_cap": 2, "total_daemon_target": 15,
     "type": "fixed", "notes": "15 daemons per wave — approaching diminishing returns"},
    {"config": 8, "concurrency_cap": 2, "total_daemon_target": 20,
     "type": "fixed", "notes": "20 daemons per wave — stress-test coverage scaling"},
    {"config": 9, "concurrency_cap": 2, "total_daemon_target": 0,
     "type": "auto", "notes": "Organic behavior — Kratos decides, no auto-padding"},
]

# Arm B & C: Baseline harnesses

BASELINE_HARNESSES = ["claude_code", "codex", "opencode", "pi"]
REPEATS_PER_CELL = 5  # can trim Arm C to 3 if budget tight


def generate_arm_a(
    datasets: Optional[List[str]] = None,
    config: Optional[Dict] = None,
    repeats: int = REPEATS_PER_CELL,
) -> List[RunCell]:
    """Generate Arm A cells: Axum × 3 datasets × 9 configs × 5 repeats = 135 runs."""
    ds_list = datasets or list(DATASETS.keys())
    cells = []
    for ds in ds_list:
        for cfg in ARM_A_CONFIGS:
            for r in range(repeats):
                cells.append(RunCell(
                    run_id=f"A_{ds[:3]}_c{cfg['config']}_r{r}",
                    arm="A",
                    harness="axum",
                    model_tag=config.get("model_tag", "gemma4:31b-cloud") if config else "gemma4:31b-cloud",
                    dataset_id=ds,
                    repeat_index=r,
                    daemon_config_type=cfg["type"],
                    concurrency_cap=cfg["concurrency_cap"],
                    total_daemon_target=cfg["total_daemon_target"],
                ))
    return cells


def generate_arm_b(
    datasets: Optional[List[str]] = None,
    repeats: int = REPEATS_PER_CELL,
    config: Optional[Dict] = None,
) -> List[RunCell]:
    """Generate Arm B cells: 4 harnesses × 3 datasets × 5 repeats = 60 runs."""
    ds_list = datasets or list(DATASETS.keys())
    cells = []
    for ds in ds_list:
        for harness in BASELINE_HARNESSES:
            for r in range(repeats):
                cells.append(RunCell(
                    run_id=f"B_{ds[:3]}_{harness[:3]}_r{r}",
                    arm="B",
                    harness=harness,
                    model_tag=config.get("model_tag", "gemma4:31b-cloud") if config else "gemma4:31b-cloud",
                    dataset_id=ds,
                    repeat_index=r,
                    daemon_config_type="",
                    concurrency_cap=0,
                    total_daemon_target=0,
                ))
    return cells


def generate_arm_c(
    datasets: Optional[List[str]] = None,
    repeats: int = REPEATS_PER_CELL,
    config: Optional[Dict] = None,
) -> List[RunCell]:
    """Generate Arm C cells: 4 harnesses × 3 datasets × 5 repeats = 60 runs."""
    ds_list = datasets or list(DATASETS.keys())
    cells = []
    for ds in ds_list:
        for harness in BASELINE_HARNESSES:
            for r in range(repeats):
                cells.append(RunCell(
                    run_id=f"C_{ds[:3]}_{harness[:3]}_r{r}",
                    arm="C",
                    harness=harness,
                    model_tag=config.get("model_tag", "minimax-m3:cloud") if config else "minimax-m3:cloud",
                    dataset_id=ds,
                    repeat_index=r,
                    daemon_config_type="",
                    concurrency_cap=0,
                    total_daemon_target=0,
                ))
    return cells


def generate_full_matrix(
    arm_c_repeats: int = REPEATS_PER_CELL,
    config: Optional[Dict] = None,
) -> List[RunCell]:
    """Generate the full ~255-run matrix in execution order.

    Order:
      Phase 1: n=1 Axum + gemma4 baselines. The minimum publishable result.
        n=1 Axum (3 datasets × 5 repeats = 15 runs) interleaved with
        gemma4 baselines (4 harnesses × 3 datasets × 5 repeats = 60 runs).
        When this phase finishes we have Axum-vs-baselines at the same
        model, enough to report RQ1.
      Phase 2: n=2-5 Axum (4 configs × 3 datasets × 5 repeats = 60 runs).
        No baselines here; they ran in Phase 1.
      Phase 3: MiniMax M3 baselines (4 harnesses × 3 datasets × 5 repeats = 60 runs).
        The stronger-model ceiling reference.
      Phase 4: n=10-20 + auto Axum (4 configs × 3 datasets × 5 repeats = 60 runs).
        Stress-test coverage scaling at large daemon counts.
    """
    cells = []

    # Phase 1: n=1 Axum + gemma4 baselines (minimum viable research)
    # n=1 Axum: 3 datasets × 5 repeats = 15 runs
    cfg1 = ARM_A_CONFIGS[0]  # config 1: total_daemon_target=1
    for ds in DATASETS:
        for r in range(REPEATS_PER_CELL):
            cells.append(RunCell(
                run_id=f"A_{ds[:3]}_c{cfg1['config']}_r{r}",
                arm="A", harness="axum",
                model_tag="gemma4:31b-cloud",
                dataset_id=ds, repeat_index=r,
                daemon_config_type=cfg1["type"],
                concurrency_cap=cfg1["concurrency_cap"],
                total_daemon_target=cfg1["total_daemon_target"],
            ))
    # gemma4 baselines: 4 harnesses × 3 datasets × 5 repeats = 60 runs
    cells += generate_arm_b(config=config or {"model_tag": "gemma4:31b-cloud"})

    # Phase 2: n=2-5 Axum (configs 2-5, no baselines)
    for cfg in ARM_A_CONFIGS[1:5]:
        for ds in DATASETS:
            for r in range(REPEATS_PER_CELL):
                cells.append(RunCell(
                    run_id=f"A_{ds[:3]}_c{cfg['config']}_r{r}",
                    arm="A", harness="axum",
                    model_tag="gemma4:31b-cloud",
                    dataset_id=ds, repeat_index=r,
                    daemon_config_type=cfg["type"],
                    concurrency_cap=cfg["concurrency_cap"],
                    total_daemon_target=cfg["total_daemon_target"],
                ))

    # Phase 3: MiniMax M3 baselines (Arm C)
    cells += generate_arm_c(repeats=arm_c_repeats, config=config or {"model_tag": "minimax-m3:cloud"})

    # Phase 4: n=10-20 + auto Axum (configs 6-9)
    for cfg in ARM_A_CONFIGS[5:]:
        for ds in DATASETS:
            for r in range(REPEATS_PER_CELL):
                cells.append(RunCell(
                    run_id=f"A_{ds[:3]}_c{cfg['config']}_r{r}",
                    arm="A", harness="axum",
                    model_tag="gemma4:31b-cloud",
                    dataset_id=ds, repeat_index=r,
                    daemon_config_type=cfg["type"],
                    concurrency_cap=cfg["concurrency_cap"],
                    total_daemon_target=cfg["total_daemon_target"],
                ))

    return cells


def export_matrix_csv(cells: List[RunCell], path: str):
    """Write the run matrix to a CSV file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(cells[0]).keys()))
        writer.writeheader()
        for cell in cells:
            writer.writerow(asdict(cell))




def get_pending_runs(cells: List[RunCell]) -> List[RunCell]:
    """Return only pending runs."""
    return [c for c in cells if c.status == "pending"]


def get_completed_run_ids(db_path: str) -> set:
    """Query the database for run IDs that have already completed.

    This enables resuming: we skip cells whose run_id is already in the DB
    with status='completed'. Run IDs in the matrix are deterministic
    (e.g. 'A_fra_c2', 'B_mtc_cod_r3') so we can match them exactly.
    """
    if not os.path.exists(db_path):
        return set()
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT run_id, model_tag, harness, dataset_id, repeat_index, "
            "daemon_config_type, total_daemon_target, status FROM runs"
        ).fetchall()
        completed = set()
        for row in rows:
            run_id, model_tag, harness, dataset_id, repeat_idx, daemon_cfg, daemon_target, status = row
            if status != "completed":
                continue
            # Reconstruct the deterministic run_id the same way generate_* does
            ds_prefix = dataset_id[:3]
            if harness == "axum":
                # Arm A: A_<ds>_c<config>_r<repeat>
                # We need to map daemon_target back to config number
                target_to_config = {0: 9, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 10: 6, 15: 7, 20: 8}
                cfg_num = target_to_config.get(daemon_target, 9)
                rid = f"A_{ds_prefix}_c{cfg_num}_r{repeat_idx}"
            else:
                # Arm B (gemma) or C (minimax). Derive the arm from THIS run's
                # own model_tag (not an arbitrary subquery row, which could be a
                # different model on the same harness/dataset/repeat cell).
                if "gemma" in (model_tag or ""):
                    arm = "B"
                elif "minimax" in (model_tag or ""):
                    arm = "C"
                else:
                    arm = "B"  # default
                h_prefix = harness[:3]
                rid = f"{arm}_{ds_prefix}_{h_prefix}_r{repeat_idx}"
            completed.add(rid)
        return completed
    except Exception:
        return set()
    finally:
        conn.close()


def get_run_status_from_db(db_path: str) -> Dict[str, Dict]:
    """Get detailed status of all runs in the database.

    Returns dict mapping run identifiers to status info:
      {"A_fra_c2": {"status": "completed", "run_id": "run_abc123", "tokens": 5000}, ...}
    """
    if not os.path.exists(db_path):
        return {}
    import sqlite3
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT run_id, harness, model_tag, dataset_id, repeat_index, "
            "daemon_config_type, total_daemon_target, status, "
            "total_input_tokens, total_output_tokens, total_cost_usd "
            "FROM runs"
        ).fetchall()
        result = {}
        target_to_config = {0: 9, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 10: 6, 15: 7, 20: 8}
        for row in rows:
            d = dict(row)
            ds_prefix = d["dataset_id"][:3]
            if d["harness"] == "axum":
                cfg_num = target_to_config.get(d["total_daemon_target"], 9)
                rid = f"A_{ds_prefix}_c{cfg_num}_r{d['repeat_index']}"
            else:
                if "gemma" in (d["model_tag"] or ""):
                    arm = "B"
                elif "minimax" in (d["model_tag"] or ""):
                    arm = "C"
                else:
                    arm = "B"
                h_prefix = d["harness"][:3]
                rid = f"{arm}_{ds_prefix}_{h_prefix}_r{d["repeat_index"]}"
            result[rid] = d
        return result
    except Exception:
        return {}
    finally:
        conn.close()


def cleanup_incomplete_runs(db_path: str) -> int:
    """Clean up incomplete runs and orphaned data on resume.

    Deletes all child data (agent_calls, moves, code_executions, etc.)
    for runs with status != 'completed', then deletes the run rows themselves.
    Also cleans orphaned child rows with no matching run_id in runs.
    Returns the number of incomplete run rows removed.
    """
    if not os.path.exists(db_path):
        return 0
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        # 1) Find incomplete run_ids
        incomplete = conn.execute(
            "SELECT run_id FROM runs WHERE status != 'completed'"
        ).fetchall()
        incomplete_ids = [r[0] for r in incomplete]

        if incomplete_ids:
            placeholders = ",".join("?" * len(incomplete_ids))
            child_tables = [
                "agent_calls", "context_compactions", "code_executions",
                "moves", "daemon_lifecycle", "network_events", "cli_transcripts",
            ]
            for table in child_tables:
                conn.execute(
                    f"DELETE FROM {table} WHERE run_id IN ({placeholders})",
                    incomplete_ids,
                )
            conn.execute(
                f"DELETE FROM runs WHERE run_id IN ({placeholders})",
                incomplete_ids,
            )

        # 2) Clean orphaned child rows (no matching run_id in runs)
        child_tables = [
            "agent_calls", "context_compactions", "code_executions",
            "moves", "daemon_lifecycle", "network_events", "cli_transcripts",
        ]
        for table in child_tables:
            conn.execute(
                f"DELETE FROM {table} WHERE run_id IS NOT NULL "
                f"AND run_id NOT IN (SELECT run_id FROM runs)"
            )

        conn.commit()
        return len(incomplete_ids)
    except Exception as e:
        conn.rollback()
        print(f"  WARNING: cleanup_incomplete_runs failed: {e}")
        return 0
    finally:
        conn.close()


def get_pending_runs_with_resume(cells: List[RunCell], db_path: str) -> List[RunCell]:
    """Return cells that haven't been completed yet.

    On resume, automatically cleans up incomplete/orphaned runs first,
    then returns only cells whose run_id is not yet completed.
    """
    cleanup_incomplete_runs(db_path)
    completed = get_completed_run_ids(db_path)
    pending = []
    for c in cells:
        if c.run_id in completed:
            c.status = "completed"
        else:
            c.status = "pending"
            pending.append(c)
    return pending


def print_resume_report(db_path: str):
    """Print a detailed report of what's been run and what remains."""
    from_run_matrix = generate_full_matrix()
    db_status = get_run_status_from_db(db_path)

    completed = 0
    failed = 0
    running = 0
    pending = 0

    print("=" * 80)
    print("RUN MATRIX RESUME REPORT")
    print("=" * 80)
    print(f"{'Cell ID':<25} {'Arm':<4} {'Harness':<14} {'Model':<18} {'Dataset':<14} {'Status':<12}")
    print("-" * 80)

    for cell in from_run_matrix:
        db_entry = db_status.get(cell.run_id)
        if db_entry:
            status = db_entry["status"]
        else:
            status = "pending"

        if status == "completed":
            completed += 1
        elif status == "failed":
            failed += 1
        elif status == "running":
            running += 1
        else:
            pending += 1

        print(f"{cell.run_id:<25} {cell.arm:<4} {cell.harness:<14} {cell.model_tag:<18} {cell.dataset_id:<14} {status:<12}")

    print("-" * 80)
    print(f"Total: {len(from_run_matrix)} | Completed: {completed} | Failed: {failed} | Running: {running} | Pending: {pending}")
    print()

    # Print by arm
    for arm in ["A", "B", "C"]:
        arm_cells = [c for c in from_run_matrix if c.arm == arm]
        arm_done = sum(1 for c in arm_cells if db_status.get(c.run_id, {}).get("status") == "completed")
        print(f"  Arm {arm}: {arm_done}/{len(arm_cells)} completed")

    # Print by harness
    print()
    for h in ["axum", "claude_code", "codex", "opencode", "pi"]:
        h_cells = [c for c in from_run_matrix if c.harness == h]
        h_done = sum(1 for c in h_cells if db_status.get(c.run_id, {}).get("status") == "completed")
        if h_cells:
            print(f"  {h}: {h_done}/{len(h_cells)} completed")


def get_summary(cells: List[RunCell]) -> Dict:
    """Return a summary of the run matrix."""
    return {
        "total": len(cells),
        "pending": len([c for c in cells if c.status == "pending"]),
        "completed": len([c for c in cells if c.status == "completed"]),
        "failed": len([c for c in cells if c.status == "failed"]),
        "by_arm": {
            "A": len([c for c in cells if c.arm == "A"]),
            "B": len([c for c in cells if c.arm == "B"]),
            "C": len([c for c in cells if c.arm == "C"]),
        },
        "by_harness": {
            h: len([c for c in cells if c.harness == h])
            for h in set(c.harness for c in cells)
        },
        "by_dataset": {
            d: len([c for c in cells if c.dataset_id == d])
            for d in set(c.dataset_id for c in cells)
        },
    }


if __name__ == "__main__":
    cells = generate_full_matrix()
    print(f"Generated {len(cells)} run cells")
    summary = get_summary(cells)
    print(json.dumps(summary, indent=2))
    out = os.path.join(REPO_ROOT, "results", "run_matrix.csv")
    export_matrix_csv(cells, out)
    print(f"Exported to {out}")
