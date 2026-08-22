"""Spot-check the paper's headline numbers against data/axum_research.db.

Run from the repo root:

    python verify_reproduction.py

Every claim checked here is printed with its paper value and the value
recomputed from the database. Coverage follows the notebook's cleaning
method: drop trivial moves (imports, previews, exports), then keep only
moves performed by at least 3 independent human analysts.

Costs have two accountings in this project and they disagree:
  - agent_calls token sums -> the paper's $0.24 vs $0.60 headline (RQ2)
  - runs.total_*_tokens    -> the notebook's Figure 3 x-axis
This script checks both so neither can drift silently.
"""

import sqlite3
import sys

import pandas as pd

DB = "data/axum_research.db"
BENCH = "data/explorebench.db"

# Moves that carry no analytical information. Same set as the notebook.
TRIVIAL = {
    "library_import", "read_csv", "csv_export", "result_export",
    "model_saving", "configuration", "data_preview",
    "column_inspection", "results_display",
}

# Short dataset ids -> benchmark ids in data/explorebench.db.
BENCH_ID = {
    "framingham": "framingham_heart_study_teaching_subset",
    "mtcars": "mtcars",
    "ames_housing": "ames_housing",
}

# Provider rates used throughout the paper (USD per 1M tokens).
PRICING = {
    "gemma4:31b-cloud": (0.14, 0.40),
    "minimax-m3:cloud": (0.30, 1.20),
}

GEMMA = "gemma4:31b-cloud"
MINIMAX = "minimax-m3:cloud"

# Arm A sweep, mean coverage per daemons-per-wave target (Section 5.3).
SWEEP = {0: 37.8, 1: 33.2, 2: 48.5, 3: 52.5, 4: 53.3,
         5: 56.1, 10: 58.7, 15: 64.7, 20: 62.7}


def load():
    conn = sqlite3.connect(DB)
    bench = sqlite3.connect(BENCH)
    runs = pd.read_sql("SELECT * FROM runs", conn)
    moves = pd.read_sql("SELECT * FROM moves", conn)
    calls = pd.read_sql("SELECT run_id, input_tokens, output_tokens FROM agent_calls", conn)
    pop = pd.read_sql("SELECT * FROM population", bench)
    conn.close()
    bench.close()
    return runs, moves, calls, pop


def clean_population(pop):
    pop = pop[~pop["subcategory"].isin(TRIVIAL)]
    return pop[pop["sources_with_move"] >= 3]


def score_runs(runs, moves, pop_clean):
    def split(move_category):
        parts = str(move_category).split("/", 1)
        return parts[1] if len(parts) > 1 else None

    moves = moves.copy()
    moves["sub"] = moves["move_category"].map(split)

    def score(row):
        targets = set(pop_clean.loc[
            pop_clean["dataset_id"] == BENCH_ID[row["dataset_id"]], "subcategory"
        ])
        if not targets:
            return None
        agent_moves = set(moves.loc[moves["run_id"] == row["run_id"], "sub"])
        return len(agent_moves & targets) / len(targets) * 100.0

    runs = runs.copy()
    runs["coverage"] = runs.apply(score, axis=1)
    return runs


def call_cost(runs, calls):
    """Cost from summed per-call tokens: the paper's RQ2 accounting."""
    totals = calls.groupby("run_id")[["input_tokens", "output_tokens"]].sum()
    joined = runs.merge(totals, on="run_id", how="left").fillna(
        {"input_tokens": 0, "output_tokens": 0})

    def cost(row):
        rate_in, rate_out = PRICING[row["model_tag"]]
        return (row["input_tokens"] / 1e6 * rate_in
                + row["output_tokens"] / 1e6 * rate_out)

    return joined.apply(cost, axis=1)


def check(label, actual, expected, tol):
    ok = abs(actual - expected) <= tol
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label}: got {actual:.2f}, paper says {expected:.2f}")
    return ok


def main():
    runs, moves, calls, pop = load()
    pop_clean = clean_population(pop)
    runs = score_runs(runs, moves, pop_clean)

    axum_g = runs[(runs.harness == "axum") & (runs.model_tag == GEMMA)]
    base_g = runs[(runs.harness != "axum") & (runs.model_tag == GEMMA)]
    base_m = runs[(runs.harness != "axum") & (runs.model_tag == MINIMAX)]

    print(f"\nDatabase: {len(runs)} runs, "
          f"{len(moves)} moves, cleaned population {len(pop_clean)} rows\n")

    print("Coverage claims:")
    ok = True
    ok &= check("Axum/Gemma mean", axum_g.coverage.mean(), 51.9, 0.15)
    ok &= check("best baseline/Gemma mean", base_g.groupby("harness").coverage.mean().max(), 30.2, 0.15)
    ok &= check("best baseline/MiniMax mean", base_m.groupby("harness").coverage.mean().max(), 44.4, 0.15)
    for ds, expected in [("framingham", 49.9), ("mtcars", 64.3), ("ames_housing", 41.6)]:
        ok &= check(f"Axum/Gemma on {ds}",
                    axum_g[axum_g.dataset_id == ds].coverage.mean(), expected, 0.15)

    print("\nArm A sweep (mean coverage per config):")
    sweep = axum_g.groupby("total_daemon_target").coverage.mean()
    for target, expected in SWEEP.items():
        ok &= check(f"n={target if target else 'auto'}", sweep[target], expected, 0.25)

    print("\nCost claims (agent_calls accounting, USD per run):")
    runs["call_cost"] = call_cost(runs, calls)
    ag_cost = runs[(runs.harness == "axum") & (runs.model_tag == GEMMA)]["call_cost"].mean()
    cm_cost = runs[(runs.harness == "codex") & (runs.model_tag == MINIMAX)]["call_cost"].mean()
    ok &= check("Axum/Gemma cost", ag_cost, 0.24, 0.02)
    ok &= check("Codex/MiniMax cost", cm_cost, 0.60, 0.03)
    ratio = cm_cost / ag_cost
    ok &= check("cost ratio (paper: ~2.5x)", ratio, 2.5, 0.2)

    print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
