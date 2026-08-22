#!/usr/bin/env python3
"""
Axum research build, main entry point.

A standalone Python port of Axum, stripped to what the empirical study
in "Harness Engineering Can Make Small Language Models Explore More than
Large Language Models" needs.

Usage:
    # Run a single analysis with Axum
    python main.py --harness axum --dataset framingham --goal "Analyze risk factors for heart disease"

    # Run the full matrix
    python main.py --full-matrix

    # List available runs
    python main.py --list-runs

    # Show run matrix summary
    python main.py --summary
"""
import argparse
import json
import os
import sys
import hashlib
import time
from typing import Dict, List

# Ensure the package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from axum.db.store import Store
from axum.eventlogging.event_log import EventLog
from axum.run_matrix import (
    generate_full_matrix, get_pending_runs, get_summary,
    export_matrix_csv, DATASETS, RunCell,
)
from axum.harness_runners.axum_runner import run_axum
from axum.harness_runners.claude_code_runner import run_claude_code
from axum.harness_runners.codex_runner import run_codex
from axum.harness_runners.opencode_runner import run_opencode
from axum.harness_runners.pi_runner import run_pi
from axum.pricing import compute_cost


def compute_commandments_hash(path: str) -> str:
    """Compute SHA-256 hash of COMMANDMENTS.md for reproducibility."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


DEFAULT_CONFIG = {
    "model_tag": "gemma4:31b-cloud",
    "endpoint": "https://ollama.com",
    "api_key": os.environ.get("OLLAMA_API_KEY", ""),
    "concurrency_cap": 2,  # Ollama API supports 2-3 concurrent; default to 2
    "total_daemon_target": 0,  # 0 = let cell config drive it (axum uses sweep, CLI uses 0)
    "python_timeout": 300,
    "timeout": 1800,  # CLI harness subprocess timeout: 30 min (generous for full analysis)
    "output_dir": os.path.join(REPO_ROOT, "results"),
}

# The API key comes only from the OLLAMA_API_KEY environment variable
# (or from a JSON config file passed via --config). There is no project
# secrets file. See README "Re-running experiments from scratch".
# export OLLAMA_API_KEY=ollama_xxx # in your shell, or:
# python main.py --config my_config.json # with {"api_key": "ollama_xxx"}

RUNNER_MAP = {
    "axum": run_axum,
    "claude_code": run_claude_code,
    "codex": run_codex,
    "opencode": run_opencode,
    "pi": run_pi,
}


def run_single(cell: RunCell, config: Dict, db: Store, log: EventLog) -> Dict:
    """Execute a single run cell."""
    runner_fn = RUNNER_MAP.get(cell.harness)
    if not runner_fn:
        return {"status": "failed", "error": f"Unknown harness: {cell.harness}"}

    # Compute commandments hash
    commandments_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "COMMANDMENTS.md")
    cmd_hash = compute_commandments_hash(commandments_path)

    # Create run in DB
    run_id = db.create_run(
        harness=cell.harness,
        model_tag=cell.model_tag,
        dataset_id=cell.dataset_id,
        repeat_index=cell.repeat_index,
        daemon_config_type=cell.daemon_config_type,
        concurrency_cap=cell.concurrency_cap,
        total_daemon_target=cell.total_daemon_target,
        commandments_version_hash=cmd_hash,
    )

    # Get dataset info
    ds_info = DATASETS.get(cell.dataset_id, {})
    goal = ds_info.get("goal", f"Analyze the {cell.dataset_id} dataset")
    # Use anonymized dataset path if csv_dir is specified
    dataset_path = ds_info.get("csv_dir",
                               os.path.join(REPO_ROOT, "data", "datasets", cell.dataset_id))

    # Merge config with cell-specific settings
    run_config = {**config, "model_tag": cell.model_tag}
    if cell.concurrency_cap:
        run_config["concurrency_cap"] = cell.concurrency_cap
    if cell.total_daemon_target:
        run_config["total_daemon_target"] = cell.total_daemon_target
    
    # Apply global concurrency cap override (from --concurrency-cap CLI arg)
    if config.get("concurrency_cap", 0) > 0 and cell.harness == "axum":
        run_config["concurrency_cap"] = config["concurrency_cap"]

    # Run
    result = runner_fn(
        config=run_config,
        goal=goal,
        dataset_path=dataset_path,
        dataset_id=cell.dataset_id,
        run_id=run_id,
        store=db,
        event_log=log,
    )

    # Compute cost from tokens
    total_in = result.get("total_input_tokens", 0)
    total_out = result.get("total_output_tokens", 0)
    from axum.pricing import compute_cost
    cost = compute_cost(cell.model_tag, total_in, total_out)

    # Update DB
    db.complete_run(
        run_id=run_id,
        status=result.get("status", "failed"),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_cost_usd=cost,
    )

    # Score extraction against the explorebench.db population
    try:
        from axum.extraction.scoring import Scorer, AgentMove, AgentTrace
        from axum.run_matrix import DATASET_BENCHMARK_ID
        db_path = os.path.join(REPO_ROOT, "data", "explorebench.db")
        if os.path.exists(db_path):
            scorer = Scorer(db_path)
            # Map our dataset_id to the benchmark DB's dataset_id
            benchmark_dataset_id = DATASET_BENCHMARK_ID.get(cell.dataset_id, cell.dataset_id)
            # Collect unique moves from the run
            unique_moves = db.get_unique_moves_for_run(run_id)
            agent_moves = []
            for mc in unique_moves:
                parts = mc.split("/", 1)
                cat = parts[0]
                sub = parts[1] if len(parts) > 1 else None
                agent_moves.append(AgentMove(
                    category=cat,
                    subcategory=sub,
                    move_label=mc,
                ))
            if agent_moves:
                trace = AgentTrace(
                    agent_name=cell.harness,
                    dataset_id=benchmark_dataset_id,
                    moves=agent_moves,
                )
                try:
                    score = scorer.score_dataset(trace)
                    result["extraction_score"] = {
                        "coverage_score": score.coverage_score,
                        "weighted_score": score.weighted_score,
                        "plot_score": score.plot_score,
                        "agent_matched": score.agent_matched,
                        "total_subcategories": score.total_subcategories,
                    }
                except ValueError as e:
                    result["extraction_score"] = {"error": str(e)}
    except Exception:
        pass  # scoring is best-effort

    return result


def main():
    parser = argparse.ArgumentParser(description="Axum research runner")
    parser.add_argument("--harness", choices=["axum", "claude_code", "codex", "opencode", "pi"],
                        help="Harness to run")
    parser.add_argument("--dataset", choices=["framingham", "mtcars", "ames_housing"],
                        help="Dataset to analyze")
    parser.add_argument("--goal", type=str, help="Analysis goal")
    parser.add_argument("--full-matrix", action="store_true",
                        help="Run the full ~108-run matrix (resumes from where it left off)")
    parser.add_argument("--list-runs", action="store_true",
                        help="List pending runs")
    parser.add_argument("--summary", action="store_true",
                        help="Show run matrix summary")
    parser.add_argument("--resume-report", action="store_true",
                        help="Show what's been run and what remains")
    parser.add_argument("--concurrency-cap", type=int, default=0,
                        help="Override concurrency cap (max daemons running simultaneously within a wave). Default: 2 from configs.")
    parser.add_argument("--config", type=str, default="",
                        help="Path to config JSON file")
    parser.add_argument("--db-path", type=str,
                        default=os.path.join(REPO_ROOT, "results", "axum_research.db"),
                        help="Path to SQLite database")
    parser.add_argument("--log-path", type=str,
                        default=os.path.join(REPO_ROOT, "results", "axum_research.log"),
                        help="Path to log file")

    args = parser.parse_args()

    # Load config
    config = DEFAULT_CONFIG.copy()
    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            config.update(json.load(f))

    # Ensure output dir
    os.makedirs(config["output_dir"], exist_ok=True)

    # Apply concurrency cap override if specified
    if args.concurrency_cap > 0:
        config["concurrency_cap"] = args.concurrency_cap
        print(f"Concurrency cap overridden to {args.concurrency_cap}")

    # Running anything costs API calls; info flags below do not.
    if not (args.summary or args.list_runs or args.resume_report) and not config.get("api_key"):
        sys.exit("OLLAMA_API_KEY is not set. Export it or pass --config with an api_key.\n"
                 "Reproducing figures from the shipped data needs no key at all.")

    # Initialize store and logger
    db = Store(args.db_path)
    log = EventLog(args.log_path)

    try:
        if args.summary:
            cells = generate_full_matrix()
            summary = get_summary(cells)
            print(json.dumps(summary, indent=2))

        elif args.resume_report:
            from axum.run_matrix import print_resume_report
            print_resume_report(args.db_path)

        elif args.list_runs:
            from axum.run_matrix import get_pending_runs_with_resume
            cells = generate_full_matrix()
            pending = get_pending_runs_with_resume(cells, args.db_path)
            print(f"Total cells: {len(cells)}, Pending: {len(pending)}")
            for cell in pending[:30]:
                print(f"  {cell.run_id} | {cell.harness:12s} | {cell.dataset_id:15s} | {cell.model_tag}")
            if len(pending) > 30:
                print(f"  ... and {len(pending) - 30} more")

        elif args.full_matrix:
            from axum.run_matrix import get_pending_runs_with_resume
            cells = generate_full_matrix()
            pending = get_pending_runs_with_resume(cells, args.db_path)
            total = len(cells)
            done = total - len(pending)
            print(f"Matrix: {total} runs total, {done} completed, {len(pending)} pending", flush=True)
            if not pending:
                print("All runs completed!")
            else:
                results = []
                for i, cell in enumerate(pending):
                    daemon_info = f"n={cell.total_daemon_target}" if cell.harness == "axum" else "baseline"
                    print(f"\n[{done+i+1}/{total}] {cell.run_id} | {cell.harness} | {cell.model_tag} | {cell.dataset_id} | {daemon_info} | repeat {cell.repeat_index}", flush=True)
                    try:
                        result = run_single(cell, config, db, log)
                    except Exception as e:
                        result = {"status": "failed", "error": str(e),
                                  "total_input_tokens": 0, "total_output_tokens": 0}
                        print(f"  UNHANDLED ERROR: {e}", flush=True)
                    cell.status = result.get("status", "failed")
                    results.append(result)
                    status = result['status']
                    tokens_in = result.get('total_input_tokens', 0)
                    tokens_out = result.get('total_output_tokens', 0)
                    duration = result.get('duration_s', 0)
                    print(f"  \u2192 {status} | {tokens_in:,} in / {tokens_out:,} out tokens | {duration:.1f}s", flush=True)
                    if result.get('error'):
                        print(f"  Error: {result['error'][:200]}", flush=True)
                    if result.get('extraction_score'):
                        score = result['extraction_score']
                        if 'coverage_score' in score:
                            print(f"  Coverage: {score['coverage_score']:.1f}% ({score.get('agent_matched',0)}/{score.get('total_subcategories',0)} moves)", flush=True)
                completed = sum(1 for r in results if r["status"] == "completed")
                failed_count = len(results) - completed
                if failed_count == 0:
                    print(f"\nDone: all {completed} runs completed successfully.")
                else:
                    print(f"\nDone: {completed} completed, {failed_count} FAILED. Use --resume-report to see details.")

        elif args.harness and args.dataset:
            # Single run
            ds_info = DATASETS.get(args.dataset, {})
            goal = args.goal or ds_info.get("goal", f"Analyze {args.dataset}")

            cell = RunCell(
                run_id=f"single_{args.harness}_{args.dataset}",
                arm="single",
                harness=args.harness,
                model_tag=config["model_tag"],
                dataset_id=args.dataset,
                repeat_index=0,
                daemon_config_type="auto" if args.harness == "axum" else "",
                concurrency_cap=config.get("concurrency_cap", 3),
                total_daemon_target=config.get("total_daemon_target", 4),
            )

            result = run_single(cell, config, db, log)
            print(f"\nResult: {result['status']}")
            if result.get("final_answer"):
                print(f"\nFinal Answer:\n{result['final_answer'][:1000]}")

        else:
            parser.print_help()

    finally:
        log.close()
        db.close()


if __name__ == "__main__":
    main()
