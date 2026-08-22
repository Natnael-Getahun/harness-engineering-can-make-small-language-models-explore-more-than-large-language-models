"""Shared setup for CLI harness runners.

Each CLI harness (Claude Code, Codex, OpenCode) needs:
  - The dataset file accessible in the working directory
  - COMMANDMENTS.md accessible in the working directory
  - A single prompt sent once (the CLI handles its own internal loop)

This module ensures prompt parity: every harness gets the exact same
task text, dataset, and principles. The only difference is the harness.

EXTRACTION STRATEGY (file-based):
  The CLI harness writes/modifies analysis.py in its working directory.
  We poll that file during execution, capturing each snapshot of code.
  When a new snapshot appears, we extract moves and store them, never
  losing previous code (concatenation preserves exploration history).
  After the CLI finishes, we also extract from stdout (CODE_START/END).
"""
import os
import shutil
import time
from typing import List, Tuple, Optional

# Workspace root outside the project. The ollama sandbox can access ~/axum-workspace/.
WORKSPACE_ROOT = os.path.expanduser("~/axum-workspace")

# Analysis code directory. All harnesses write here.
ANALYSIS_CODE_DIR = os.path.join(WORKSPACE_ROOT, "analysis_code")




def get_workspace_dir(working_dir: str) -> str:
    """Return the sandbox workspace directory for a given run.

    ollama launch with --sandbox workspace-write maps the host CWD into
    the sandbox. The CLI tool's CWD must be the workspace directory
    (~/axum-workspace/<run_id>/) where the dataset and commandments live.
    """
    run_id = os.path.basename(working_dir)
    return os.path.join(WORKSPACE_ROOT, run_id)


def setup_cli_workspace(
    working_dir: str,
    dataset_path: str,
    commandments_path: str,
) -> str:
    """Prepare the CLI harness workspace.

    Copies the dataset and commandments into ~/axum-workspace/<run_id>/ so the
    CLI tool can access them regardless of its sandboxed CWD.

    Also creates the analysis code directory for file-based extraction.

    Returns the ABSOLUTE path of the copied dataset file.
    """
    # Use ~/axum-workspace/<run_id> as the actual workspace
    run_id = os.path.basename(working_dir)
    ws_dir = os.path.join(WORKSPACE_ROOT, run_id)
    os.makedirs(ws_dir, exist_ok=True)

    # Also create the original working_dir for output storage
    os.makedirs(working_dir, exist_ok=True)

    # Create analysis code directory
    os.makedirs(ANALYSIS_CODE_DIR, exist_ok=True)

    # Resolve dataset path
    axum_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Try resolving relative to CWD first
    dataset_abs = os.path.abspath(dataset_path)
    if not os.path.exists(dataset_abs):
        dataset_abs = os.path.join(axum_root, clean_path)

    # If it's a directory, find the CSV inside it
    # Prefer anonymized version if available
    if os.path.isdir(dataset_abs):
        found = False
        # Try anonymized version first: datasets/framingham -> datasets/framingham_anon
        anon_dir = os.path.normpath(dataset_abs) + '_anon'
        if os.path.isdir(anon_dir):
            anon_csvs = [f for f in os.listdir(anon_dir) if f.endswith('.csv')]
            if anon_csvs:
                dataset_abs = os.path.join(anon_dir, anon_csvs[0])
                found = True
        # Fall back to original directory
        if not found:
            csvs = [f for f in os.listdir(dataset_abs) if f.endswith('.csv')]
            if csvs:
                dataset_abs = os.path.join(dataset_abs, csvs[0])
                found = True
        if not found:
            raise FileNotFoundError(f"No CSV found in {dataset_abs} or {anon_dir}")
    elif not os.path.exists(dataset_abs):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    dataset_basename = os.path.basename(dataset_abs)
    dest_dataset = os.path.join(ws_dir, dataset_basename)
    if not os.path.exists(dest_dataset):
        shutil.copy2(dataset_abs, dest_dataset)
    # Ensure readable by all (sandbox needs read access)
    os.chmod(dest_dataset, 0o644)

    # Copy commandments into workspace
    cmd_abs = os.path.abspath(commandments_path)
    if not os.path.exists(cmd_abs):
        cmd_abs = os.path.join(axum_root, commandments_path)
    cmd_basename = os.path.basename(cmd_abs)
    dest_cmd = os.path.join(ws_dir, cmd_basename)
    if not os.path.exists(dest_cmd):
        shutil.copy2(cmd_abs, dest_cmd)
    os.chmod(dest_cmd, 0o644)

    return os.path.abspath(dest_dataset)


def build_cli_prompt(goal: str, dataset_absolute_path: str, commandments: str) -> str:
    """Build the single prompt sent to each CLI harness.

    This is sent ONCE. The CLI tool then runs its own internal agentic
    loop. We do not send any more prompts.

    The prompt is identical across all harnesses (prompt parity).
    Uses absolute path because ollama launch may override CWD.

    STRATEGY: Two-pronged code extraction:
    1. FILE-BASED: The CLI writes/modifies analysis.py in its working dir.
       We poll the file during execution to capture incremental snapshots.
    2. STDOUT-BASED: The CLI prints code with CODE_START/CODE_END delimiters.
       We extract from stdout after execution as a fallback.
    """
    return (
        f"You are an expert data analyst.\n\n"
        f"TASK:\n{goal}\n\n"
        f"DATASET:\nThe data file is at: {dataset_absolute_path}\n"
        f"PRINCIPLES (follow these rigorously):\n{commandments}\n\n"
        f"INSTRUCTIONS:\n"
        f"1. Read and analyze the CSV at the path above using Python.\n"
        f"2. Write your analysis code to a Python file named 'analysis.py' in the current directory.\n"
        f"3. Execute it with: python3 analysis.py\n"
        f"4. Keep modifying 'analysis.py' with new analysis, then re-run it.\n"
        f"5. After EACH modification, also print the full current code to stdout like this:\n"
        f"   # === CODE_START ===\n"
        f"   <the full current analysis.py content>\n"
        f"   # === CODE_END ===\n"
        f"6. Print your final answer at the end.\n\n"
        f"WORKFLOW: edit analysis.py -> run python3 analysis.py -> print code with delimiters -> repeat\n"
        f"IMPORTANT: Every code block MUST be printed to stdout with CODE_START/CODE_END delimiters.\n"
        f"The file analysis.py is also monitored — keep updating it as you iterate."
    )




def monitor_analysis_file(
    run_id: str,
    store,
    dataset_id: str,
    interval: float = 3.0,
    stop_event=None,
    model_tag: str = "",
) -> Tuple[int, int]:
    """Poll the workspace for analysis .py files, capturing EVERY create/update.

    The CLI harnesses run inside ollama launch's bwrap sandbox. They don't
    execute code where we can see it, they WRITE .py files. The sandbox maps
    the host CWD into its virtual filesystem, so files written in the working
    directory persist back to ~/axum-workspace/<run_id>/ (and the shared
    ~/axum-workspace/analysis_code/ dir).

    This monitor runs in a background thread while the CLI subprocess executes
    and watches ALL *.py files in both locations:
      - Change detection is by CONTENT HASH (not size/mtime), so an edit that
        happens to keep the file the same length is still captured.
      - Every change is stored as a code_executions row and run through move
        extraction immediately (static first, then LLM fallback).
      - A per-path delta is kept, so appends are stored incrementally and full
        rewrites store the new snapshot (moves are deduped on uniqueness).

    Returns (num_snapshots, num_unique_moves) seen during monitoring.
    """
    import hashlib
    from axum.taxonomy.move_schema import extract_moves_static

    watch_dirs = [
        os.path.join(WORKSPACE_ROOT, run_id),  # sandbox-persisted CWD
        ANALYSIS_CODE_DIR,                     # shared fallback dir
    ]

    # path -> sha256 of the last content we processed for that file
    known: Dict[str, str] = {}
    # path -> accumulated snapshot (for per-path delta computation)
    concatenated: Dict[str, str] = {}

    snapshots = 0
    all_moves = []
    seen_moves = set()

    def _capture(code: str, seq: int):
        """Store one code block + run move extraction (static + LLM fallback)."""
        nonlocal all_moves
        if not store:
            return
        exec_id = store.insert_code_execution(
            run_id=run_id,
            code_snippet=code,
            daemon_id="cli",
            sequence_index=seq,
            execution_status="success",
            stdout="",
            stderr="",
            execution_time_ms=0,
        )

        # Static extraction first (fast, free)
        moves = extract_moves_static(code)
        for move_cat in moves:
            if move_cat not in seen_moves:
                seen_moves.add(move_cat)
                all_moves.append(move_cat)
                store.insert_move(
                    run_id=run_id,
                    move_category=move_cat,
                    daemon_id="cli",
                    source_execution_id=exec_id,
                    extraction_method="static",
                    daemon_sequence_index=seq,
                )

        # LLM fallback for moves static matching missed
        if len(moves) < 2 and model_tag:
            try:
                from axum.harness_runners.code_extraction import _llm_extract_moves
                from axum.run_matrix import DATASETS
                ds_info = DATASETS.get(dataset_id, {})
                llm_moves = _llm_extract_moves(
                    code=code,
                    dataset_name=ds_info.get("name", dataset_id),
                    dataset_description=ds_info.get("description", ""),
                    aliases=[dataset_id],
                    taxonomy_version=1,
                    model_tag=model_tag,
                )
                for mv in llm_moves:
                    move_cat = f"{mv.category}/{mv.subcategory}" if mv.subcategory else mv.category
                    if move_cat not in seen_moves:
                        seen_moves.add(move_cat)
                        all_moves.append(move_cat)
                        store.insert_move(
                            run_id=run_id,
                            move_category=move_cat,
                            daemon_id="cli",
                            source_execution_id=exec_id,
                            extraction_method="llm_fallback",
                            daemon_sequence_index=seq,
                        )
            except Exception:
                pass  # static extraction already stored

    while True:
        for d in watch_dirs:
            if not os.path.isdir(d):
                continue
            try:
                fnames = os.listdir(d)
            except OSError:
                continue
            for fname in fnames:
                if not fname.endswith(".py"):
                    continue
                # The analysis_code dir is shared across all runs, only pick
                # up this run's own files there, or we'd ingest stale files
                # left by previous runs (reviewer-flagged pollution).
                if d == ANALYSIS_CODE_DIR and not (fname == "analysis.py"
                                                   or fname.startswith(run_id)):
                    continue
                path = os.path.join(d, fname)
                try:
                    with open(path) as f:
                        code = f.read().strip()
                except (OSError, IOError):
                    continue
                if not code or len(code) < 10:
                    continue

                digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
                if known.get(path) == digest:
                    continue  # unchanged since last poll
                known[path] = digest

                # Per-path delta: appends are stored incrementally; a full
                # rewrite stores the whole new snapshot (moves dedupe anyway).
                prev = concatenated.get(path, "")
                new_code = code
                if prev and code.startswith(prev):
                    new_code = code[len(prev):].strip()
                concatenated[path] = code

                if not new_code or len(new_code) < 10:
                    continue

                snapshots += 1
                _capture(new_code, snapshots)

        # SCAN FIRST, then check stop. If we checked stop first, a CLI that
        # exits while we're sleeping would never have its final write scanned.
        if stop_event and stop_event.is_set():
            break

        # Wait before next poll
        time.sleep(interval)

    return snapshots, len(seen_moves)


def extract_from_stdout(
    stdout: str,
    run_id: str,
    store,
    dataset_id: str,
    harness: str = "cli",
    model_tag: str = "",
) -> Tuple[List[str], List[str]]:
    """Extract code blocks from stdout using CODE_START/CODE_END delimiters.

    Also falls back to generic Python block extraction.
    Returns (code_blocks, all_moves_detected).
    """
    import re
    from axum.taxonomy.move_schema import extract_moves_static

    blocks = []
    all_moves = []
    seen_moves = set()

    # Strategy 1: CODE_START/CODE_END delimiters (from our prompt).
    # NOTE: the delimiters are written as "# === CODE_START ===" (three '=')
    # so the pattern must use `=+`. A single `=` never matched and silently
    # dropped this channel (caught by test_harness_extraction.py).
    for m in re.finditer(r'#\s*=+\s*CODE_START\s*=+\s*\n(.*?)#\s*=+\s*CODE_END\s*=+', stdout, re.DOTALL):
        code = m.group(1).strip()
        if code and len(code) > 10:
            blocks.append(code)

    # Strategy 2: Fenced code blocks with python tag.
    # Not gated on Strategy 1 finding anything. If the CLI prints code both
    # ways, capture both. Unique moves dedupe, so extra captures never inflate
    # the coverage score; missing a capture would undercount it.
    for m in re.finditer(r'```(?:python|py)\s*\n(.*?)```', stdout, re.DOTALL):
        code = m.group(1).strip()
        if code and len(code) > 10:
            blocks.append(code)

    # Store and extract moves from each block
    for i, code in enumerate(blocks):
        if store:
            exec_id = store.insert_code_execution(
                run_id=run_id,
                code_snippet=code,
                daemon_id="cli",
                sequence_index=i,
                execution_status="success",
                stdout="",
                stderr="",
                execution_time_ms=0,
            )

            moves = extract_moves_static(code)
            for move_cat in moves:
                if move_cat not in seen_moves:
                    seen_moves.add(move_cat)
                    all_moves.append(move_cat)
                    store.insert_move(
                        run_id=run_id,
                        move_category=move_cat,
                        daemon_id="cli",
                        source_execution_id=exec_id,
                        extraction_method="static",
                        daemon_sequence_index=i,
                    )

            # LLM fallback for moves static matching missed
            if len(moves) < 2 and model_tag:
                try:
                    from axum.harness_runners.code_extraction import _llm_extract_moves
                    from axum.run_matrix import DATASETS
                    ds_info = DATASETS.get(dataset_id, {})
                    llm_moves = _llm_extract_moves(
                        code=code,
                        dataset_name=ds_info.get("name", dataset_id),
                        dataset_description=ds_info.get("description", ""),
                        aliases=[dataset_id],
                        taxonomy_version=1,
                        model_tag=model_tag,
                    )
                    for mv in llm_moves:
                        move_cat = f"{mv.category}/{mv.subcategory}" if mv.subcategory else mv.category
                        if move_cat not in seen_moves:
                            seen_moves.add(move_cat)
                            all_moves.append(move_cat)
                            store.insert_move(
                                run_id=run_id,
                                move_category=move_cat,
                                daemon_id="cli",
                                source_execution_id=exec_id,
                                extraction_method="llm_fallback",
                                daemon_sequence_index=i,
                            )
                except Exception:
                    pass  # static extraction already stored

    return blocks, all_moves
