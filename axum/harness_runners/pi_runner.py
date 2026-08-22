"""
Runs Pi as a baseline harness.

Drives the Pi CLI via `ollama launch pi --model <model> --yes -- -p --mode json <prompt>`.
Pi runs non-interactively via the `-p` / `--print` flag.

JSON mode outputs an NDJSON stream with:
  - Thinking deltas (reasoning text)
  - Tool calls: bash commands with arguments; pi runs Python through bash
  - Tool execution results
  - Per-turn usage data (input/output/total tokens)
  - Model name and provider

We parse the JSON stream to extract:
  - Token counts (sum of all turns' usage)
  - Python code (from bash tool calls containing python3/python)
  - The final answer (last text content block)
"""
import subprocess
import time
import os
import re
import json
from typing import Optional, Dict, List

from axum.eventlogging.event_log import EventLog
from axum.harness_runners.cli_setup import setup_cli_workspace, build_cli_prompt, get_workspace_dir
from axum.harness_runners.code_extraction import process_cli_output






def _run_cli_with_retry(cmd, cwd, timeout, stdin_data=b"\n", max_retries=5):
    """Run a CLI tool with retry on connection failures.
    
    If the process exits quickly with a connection error (DNS failure,
    network down), wait and retry instead of giving up immediately.
    """
    import subprocess, time
    
    for attempt in range(max_retries):
        try:
            proc = subprocess.Popen(
                cmd, cwd=cwd,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                stdin=subprocess.PIPE,
            )
            try:
                proc.stdin.write(stdin_data)
                proc.stdin.flush()
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            
            stdout_bytes, stderr_bytes = proc.communicate(timeout=timeout)
            stdout = stdout_bytes.decode("utf-8", errors="replace")
            stderr = stderr_bytes.decode("utf-8", errors="replace")
            combined = stdout + "\n" + stderr
            
            # Check for connection errors that warrant a retry
            err_lower = combined.lower()
            if (proc.returncode != 0 and 
                any(e in err_lower for e in ["no such host", "connection refused", 
                    "timeout", "unreachable", "dns", "network is down",
                    "temporary failure", "eof"])):
                if attempt < max_retries - 1:
                    delay = min(10 * (2 ** attempt), 120)
                    print(f"  [cli retry] attempt {attempt+1}/{max_retries} after {delay}s (connection error)", flush=True)
                    time.sleep(delay)
                    continue
            
            # Not a connection error, or last attempt, return what we got
            return proc, stdout, stderr, combined
            
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            return proc, "", "TIMEOUT", "TIMEOUT"
        except FileNotFoundError:
            raise
        except Exception as e:
            if attempt < max_retries - 1:
                delay = min(10 * (2 ** attempt), 120)
                print(f"  [cli retry] attempt {attempt+1}/{max_retries} after {delay}s ({e})", flush=True)
                time.sleep(delay)
                continue
            raise
    
    # Shouldn't reach here, but just in case
    return proc, "", "MAX_RETRIES_EXHAUSTED", "MAX_RETRIES_EXHAUSTED"


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape codes from Pi's TUI output."""
    ansi_escape = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]|\x1b\[[\?][0-9;]*[a-zA-Z]')
    return ansi_escape.sub('', text)


def _parse_json_stream(output: str) -> Dict:
    """Parse pi's NDJSON stream to extract tokens, code, and answer.

    Returns dict with:
      - input_tokens, output_tokens: summed across all turns
      - code_blocks: list of Python code strings from bash tool calls
      - final_answer: the last text content block
      - cli_version: "pi"
    """
    total_input = 0
    total_output = 0
    code_blocks = []
    final_answer = ""
    last_inp = -1
    last_out = -1

    for line in output.strip().split('\n'):
        line = line.strip()
        if not line or not line.startswith('{'):
            continue
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue

        # Extract token usage from message events
        msg = event.get("message", {})
        usage = msg.get("usage", {})
        if usage:
            inp = usage.get("input", 0)
            out = usage.get("output", 0)
            # Deduplicate: pi reports the same usage in multiple events
            # (step_start, tool_use, step_finish) per turn. Only count
            # when the values CHANGE (i.e., a new turn has occurred).
            if inp > 0 and (inp != last_inp or out != last_out):
                total_input += inp
                total_output += out
                last_inp = inp
                last_out = out

        # Extract Python code from bash tool calls
        content = msg.get("content", [])
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                # Check for tool calls with bash commands containing Python
                if block.get("type") == "toolCall":
                    name = block.get("name", "")
                    args = block.get("arguments", {})
                    if name == "bash" and isinstance(args, dict):
                        cmd = args.get("command", "")
                        # Extract Python code from bash commands
                        code = _extract_python_from_bash(cmd)
                        if code:
                            code_blocks.append(code)
                    elif name in ("write", "edit", "create_file") and isinstance(args, dict):
                        # Pi writes Python scripts to files, extract the content
                        content = args.get("content", "")
                        path = args.get("path", "") or args.get("file", "")
                        if content and _looks_like_python_code(content, path):
                            code_blocks.append(content)

                # Extract text content for final answer
                if block.get("type") == "text":
                    text = block.get("text", "")
                    if text.strip():
                        final_answer = text.strip()

    # Also check turn_end events for usage
    # (already handled above via message events)

    return {
        "input_tokens": total_input,
        "output_tokens": total_output,
        "code_blocks": code_blocks,
        "final_answer": final_answer,
        "cli_version": "pi",
    }


def _extract_python_from_bash(cmd: str) -> str:
    """Extract Python code from a bash command.

    Pi runs Python via bash: python3 -c "code" or python3 script.py
    We extract the inline code from -c arguments.
    """
    # Pattern: python3 -c "code" or python -c "code"
    m = re.search(r'python3?\s+-c\s+["\'](.+?)["\']\s*$', cmd, re.DOTALL)
    if m:
        return m.group(1).strip()

    # Pattern: python3 -c 'code'
    m = re.search(r"python3?\s+-c\s+'(.+?)'\s*$", cmd, re.DOTALL)
    if m:
        return m.group(1).strip()

    # Pattern: python3 << 'EOF' ... EOF
    m = re.search(r"python3?\s*<<\s*['\"]?EOF['\"]?\s*\n(.*?)\nEOF", cmd, re.DOTALL)
    if m:
        return m.group(1).strip()

    # Pattern: just a .py file, we cannot get the code, skip
    return ""


def _looks_like_python_code(content: str, path: str = "") -> str:
    """Check if file content looks like Python code (not markdown or prose)."""
    if not content or len(content) < 10:
        return False
    # If path ends in .py, it's Python
    if path and path.endswith('.py'):
        return True
    # Heuristic: look for Python indicators
    indicators = ['import ', 'from ', 'def ', 'print(', 'pd.', 'np.', 'plt.',
                  'df.', 'sklearn.', 'scipy.', 'stats.', 'if __name__']
    matches = sum(1 for ind in indicators if ind in content)
    return matches >= 2


def run_pi(
    config: Dict,
    goal: str,
    dataset_path: str,
    dataset_id: str,
    run_id: str,
    store=None,
    event_log: Optional[EventLog] = None,
) -> Dict:
    model_tag = config.get("model_tag", "gemma4:31b-cloud")
    output_dir = config.get("output_dir", os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    working_dir = os.path.join(os.path.abspath(output_dir), run_id)

    commandments_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "COMMANDMENTS.md")
    with open(commandments_path) as f:
        commandments = f.read()

    dataset_in_workspace = setup_cli_workspace(working_dir, dataset_path, commandments_path)

    if event_log:
        event_log.set_context(run_id, dataset_id)
        event_log.run_started("pi", model_tag, dataset_id)

    start_time = time.time()

    # Build the single prompt (sent ONCE)
    prompt = build_cli_prompt(goal, dataset_in_workspace, commandments)
    timeout = config.get("timeout", 900)


    try:
        # Use --mode json to get structured output with token counts and code
        # CWD must be the workspace dir (~/axum-workspace/<run_id>/) where the
        # dataset lives. ollama launch maps the host CWD into the sandbox.
        sandbox_cwd = get_workspace_dir(working_dir)
        # --thinking high: pi's native flag guarantees high thinking at the CLI
        # level (in addition to the ~/.ollama/config.json integration setting).
        proc, stdout, stderr, combined = _run_cli_with_retry(
            ["ollama", "launch", "pi", "--model", model_tag, "--yes", "--",
             "-p", "--mode", "json", "--thinking", "high", prompt],
            cwd=sandbox_cwd,
            timeout=timeout,
        )
        result = type("Result", (), {"stdout": stdout, "stderr": stderr, "returncode": proc.returncode if proc else 1})()

        # Store raw output before anything else can fail
        if store:
            store.insert_cli_transcript(run_id, "pi", combined)


        # Also save to file for human inspection
        os.makedirs(working_dir, exist_ok=True)
        transcript_path = os.path.join(working_dir, "transcript.txt")
        with open(transcript_path, "w") as f:
            f.write(combined)

        duration = time.time() - start_time

        # Parse the JSON stream
        parsed = _parse_json_stream(combined)
        final_answer = parsed["final_answer"]
        if not final_answer:
            # Fallback: try text mode answer
            final_answer = _strip_ansi(result.stdout).strip()[:500]

        input_tokens = parsed["input_tokens"]
        output_tokens = parsed["output_tokens"]

        # Process code: first from JSON-parsed bash commands, then from generic extraction
        all_code = parsed["code_blocks"]
        # Also run generic extraction on the raw transcript for any code we missed
        from axum.harness_runners.code_extraction import extract_python_blocks
        generic_blocks = extract_python_blocks(combined)
        for block in generic_blocks:
            if block not in all_code:
                all_code.append(block)

        # Store code blocks + run move extraction (static + LLM fallback)
        from axum.taxonomy.move_schema import extract_moves_static
        from axum.harness_runners.code_extraction import _llm_extract_moves
        from axum.run_matrix import DATASETS
        ds_info = DATASETS.get(dataset_id, {})
        all_moves = []
        seen_moves = set()
        for i, code in enumerate(all_code):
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
                        store.insert_move(
                            run_id=run_id,
                            move_category=move_cat,
                            daemon_id="cli",
                            source_execution_id=exec_id,
                            extraction_method="static",
                            daemon_sequence_index=i,
                        )
                        all_moves.append(move_cat)

                # LLM fallback
                if len(moves) < 2 and model_tag:
                    try:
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
                                store.insert_move(
                                    run_id=run_id,
                                    move_category=move_cat,
                                    daemon_id="cli",
                                    source_execution_id=exec_id,
                                    extraction_method="llm_fallback",
                                    daemon_sequence_index=i,
                                )
                                all_moves.append(move_cat)
                    except Exception:
                        pass  # static extraction already stored

        # Write extracted code to analysis.py
        if all_code:
            session_dir = os.path.join(working_dir, "sessions", run_id)
            os.makedirs(session_dir, exist_ok=True)
            with open(os.path.join(session_dir, "analysis.py"), "w") as f:
                for code in all_code:
                    f.write(f"\n# === CLI (pi) | Code Block ===\n{code}\n# === End Block ===\n")

        if store:
            store.insert_agent_call(
                run_id=run_id,
                agent_role="pi",
                sequence_index=0,
                model_used=model_tag,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=int(duration * 1000),
                status="success" if result.returncode == 0 else "error",
            )

        if event_log:
            event_log.run_completed(input_tokens, output_tokens, duration)

        return {
            "final_answer": final_answer,
            "total_input_tokens": input_tokens,
            "total_output_tokens": output_tokens,
            "cli_tool_version": "pi",
            "status": "completed" if result.returncode == 0 else "failed",
            "duration_s": duration,
        }
    except FileNotFoundError:
        duration = time.time() - start_time
        if event_log:
            event_log.run_failed("ollama CLI not found")
        return {"final_answer": "", "status": "failed", "error": "ollama CLI not found", "duration_s": duration}
    except subprocess.TimeoutExpired:
        duration = time.time() - start_time
        if event_log:
            event_log.run_failed("timeout")
        return {"final_answer": "", "status": "failed", "error": "timeout", "duration_s": duration}
    except Exception as e:
        duration = time.time() - start_time
        if event_log:
            event_log.run_failed(str(e))
        return {"final_answer": "", "status": "failed", "error": str(e), "duration_s": duration}