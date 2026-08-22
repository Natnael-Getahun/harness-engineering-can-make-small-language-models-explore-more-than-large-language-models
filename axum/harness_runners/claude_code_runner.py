"""
Runs Claude Code as a baseline harness.

Drives the Claude Code CLI via `ollama launch claude --model <model> -- <prompt>`.
Claude Code must be installed separately (https://code.claude.com/docs/en/quickstart).

EXTRACTION STRATEGY:
  We use subprocess.Popen to run claude in the background while polling
  ~/axum-workspace/<run_id>/analysis.py for changes. Each time the CLI
  writes/modifies analysis.py, we extract the new code and run move
  extraction. This captures the CLI's exploration incrementally.
  After the CLI finishes, we also extract from stdout (CODE_START/END).
"""
import subprocess
import time
import os
import re
import json
import threading
from typing import Optional, Dict

from axum.eventlogging.event_log import EventLog
from axum.harness_runners.cli_setup import (
    setup_cli_workspace, build_cli_prompt, WORKSPACE_ROOT,
    get_workspace_dir, monitor_analysis_file, extract_from_stdout,
)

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


def _parse_tokens(output: str) -> Dict:
    """Parse token usage from Claude Code output.
    
    Claude Code logs tokens in various formats:
    - NDJSON lines with 'usage' field
    - Plain text 'tokens used: <number>'
    - JSON with 'input_tokens'/'output_tokens' keys
    - JSON output format with 'total_cost_usd' and 'usage' fields
    """
    tokens = {"input": 0, "output": 0}
    
    # Parse JSON lines for token usage
    for line in output.split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if "usage" in obj:
                usage = obj["usage"]
                tokens["input"] += usage.get("input_tokens", usage.get("prompt_tokens", 0))
                tokens["output"] += usage.get("output_tokens", usage.get("completion_tokens", 0))
            if "input_tokens" in obj:
                tokens["input"] += obj["input_tokens"]
            if "output_tokens" in obj:
                tokens["output"] += obj["output_tokens"]
            # Claude Code JSON output format: top-level fields
            if "total_cost_usd" in obj:
                # This is the summary JSON, it may have usage info
                if "usage" in obj:
                    u = obj["usage"]
                    tokens["input"] += u.get("input_tokens", 0)
                    tokens["output"] += u.get("output_tokens", 0)
        except (json.JSONDecodeError, TypeError):
            pass
    
    # Fallback: plain text token count
    if tokens["input"] == 0 and tokens["output"] == 0:
        m = re.search(r"tokens?\s*(?:used|consumed)?:?\s*(\d[\d,]*)", output, re.IGNORECASE)
        if m:
            tokens["output"] = int(m.group(1).replace(",", ""))
    
    return tokens


def _parse_version(output: str) -> str:
    """Parse CLI version from output."""
    m = re.search(r"version[:\s]+(\S+)", output, re.IGNORECASE)
    return m.group(1) if m else ""


def run_claude_code(
    config: Dict,
    goal: str,
    dataset_path: str,
    dataset_id: str,
    run_id: str,
    store=None,
    event_log: Optional[EventLog] = None,
) -> Dict:
    model_tag = config.get("model_tag", "gemma4:31b-cloud")
    output_dir = config.get("output_dir", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    working_dir = os.path.join(os.path.abspath(output_dir), run_id)

    commandments_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "COMMANDMENTS.md")
    with open(commandments_path) as f:
        commandments = f.read()

    # Setup workspace: copy dataset + commandments into workspace
    dataset_in_workspace = setup_cli_workspace(working_dir, dataset_path, commandments_path)

    if event_log:
        event_log.set_context(run_id, dataset_id)
        event_log.run_started("claude_code", model_tag, dataset_id)

    start_time = time.time()

    # Build the single prompt. Sent once; the CLI runs its own loop after.
    prompt = build_cli_prompt(goal, dataset_in_workspace, commandments)
    timeout = config.get("timeout", 900)


    # Start file monitor in background thread
    stop_event = threading.Event()
    monitor_result = {"snapshots": 0, "moves": 0}

    def _monitor_thread():
        s, m = monitor_analysis_file(run_id, store, dataset_id, interval=3.0, stop_event=stop_event, model_tag=model_tag)
        monitor_result["snapshots"] = s
        monitor_result["moves"] = m

    monitor = threading.Thread(target=_monitor_thread, daemon=True)
    monitor.start()

    try:
        # Use Popen so we can monitor files while it runs
        # CWD must be the workspace dir (~/axum-workspace/<run_id>/) where the
        # dataset lives. ollama launch maps the host CWD into the sandbox.
        sandbox_cwd = get_workspace_dir(working_dir)
        # -p: non-interactive print mode. --output-format json: machine-readable
        # stream (token parsing + extraction rely on it). --dangerously-skip-
        # permissions: lets claude write analysis.py without pausing on permission
        # prompts (safe here, the process runs inside ollama launch's sandbox).
        # Route through ThinkingProxy so claude's API calls get think=high
        # injected for parity. ollama launch has no --think flag.
        from axum.harness_runners.thinking_proxy import thinking_proxy_env
        with thinking_proxy_env(model_tag):
            proc, stdout, stderr, combined = _run_cli_with_retry(
                ["ollama", "launch", "claude", "--model", model_tag, "--yes",
                 "--", "-p", "--output-format", "json", "--dangerously-skip-permissions", prompt],
                cwd=sandbox_cwd,
                timeout=timeout,
            )
        # If timed out, stop the file monitor
        if combined == "TIMEOUT":
            stop_event.set()
            monitor.join(timeout=5)

        # Stop the file monitor
        stop_event.set()
        monitor.join(timeout=5)


        # Store raw output
        if store:
            store.insert_cli_transcript(run_id, "claude_code", combined)

        # Save transcript to file
        transcript_path = os.path.join(working_dir, "transcript.txt")
        os.makedirs(working_dir, exist_ok=True)
        with open(transcript_path, "w") as f:
            f.write(combined)

        final_answer = stdout.strip()
        if not final_answer and stderr:
            final_answer = f"[stderr] {stderr[:500]}"

        tokens = _parse_tokens(combined)
        version = _parse_version(combined)
        duration = time.time() - start_time

        # Extract from stdout (CODE_START/END delimiters)
        from axum.harness_runners.code_extraction import extract_python_blocks
        stdout_blocks, stdout_moves = extract_from_stdout(combined, run_id, store, dataset_id, harness="claude_code", model_tag=model_tag)

        # If file monitoring found nothing and stdout extraction found nothing,
        # fall back to generic extraction
        file_moves_found = monitor_result["moves"] > 0
        if not file_moves_found and not stdout_blocks:
            code_blocks = extract_python_blocks(combined)
            from axum.taxonomy.move_schema import extract_moves_static
            seen_moves = set()
            for i, code in enumerate(code_blocks):
                if store:
                    exec_id = store.insert_code_execution(
                        run_id=run_id,
                        code_snippet=code,
                        daemon_id="cli",
                        sequence_index=i,
                        execution_status="success",
                        stdout="", stderr="", execution_time_ms=0,
                    )
                    moves = extract_moves_static(code)
                    for move_cat in moves:
                        if move_cat not in seen_moves:
                            seen_moves.add(move_cat)
                            store.insert_move(
                                run_id=run_id, move_category=move_cat,
                                daemon_id="cli", source_execution_id=exec_id,
                                extraction_method="static", daemon_sequence_index=i,
                            )

        # Write extracted code to analysis.py in working_dir
        all_moves_final = store.get_unique_moves_for_run(run_id) if store else []
        if all_moves_final:
            session_dir = os.path.join(working_dir, "sessions", run_id)
            os.makedirs(session_dir, exist_ok=True)
            if store:
                concatenated = store.export_concatenated_code(run_id)
                with open(os.path.join(session_dir, "analysis.py"), "w") as f:
                    f.write(concatenated)

        if store:
            store.insert_agent_call(
                run_id=run_id,
                agent_role="claude_code",
                sequence_index=0,
                model_used=model_tag,
                input_tokens=tokens.get("input", 0),
                output_tokens=tokens.get("output", 0),
                latency_ms=int(duration * 1000),
                status="success" if proc.returncode == 0 else "error",
            )

        if event_log:
            event_log.run_completed(tokens.get("input", 0), tokens.get("output", 0), duration)

        return {
            "final_answer": final_answer,
            "total_input_tokens": tokens.get("input", 0),
            "total_output_tokens": tokens.get("output", 0),
            "cli_tool_version": version,
            "status": "completed" if proc.returncode == 0 else "failed",
            "duration_s": duration,
            "file_snapshots": monitor_result["snapshots"],
        }
    except FileNotFoundError:
        stop_event.set()
        duration = time.time() - start_time
        if event_log:
            event_log.run_failed("ollama CLI not found")
        return {"final_answer": "", "status": "failed", "error": "ollama CLI not found", "duration_s": duration}
    except subprocess.TimeoutExpired:
        stop_event.set()
        duration = time.time() - start_time
        if event_log:
            event_log.run_failed("timeout")
        return {"final_answer": "", "status": "failed", "error": "timeout", "duration_s": duration}
    except Exception as e:
        stop_event.set()
        duration = time.time() - start_time
        if event_log:
            event_log.run_failed(str(e))
        return {"final_answer": "", "status": "failed", "error": str(e), "duration_s": duration}
