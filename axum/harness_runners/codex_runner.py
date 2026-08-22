"""
Runs Codex CLI as a baseline harness.

Drives the Codex CLI via `ollama launch codex --model <model> -- exec <prompt>`.
Codex runs non-interactively via the `exec` subcommand.

EXTRACTION STRATEGY:
  We use subprocess.Popen to run codex in the background while polling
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


def _parse_codex_output(output: str) -> Dict:
    """Parse token usage, version, session id, and model from codex exec output.
    
    Codex logs tokens in various formats:
    - "tokens used\n<number>" (plain text)
    - JSON lines with "usage" field containing input/output tokens
    - "input_tokens" / "output_tokens" in JSON
    """
    result = {"input_tokens": 0, "output_tokens": 0, "cli_version": "", "session_id": "", "model": ""}

    # Parse JSON lines for token usage (codex logs these as NDJSON)
    for line in output.split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            # Check for usage object
            if "usage" in obj:
                usage = obj["usage"]
                result["input_tokens"] = usage.get("input_tokens", usage.get("prompt_tokens", 0))
                result["output_tokens"] = usage.get("output_tokens", usage.get("completion_tokens", 0))
            if "input_tokens" in obj:
                result["input_tokens"] = obj["input_tokens"]
            if "output_tokens" in obj:
                result["output_tokens"] = obj["output_tokens"]
            # Model info
            if "model" in obj and isinstance(obj["model"], str):
                result["model"] = obj["model"]
        except (json.JSONDecodeError, TypeError):
            pass

    # Fallback: parse "tokens used\n<number>" (plain text)
    # Codex reports the TOTAL tokens (input + output combined), not a split.
    # We estimate the output tokens from the model's text in the transcript,
    # then derive input tokens as total - output.
    if result["input_tokens"] == 0 and result["output_tokens"] == 0:
        m = re.search(r"tokens?\s*used\s*\n\s*(\d[\d,]*)", output, re.IGNORECASE)
        if m:
            total_tokens = int(m.group(1).replace(",", ""))
            # Estimate output tokens from the model's generated text.
            # The model's output is the text that ISN'T tool execution results.
            # We count non-command, non-tool-output characters and divide by ~4 chars/token.
            model_text_chars = 0
            for line in output.split("\n"):
                stripped = line.strip()
                if not stripped:
                    continue
                # Skip bash command lines and tool execution results
                if (stripped.startswith("/bin/bash") or 
                    stripped.startswith("exec") or 
                    "succeeded in" in stripped or
                    stripped.startswith("tokens used") or
                    stripped.startswith("OpenAI Codex") or
                    stripped.startswith("--------") or
                    stripped.startswith("workdir:") or
                    stripped.startswith("model:") or
                    stripped.startswith("provider:") or
                    stripped.startswith("approval:") or
                    stripped.startswith("sandbox:") or
                    stripped.startswith("reasoning") or
                    stripped.startswith("session id:") or
                    stripped.startswith("Reading additional") or
                    stripped.startswith("user") or
                    stripped.startswith("codex")):
                    continue
                model_text_chars += len(stripped)
            
            estimated_output = max(model_text_chars // 4, 1)  # at least 1
            estimated_output = min(estimated_output, total_tokens)  # can't exceed total
            result["output_tokens"] = estimated_output
            result["input_tokens"] = total_tokens - estimated_output

    # Parse version
    m = re.search(r"Codex v(\S+)", output)
    if m:
        result["cli_version"] = m.group(1)

    # Parse session id
    m = re.search(r"session id:\s*(\S+)", output)
    if m:
        result["session_id"] = m.group(1)

    # Parse model
    m = re.search(r"^model:\s*(.+)$", output, re.MULTILINE)
    if m:
        result["model"] = m.group(1).strip()

    return result


def _extract_answer(output: str) -> str:
    """Extract the final answer from codex exec output."""
    lines = output.strip().split("\n")
    for i, line in enumerate(lines):
        if line.strip() == "codex":
            answer_lines = []
            for j in range(i + 1, len(lines)):
                if "tokens used" in lines[j].lower():
                    break
                answer_lines.append(lines[j])
            if answer_lines:
                return "\n".join(answer_lines).strip()
    idx = output.lower().find("tokens used")
    if idx > 0:
        return output[:idx].strip()
    return output.strip()


def run_codex(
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
        event_log.run_started("codex", model_tag, dataset_id)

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
        # --sandbox workspace-write is required: with codex's default read-only
        # sandbox, analysis.py writes do not persist to the host workspace and
        # the file monitor would find nothing.
        # Route through ThinkingProxy so codex's /v1 requests get high
        # reasoning effort injected for parity.
        from axum.harness_runners.thinking_proxy import thinking_proxy_env
        with thinking_proxy_env(model_tag):
            proc, stdout, stderr, combined = _run_cli_with_retry(
                ["ollama", "launch", "codex", "--model", model_tag, "--yes", "--",
                 "exec", "--sandbox", "workspace-write", "--skip-git-repo-check", prompt],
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
            store.insert_cli_transcript(run_id, "codex", combined)

        # Save transcript to file
        transcript_path = os.path.join(working_dir, "transcript.txt")
        os.makedirs(working_dir, exist_ok=True)
        with open(transcript_path, "w") as f:
            f.write(combined)

        parsed = _parse_codex_output(combined)
        final_answer = _extract_answer(stdout)
        if not final_answer and stderr:
            final_answer = f"[stderr] {stderr[:500]}"

        duration = time.time() - start_time
        input_tokens = parsed.get("input_tokens", 0)
        output_tokens = parsed.get("output_tokens", 0)
        # Codex reports a single "tokens used" total, store it in output_tokens
        # and leave input_tokens as 0 if we couldn't split them.
        # If we found separate input/output from JSON, use those instead.

        # Also extract from stdout (CODE_START/END delimiters)
        from axum.harness_runners.code_extraction import extract_python_blocks
        stdout_blocks, stdout_moves = extract_from_stdout(combined, run_id, store, dataset_id, harness="codex", model_tag=model_tag)

        # If file monitoring found nothing, fall back to generic extraction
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
            # Export concatenated code
            if store:
                concatenated = store.export_concatenated_code(run_id)
                with open(os.path.join(session_dir, "analysis.py"), "w") as f:
                    f.write(concatenated)

        if store:
            store.insert_agent_call(
                run_id=run_id,
                agent_role="codex",
                sequence_index=0,
                model_used=parsed.get("model", model_tag),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=int(duration * 1000),
                status="success" if proc.returncode == 0 else "error",
            )

        if event_log:
            event_log.run_completed(input_tokens, output_tokens, duration)

        return {
            "final_answer": final_answer,
            "total_input_tokens": input_tokens,
            "total_output_tokens": output_tokens,
            "cli_tool_version": parsed.get("cli_version", ""),
            "session_id": parsed.get("session_id", ""),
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
    except Exception as e:
        stop_event.set()
        duration = time.time() - start_time
        if event_log:
            event_log.run_failed(str(e))
        return {"final_answer": "", "status": "failed", "error": str(e), "duration_s": duration}
