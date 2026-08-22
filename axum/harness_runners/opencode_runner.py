"""
Runs OpenCode as a baseline harness.

Drives the OpenCode CLI via `ollama launch opencode --model <model> --yes -- run <prompt>`.
OpenCode runs non-interactively via the `run` subcommand.

Token usage is obtained by exporting the session JSON via `opencode export <sessionID>`,
which provides structured token counts (input, output, reasoning, cache).
"""
import subprocess
import time
import os
import re
import json
from typing import Optional, Dict

import threading

from axum.eventlogging.event_log import EventLog
from axum.harness_runners.cli_setup import (
    setup_cli_workspace, build_cli_prompt, get_workspace_dir,
    monitor_analysis_file, extract_from_stdout,
)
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


def _get_latest_session_id() -> str:
    """Get the most recent opencode session ID."""
    try:
        result = subprocess.run(
            ["opencode", "session", "list"],
            capture_output=True, text=True, timeout=10,
        )
        lines = result.stdout.strip().split("\n")
        for line in lines:
            if line.startswith("ses_"):
                return line.split()[0]
    except Exception:
        pass
    return ""


def _export_session_tokens(session_id: str) -> Dict:
    """Export session JSON and extract token usage."""
    if not session_id:
        return {"input": 0, "output": 0, "cost": 0.0, "version": "", "model": ""}
    try:
        result = subprocess.run(
            ["opencode", "export", session_id],
            capture_output=True, text=True, timeout=10,
        )
        # The output has a header line, then JSON
        text = result.stdout
        json_start = text.find("{")
        if json_start >= 0:
            data = json.loads(text[json_start:])
            tokens = data.get("tokens", {})
            info = data.get("info", {})
            return {
                "input": tokens.get("input", 0),
                "output": tokens.get("output", 0),
                "reasoning": tokens.get("reasoning", 0),
                "cost": data.get("cost", 0),
                "version": info.get("version", ""),
                "model": info.get("model", {}).get("id", ""),
            }
    except Exception:
        pass
    return {"input": 0, "output": 0, "cost": 0.0, "version": "", "model": ""}


def _extract_answer(output: str) -> str:
    """Extract the final answer from opencode run output.
    OpenCode prints the answer as the last non-empty line after the model marker."""
    lines = output.strip().split("\n")
    # Find the last non-empty line that isn't a model marker
    answer_lines = []
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(">") or stripped.startswith("build"):
            break
        answer_lines.insert(0, stripped)
    if answer_lines:
        return "\n".join(answer_lines)
    return output.strip()


def _parse_opencode_json_events(output: str) -> list:
    """Parse OpenCode --format json output for Python code blocks.
    
    OpenCode JSON events contain tool_use events with 'write', 'edit', 
    and 'bash' tools. We extract Python code from these.
    """
    code_blocks = []
    
    for line in output.strip().split('\n'):
        line = line.strip()
        if not line or not line.startswith('{'):
            continue
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        
        if event.get("type") != "tool_use":
            continue
        
        part = event.get("part", {})
        tool = part.get("tool", "")
        state = part.get("state", {})
        inp = state.get("input", {})
        
        if tool == "write":
            # OpenCode write tool: part.state.input.content + part.state.input.filePath
            file_content = inp.get("content", "")
            file_path = inp.get("filePath", "") or inp.get("file_path", "")
            if file_content and (file_path.endswith(".py") or _looks_like_python_code(file_content)):
                code_blocks.append(file_content)
        
        elif tool == "edit":
            # OpenCode edit tool: part.state.input.newContent or .content
            new_content = inp.get("newContent", "") or inp.get("content", "")
            if new_content and _looks_like_python_code(new_content):
                code_blocks.append(new_content)
        
        elif tool == "bash":
            # OpenCode bash tool: part.state.input.command
            cmd = inp.get("command", "")
            if cmd:
                # Extract Python from python3 -c "..." or python3 -c '...'
                m = re.search(r'python3?\s+-c\s+["\'](.*?)["\']', cmd, re.DOTALL)
                if m:
                    code = m.group(1).strip()
                    if len(code) > 20:
                        code = code.replace('\\n', '\n').replace('\\"', '"').replace("\\'", "'")
                        code_blocks.append(code)
                # Also check for heredoc: python3 << 'EOF' ... EOF
                m = re.search(r"python3?\s*<<\s*['\"]?EOF['\"]?\s*\n(.*?)\nEOF", cmd, re.DOTALL)
                if m:
                    code_blocks.append(m.group(1).strip())
    
    return code_blocks


def _looks_like_python_code(content: str) -> bool:
    """Quick check if content looks like Python code."""
    if not content or len(content) < 10:
        return False
    indicators = ['import ', 'from ', 'def ', 'print(', 'pd.', 'np.', 'plt.',
                  'df.', 'sklearn.', 'scipy.', 'stats.', 'if __name__']
    return sum(1 for ind in indicators if ind in content) >= 2


def run_opencode(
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

    # Setup workspace: copy dataset + commandments into working_dir
    dataset_in_workspace = setup_cli_workspace(working_dir, dataset_path, commandments_path)

    if event_log:
        event_log.set_context(run_id, dataset_id)
        event_log.run_started("opencode", model_tag, dataset_id)

    start_time = time.time()

    # Build the single prompt. Sent once; the CLI runs its own loop after.
    prompt = build_cli_prompt(goal, dataset_in_workspace, commandments)
    timeout = config.get("timeout", 900)

    # Start file monitor in background thread. OpenCode writes analysis.py
    # to its workspace. With --sandbox workspace-write the file persists
    # to the host ~/axum-workspace/<run_id>/ directory.
    stop_event = threading.Event()
    monitor_result = {"snapshots": 0, "moves": 0}

    def _monitor_thread():
        s, m = monitor_analysis_file(run_id, store, dataset_id, interval=3.0, stop_event=stop_event, model_tag=model_tag)
        monitor_result["snapshots"] = s
        monitor_result["moves"] = m

    monitor = threading.Thread(target=_monitor_thread, daemon=True)
    monitor.start()

    try:
        # CWD must be the workspace dir (~/axum-workspace/<run_id>/) where the
        # dataset lives. ollama launch maps the host CWD into the sandbox.
        # --sandbox workspace-write allows the CLI to persist files to the host.
        sandbox_cwd = get_workspace_dir(working_dir)
        # Route through ThinkingProxy so opencode's /v1 requests get high
        # reasoning effort injected for parity.
        from axum.harness_runners.thinking_proxy import thinking_proxy_env
        with thinking_proxy_env(model_tag):
            proc, stdout, stderr, combined = _run_cli_with_retry(
                ["ollama", "launch", "opencode", "--model", model_tag, "--yes",
                 "--", "run", "--format", "json", "--dangerously-skip-permissions", prompt],
                cwd=sandbox_cwd,
                timeout=timeout,
            )
        result = type("Result", (), {"stdout": stdout, "stderr": stderr, "returncode": proc.returncode if proc else 1})()

        # Stop the file monitor
        stop_event.set()
        monitor.join(timeout=5)

        # Store raw output before anything else can fail
        if store:
            store.insert_cli_transcript(run_id, "opencode", combined)


        # Also save to file for human inspection
        transcript_path = os.path.join(working_dir, "transcript.txt")
        with open(transcript_path, "w") as f:
            f.write(combined)

        final_answer = _extract_answer(result.stdout)
        if not final_answer and result.stderr:
            final_answer = f"[stderr] {result.stderr[:500]}"

        duration = time.time() - start_time

        # Extract Python code from stored output + run move extraction
        code_blocks, moves_detected = process_cli_output(combined, run_id, store, harness="opencode", dataset_id=dataset_id, model_tag=model_tag)

        # Always parse JSON events for code from write/edit/bash tool calls.
        # opencode writes analysis.py to the sandbox/repo CWD (not the workspace
        # dir), so the file monitor may never fire. The write events contain the
        # FULL file content, so merge them in regardless of what process_cli_output
        # found, otherwise a single trivial block short-circuits the real code.
        json_code_blocks = _parse_opencode_json_events(combined)
        if json_code_blocks:
            from axum.taxonomy.move_schema import extract_moves_static
            seen_moves = set()
            # Append full-file write/edit blocks AFTER any blocks found earlier.
            # Start sequence index past existing blocks so ordering is preserved.
            start_idx = len(code_blocks)
            for i, code in enumerate(json_code_blocks):
                if not code or len(code) < 10:
                    continue
                if store:
                    exec_id = store.insert_code_execution(
                        run_id=run_id, code_snippet=code, daemon_id="cli",
                        sequence_index=start_idx + i, execution_status="success",
                        stdout="", stderr="", execution_time_ms=0,
                    )
                    moves = extract_moves_static(code)
                    for mc in moves:
                        if mc not in seen_moves:
                            seen_moves.add(mc)
                            store.insert_move(run_id=run_id, move_category=mc,
                                daemon_id="cli", source_execution_id=exec_id,
                                extraction_method="static", daemon_sequence_index=start_idx + i)
            code_blocks = code_blocks + json_code_blocks

        # Also extract from stdout (CODE_START/END delimiters) as fallback
        file_moves_found = monitor_result["moves"] > 0
        if not file_moves_found and not code_blocks:
            stdout_blocks, stdout_moves = extract_from_stdout(combined, run_id, store, dataset_id, harness="opencode", model_tag=model_tag)
            code_blocks = stdout_blocks if stdout_blocks else code_blocks

        # Also check if analysis.py exists in the workspace (from --sandbox workspace-write)
        ws_analysis = os.path.join(sandbox_cwd, "analysis.py")
        if os.path.exists(ws_analysis) and store:
            from axum.taxonomy.move_schema import extract_moves_static
            with open(ws_analysis) as f:
                ws_code = f.read()
            if ws_code and len(ws_code) > 10:
                exec_id = store.insert_code_execution(
                    run_id=run_id, code_snippet=ws_code, daemon_id="cli",
                    sequence_index=0, execution_status="success",
                    stdout="", stderr="", execution_time_ms=0,
                )
                moves = extract_moves_static(ws_code)
                seen = set(store.get_unique_moves_for_run(run_id)) if hasattr(store, 'get_unique_moves_for_run') else set()
                for move_cat in moves:
                    if move_cat not in seen:
                        seen.add(move_cat)
                        store.insert_move(
                            run_id=run_id, move_category=move_cat,
                            daemon_id="cli", source_execution_id=exec_id,
                            extraction_method="static", daemon_sequence_index=0,
                        )
                code_blocks = code_blocks or [ws_code]

        # Write extracted code to analysis.py
        if code_blocks:
            session_dir = os.path.join(working_dir, "sessions", run_id)
            os.makedirs(session_dir, exist_ok=True)
            with open(os.path.join(session_dir, "analysis.py"), "w") as f:
                for code in code_blocks:
                    f.write(f"\n# === CLI (opencode) | Code Block ===\n{code}\n# === End Block ===\n")

        # Get token usage by exporting the latest session
        session_id = _get_latest_session_id()
        token_data = _export_session_tokens(session_id)
        input_tokens = token_data.get("input", 0)
        output_tokens = token_data.get("output", 0)
        cli_version = token_data.get("version", "")
        model_used = token_data.get("model", model_tag)

        if store:
            store.insert_agent_call(
                run_id=run_id,
                agent_role="opencode",
                sequence_index=0,
                model_used=model_used,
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
            "cli_tool_version": cli_version,
            "session_id": session_id,
            "status": "completed" if result.returncode == 0 else "failed",
            "duration_s": duration,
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