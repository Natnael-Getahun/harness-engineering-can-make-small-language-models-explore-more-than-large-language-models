"""
Daemon, the analytical workhorse.

Verbatim port of internal/agent/daemon.go.
Daemons are task-specific execution agents spawned on demand.
They do the actual analytical work. They write raw findings to a journal
throughout their work. On completion they return a structured report
to Kratos. They never decide what happens next.

The Daemon Completion Report (6-part, matching Go implementation minus Iris):
  1. What it did: process account
  2. How it did it: technical choices and rationale
  3. What it found: primary findings
  4. What could not resolve: unresolved items
  5. Answer: factoid answer to the question
  6. Code section: filled by the runner post-hoc
  7. Charts generated: images produced

Live move extraction: every code execution is immediately run
through the taxonomy-matching step and the result is written to the
moves table with the daemon's sequence position.

Context-length-exceeded: if the provider returns a
context-length-exceeded error, the daemon aborts with
completion_reason='context_length_exceeded'.
"""
import json
import os
import re
import subprocess
import sys
import time
import uuid
import logging
from typing import Optional, Dict, List, Tuple

log = logging.getLogger(__name__)


# Verbatim Go daemon system prompt

DAEMON_SYSTEM_PROMPT = """You are a Daemon — a temporary analytical agent. You execute a specific task with skill and precision.

DATASET:
The dataset CSV file is located in your current working directory. Use os.listdir('.') to find it, then load it with pd.read_csv(). Do NOT search the filesystem or look in other directories — the file is right here.

YOUR TASK:
{task}

YOUR MOTIVATION:
{motivation}

YOUR RETURN CONDITION:
You MUST NOT return until this condition is satisfied: {return_condition}
You cannot declare yourself done by process. You must have findings-based answers toward the motivation.

PRINCIPLES TO FOLLOW:
{principles}

RULES:
- You execute code via python_exec. All computation goes through this tool.
- You register EVERY finding as a claim via register_claim with type "claim".
- You do NOT decide what happens next — that is Kratos's job.
- You MUST follow the principles above. They are the standards your work will be judged against.
- Explore aggressively and thoroughly — take as many code execution turns as you need. Your analysis depth is NOT limited; only your REPORT is limited.

LINE LIMIT — COMPLETION REPORT:
Your completion report MUST be ≤ 40 lines. This is a hard limit — Kratos reads many daemon reports
and cannot process long ones. Be concise:
- WHAT IT FOUND: the actual results, not your process. Numbers, patterns, anomalies.
- WHAT IT DID: one line per major step, not a narrative.
- Skip code — the system records your python_exec calls automatically.
- If you have many findings, prioritize the most significant.

WHEN YOUR RETURN CONDITION IS MET:
Write your completion report as your final message in this exact format:

=== COMPLETION REPORT ===
WHAT IT DID:
<process account — one line per major step>

HOW IT DID IT:
<technical choices and rationale — what you chose and why>

WHAT IT FOUND:
<the actual findings — significant results, patterns, anomalies>

WHAT COULD NOT RESOLVE:
<unresolved items — things outside scope, genuinely ambiguous, or incomplete>

ANSWER:
<the factoid answer to the question, if you found one. "none" if not applicable>

CODE SECTION:
<leave as "none" — AXUM automatically records your python_exec code in analysis.py after you finish. The system fills this in for you.>

CHARTS GENERATED:
<list of chart files you generated, one per line, e.g. "charts/daemon_d1_chart1.png". "none" if not applicable>
=== END REPORT ===

These additional fields (ANSWER, CODE SECTION, CHARTS GENERATED) don't change what you do — they just help Kratos synthesize the final answer."""


# Daemon task and report types

class DaemonTask:
    def __init__(self, task: str, motivation: str, return_condition: str, principles: str = ""):
        self.task = task
        self.motivation = motivation
        self.return_condition = return_condition
        self.principles = principles


class DaemonReport:
    def __init__(self):
        self.what_it_did = ""
        self.how_it_did_it = ""
        self.what_it_found = ""
        self.what_could_not_resolve = ""
        self.iris_exchanges: List[str] = []
        self.answer = ""
        self.code_section = ""
        self.charts_generated: List[str] = []

    def is_complete(self) -> bool:
        return bool(self.what_it_found)

    def format_for_kratos(self) -> str:
        parts = ["DAEMON REPORT:\n"]
        parts.append(f"WHAT IT DID:\n{self.what_it_did}\n")
        parts.append(f"HOW IT DID IT:\n{self.how_it_did_it}\n")
        parts.append(f"WHAT IT FOUND:\n{self.what_it_found}\n")
        parts.append(f"WHAT COULD NOT RESOLVE:\n{self.what_could_not_resolve}")
        if self.iris_exchanges:
            parts.append(f"\nIRIS EXCHANGES:\n" + "\n".join(self.iris_exchanges))
        if self.answer:
            parts.append(f"\nANSWER:\n{self.answer}")
        if self.code_section:
            parts.append(f"\nCODE SECTION:\n{self.code_section}")
        if self.charts_generated:
            parts.append(f"\nCHARTS GENERATED:\n" + "\n".join(self.charts_generated))
        return "\n".join(parts)




MAX_DAEMON_REPORT_LINES = 40


class ContextLengthExceededError(Exception):
    """Raised when the model's context window is exceeded."""
    pass


# Report parsing (matching Go ExtractSection / ParseDaemonReport)

SECTION_HEADERS = [
    "WHAT IT DID:", "HOW IT DID IT:", "WHAT IT FOUND:",
    "WHAT COULD NOT RESOLVE:", "IRIS EXCHANGES:", "ANSWER:",
    "CODE SECTION:", "CHARTS GENERATED:", "=== END REPORT ===",
]


def _find_header_line(content: str, header: str) -> int:
    start = 0
    while True:
        idx = content[start:].find(header)
        if idx == -1:
            return -1
        abs_idx = start + idx
        if abs_idx == 0 or content[abs_idx - 1] == "\n":
            return abs_idx
        preceding = content[:abs_idx]
        last_nl = preceding.rfind("\n")
        if last_nl >= 0 and not preceding[last_nl + 1:abs_idx].strip():
            return abs_idx
        start = abs_idx + 1


def _extract_section(content: str, header: str) -> str:
    start_line = _find_header_line(content, header)
    if start_line == -1:
        return ""
    body_start = start_line + len(header)
    if body_start < len(content) and content[body_start] == "\n":
        body_start += 1
    end = len(content)
    for h in SECTION_HEADERS:
        if h == header:
            continue
        h_line = _find_header_line(content[body_start:], h)
        if h_line != -1:
            candidate = body_start + h_line
            if candidate < end:
                end = candidate
    return content[body_start:end].strip()


def _truncate_to_lines(text: str, max_lines: int) -> str:
    lines = text.split("\n")
    if len(lines) <= max_lines:
        return text
    return "\n".join(lines[:max_lines]) + "\n... [truncated]"


def parse_daemon_report(messages: list) -> DaemonReport:
    report = DaemonReport()
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content", "")
        if "=== COMPLETION REPORT ===" not in content:
            continue
        report.what_it_did = _extract_section(content, "WHAT IT DID:")
        report.how_it_did_it = _extract_section(content, "HOW IT DID IT:")
        report.what_it_found = _extract_section(content, "WHAT IT FOUND:")
        report.what_could_not_resolve = _extract_section(content, "WHAT COULD NOT RESOLVE:")
        iris_text = _extract_section(content, "IRIS EXCHANGES:")
        if iris_text and iris_text.strip().lower() != "none":
            report.iris_exchanges = [l.strip() for l in iris_text.split("\n") if l.strip()]
        answer_text = _extract_section(content, "ANSWER:")
        report.answer = "" if not answer_text or answer_text.strip().lower() == "none" else answer_text.strip()
        code_text = _extract_section(content, "CODE SECTION:")
        report.code_section = "" if not code_text or code_text.strip().lower() == "none" else code_text.strip()
        charts_text = _extract_section(content, "CHARTS GENERATED:")
        if charts_text and charts_text.strip().lower() != "none":
            report.charts_generated = [l.strip() for l in charts_text.split("\n") if l.strip()]
        break
    return report


# Python execution

def execute_python(code: str, working_dir: str, timeout_seconds: int = 120) -> Dict:
    start = time.time()
    try:
        env = {k: v for k, v in dict(os.environ).items()
               if not any(s in k.lower() for s in ["api_key", "secret", "token", "password"])}
        env["MPLBACKEND"] = "Agg"
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=working_dir,
            capture_output=True, text=True, timeout=timeout_seconds, env=env,
        )
        elapsed_ms = int((time.time() - start) * 1000)
        return {
            "stdout": result.stdout, "stderr": result.stderr,
            "exit_code": result.returncode, "execution_time_ms": elapsed_ms,
            "status": "success" if result.returncode == 0 else "error",
        }
    except subprocess.TimeoutExpired:
        return {"stdout": "", "stderr": f"Timed out after {timeout_seconds}s",
                "exit_code": 1, "execution_time_ms": int((time.time() - start) * 1000), "status": "timeout"}
    except Exception as e:
        return {"stdout": "", "stderr": str(e), "exit_code": 1,
                "execution_time_ms": int((time.time() - start) * 1000), "status": "error"}


# analysis.py writing (matching Go WriteDaemonCode)

def _write_daemon_code(working_dir: str, session_id: str, daemon_id: str,
                       task: str, code: str, charts: list, answer: str):
    if not code:
        return
    session_dir = os.path.join(working_dir, "sessions", session_id)
    os.makedirs(session_dir, exist_ok=True)
    charts_str = ", ".join(charts) if charts else "none"
    answer_str = answer if answer else "none"
    section = (
        f"\n# === Daemon {daemon_id} | Task: {task} ===\n"
        f"{code}\n"
        f"# === End Daemon {daemon_id} | Charts: [{charts_str}] | Answer: {answer_str} ===\n"
    )
    # Session-specific file (canonical)
    with open(os.path.join(session_dir, "analysis.py"), "a") as f:
        f.write(section)
    # Root convenience copy
    with open(os.path.join(working_dir, "analysis.py"), "a") as f:
        f.write(section)


# Daemon agent loop

def run_daemon(provider, task: DaemonTask, working_dir: str, session_id: str,
               daemon_id: str, store=None, event_log=None,
               python_timeout: int = 300, max_turns: int = 50) -> Tuple[DaemonReport, List[Dict]]:
    prompt = DAEMON_SYSTEM_PROMPT.format(
        task=task.task, motivation=task.motivation,
        return_condition=task.return_condition,
        principles=task.principles or "No specific principles provided. Follow general best practices.",
    )

    tools = [
        {"type": "function", "function": {"name": "python_exec",
            "description": "Execute Python code. Use for data analysis, stats, plots, and for challenging your own findings.",
            "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code to execute"}}, "required": ["code"]}}},
        {"type": "function", "function": {"name": "register_claim",
            "description": "Register a claim about the data. Every finding goes here.",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string", "description": "The claim text."},
                "claim_type": {"type": "string", "description": "Type: 'computation' or 'interpretation'"},
            }, "required": ["text"]}}},
    ]

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": "Begin your analysis. Use your tools to explore the data and complete your task."},
    ]
    collected_messages = []
    code_blocks = []

    # Import extraction modules once before the loop
    try:
        from axum.extraction.engine import extract_moves_from_code
        from axum.taxonomy.move_schema import extract_moves_static
        _EXTRACTION_AVAILABLE = True
    except ImportError:
        _EXTRACTION_AVAILABLE = False

    # How many consecutive empty responses we tolerate before giving up.
    # Ollama Cloud can go down for 30+ minutes; we wait it out patiently.
    MAX_EMPTY_RETRIES = 10
    EMPTY_BACKOFF_BASE = 15.0  # seconds: 15, 30, 60, 120, 240, 480, capped at 600
    EMPTY_BACKOFF_MAX = 600.0  # 10 minutes between retries at the cap
    empty_retry_count = 0

    for turn in range(1, max_turns + 1):
        try:
            response = provider.send(messages, tools=tools)
        except Exception as e:
            # Check if this is a context-length-exceeded error
            err_str = str(e).lower()
            is_ctx_exceeded = (
                "context" in err_str and "length" in err_str
            ) or isinstance(e, ContextLengthExceededError)
            if is_ctx_exceeded:
                if event_log:
                    event_log.context_length_exceeded("daemon", daemon_id)
                if store and session_id:
                    store.complete_daemon_lifecycle(
                        daemon_id=daemon_id,
                        completion_reason="context_length_exceeded",
                        turns_to_completion=turn,
                    )
            elif event_log:
                event_log.daemon_error(daemon_id, str(e))
            report = parse_daemon_report(collected_messages)
            return report, collected_messages

        text = response.get("text", "")
        tool_calls = response.get("tool_calls", [])
        input_tokens = response.get("input_tokens", 0)
        output_tokens = response.get("output_tokens", 0)

        # Empty response recovery: Ollama Cloud transient failures
        # If the LLM returns 0 tokens and no tool calls, it's an API issue.
        # Wait with exponential backoff and retry, up to MAX_EMPTY_RETRIES.
        if not tool_calls and input_tokens == 0 and output_tokens == 0:
            empty_retry_count += 1
            if empty_retry_count <= MAX_EMPTY_RETRIES:
                delay = min(EMPTY_BACKOFF_BASE * (2 ** (empty_retry_count - 1)), EMPTY_BACKOFF_MAX)
                log.warning(
                    f"[{daemon_id}] Empty LLM response (attempt {empty_retry_count}/{MAX_EMPTY_RETRIES}), "
                    f"waiting {delay:.0f}s before retry"
                )
                if event_log:
                    event_log.daemon_error(daemon_id,
                        f"Empty LLM response ({empty_retry_count}/{MAX_EMPTY_RETRIES}), "
                        f"retrying in {delay:.0f}s")
                time.sleep(delay)
                # Don't append this empty response to messages, just retry
                continue
            else:
                # Exhausted retries, log and fall through to normal empty-response handling
                log.error(f"[{daemon_id}] Empty LLM response after {MAX_EMPTY_RETRIES} retries, giving up")
                if event_log:
                    event_log.daemon_error(daemon_id,
                        f"Empty LLM response after {MAX_EMPTY_RETRIES} retries, giving up")

        # Reset empty retry counter on a good response
        if input_tokens > 0 or output_tokens > 0:
            empty_retry_count = 0

        # Log agent call
        if store and session_id:
            store.insert_agent_call(
                run_id=session_id,
                agent_role="daemon",
                daemon_id=daemon_id,
                sequence_index=len(collected_messages),
                input_tokens=response.get("input_tokens", 0),
                output_tokens=response.get("output_tokens", 0),
                latency_ms=response.get("latency_ms", 0),
                status="success",
                lines_in=len(text.split("\n")) if text else 0,
                lines_out=len(text.split("\n")) if text else 0,
            )

        if event_log and (response.get("input_tokens") or response.get("output_tokens")):
            event_log.llm_call("daemon", response.get("input_tokens", 0),
                              response.get("output_tokens", 0),
                              response.get("latency_ms", 0), daemon_id)

        assistant_msg = {"role": "assistant", "content": text, "tool_calls": tool_calls}
        messages.append(assistant_msg)
        collected_messages.append(assistant_msg)

        # Log daemon reasoning
        if event_log and text and text.strip():
            # Skip thinking log for completion reports, they're logged separately
            if "=== COMPLETION REPORT ===" not in text:
                event_log.daemon_thinking(daemon_id, text)

        if not tool_calls:
            break

        for tc in tool_calls:
            func_name = tc.get("function", {}).get("name", "")
            args_str = tc.get("function", {}).get("arguments", "{}")
            call_id = tc.get("id", str(uuid.uuid4())[:8])

            try:
                args = json.loads(args_str) if isinstance(args_str, str) else args_str
            except json.JSONDecodeError:
                args = {}

            result_text = ""

            if func_name == "python_exec":
                code = args.get("code", "")
                if code:
                    exec_result = execute_python(code, working_dir, python_timeout)
                    result_text = exec_result["stdout"]
                    if exec_result["stderr"]:
                        result_text += f"\n[stderr]\n{exec_result['stderr']}"
                    if not result_text:
                        result_text = "(no output)" if exec_result["exit_code"] == 0 else f"Process exited with code {exec_result['exit_code']}"

                    seq_idx = len(code_blocks)

                    if store and session_id:
                        exec_id = store.insert_code_execution(
                            run_id=session_id, code_snippet=code, daemon_id=daemon_id,
                            sequence_index=seq_idx, execution_status=exec_result["status"],
                            stdout=exec_result["stdout"][:5000], stderr=exec_result["stderr"][:2000],
                            execution_time_ms=exec_result["execution_time_ms"],
                        )

                        # Live move extraction
                        # Run the taxonomy-matching step immediately on every
                        # code execution. Static AST/call-graph matching first
                        # (Source-A method), LLM extraction as enhancement.
                        if _EXTRACTION_AVAILABLE:
                            detected = extract_moves_static(code)
                            for move_cat in detected:
                                store.insert_move(
                                    run_id=session_id,
                                    move_category=move_cat,
                                    daemon_id=daemon_id,
                                    source_execution_id=exec_id,
                                    extraction_method="static",
                                    daemon_sequence_index=seq_idx,
                                )
                            if event_log and detected:
                                event_log.daemon_moves(daemon_id, detected)

                            # LLM fallback
                            # If static matching found few moves, use LLM extraction
                            # as a fallback to catch moves static patterns miss.
                            # This mirrors the benchmark's two-pass methodology.
                            if len(detected) < 2:
                                try:
                                    from axum.model_config import get_extraction_model
                                    from axum.llm_provider import OllamaProvider as _OP
                                    import os as _os
                                    _ext_model = get_extraction_model(
                                        provider.model if hasattr(provider, 'model') else "gemma4:31b-cloud"
                                    )
                                    from axum.model_config import get_model_config as _gmc
                                    _ext_cfg = _gmc(_ext_model)
                                    _ext_provider = _OP(
                                        model=_ext_model,
                                        endpoint=getattr(provider, 'endpoint', 'https://ollama.com'),
                                        api_key=getattr(provider, 'api_key', _os.environ.get('OLLAMA_API_KEY', '')),
                                        num_ctx=_ext_cfg.num_ctx,
                                        thinking_level=_ext_cfg.thinking_level,
                                        timeout=_ext_cfg.timeout,
                                    )
                                    _ds_name = getattr(task, 'dataset_name', session_id)
                                    _ds_desc = getattr(task, 'dataset_description', '')
                                    _llm_moves = extract_moves_from_code(
                                        code=code,
                                        dataset_name=_ds_name,
                                        dataset_description=_ds_desc,
                                        aliases=[],
                                        taxonomy_version=1,
                                        llm_provider=_ext_provider,
                                        model=_ext_model,
                                    )
                                    for mv in _llm_moves:
                                        move_cat = f"{mv.category}/{mv.subcategory}" if mv.subcategory else mv.category
                                        if move_cat not in detected:
                                            store.insert_move(
                                                run_id=session_id,
                                                move_category=move_cat,
                                                daemon_id=daemon_id,
                                                source_execution_id=exec_id,
                                                extraction_method="llm_fallback",
                                                daemon_sequence_index=seq_idx,
                                            )
                                            detected.append(move_cat)
                                    if event_log and len(_llm_moves) > 0:
                                        event_log.daemon_moves(daemon_id, [f"{m.category}/{m.subcategory}" if m.subcategory else m.category for m in _llm_moves])
                                except Exception:
                                    pass  # static extraction already stored, LLM is best-effort

                    code_blocks.append({"code": code, "call_id": call_id})

                    if event_log:
                        event_log.daemon_executed(daemon_id, code.count("\n") + 1,
                                                   exec_result["status"], exec_result["execution_time_ms"])
                        # Log code output excerpt
                        if exec_result["stdout"]:
                            event_log.daemon_code_output(daemon_id, exec_result["stdout"], exec_result["status"])

            elif func_name == "register_claim":
                # Track claims. In the research build these are collected
                # for the report rather than written to a separate claims DB.
                # The Go daemon writes claims to the journal DB; the research
                # build uses the research DB (code_executions + moves) instead.
                claim_text = args.get("text", "")
                claim_type = args.get("claim_type", "claim")
                result_text = f"Claim registered: {claim_text}"
            else:
                result_text = f"Unknown tool: {func_name}"

            tool_msg = {"role": "tool", "content": result_text, "tool_call_id": call_id}
            messages.append(tool_msg)
            collected_messages.append(tool_msg)

    report = parse_daemon_report(collected_messages)

    # Enforce line limit on report sent to Kratos
    report.what_it_found = _truncate_to_lines(report.what_it_found, MAX_DAEMON_REPORT_LINES)

    # Log daemon findings
    if event_log and report.what_it_found:
        event_log.daemon_report(daemon_id, report.what_it_found)

    # Write code to analysis.py (matching Go WriteDaemonCode pattern)
    for block in code_blocks:
        _write_daemon_code(working_dir, session_id, daemon_id, task.task,
                           block["code"], report.charts_generated, report.answer)

    return report, collected_messages
