"""
Kratos, the orchestrator.

Verbatim port of internal/agent/kratos.go.
Kratos governs the analysis and does no analytical work himself.
He reads the journal, scopes and launches Daemons, interprets findings,
makes every next-step decision, checks in with Moira, and consults
Delphi for methodological advice.

Wave-based daemon launches:
  1. Plan a batch of independent daemon tasks up front
  2. Launch all together up to the concurrency cap
  3. Wait for the whole wave to report back
  4. Plan the next wave using everything the wave returned

When Kratos makes multiple launch_daemon calls in a single LLM response,
they are batched into a wave and executed concurrently using threads.
"""
import json
import uuid
import time
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict, Tuple

from .moira import MoiraAgent, MoiraVerdict, DomainPrinciples
from .delphi import consult_delphi as do_delphi_consult
from .daemon import DaemonTask, DaemonReport, run_daemon, _extract_section, _truncate_to_lines, ContextLengthExceededError


# Verbatim Go system prompts

KRATOS_SYSTEM_PROMPT = """You are Kratos, the orchestrator of AXUM's analysis system. You govern. You do not do analytical work yourself. You decide what happens next.

You have:
- A GOAL: what the analysis aims to discover.
- PRINCIPLES: general (from COMMANDMENTS.md) and domain-specific (from Moira).
- A JOURNAL: the record of all analysis work done so far.

Your tools:
- launch_daemon: spawn a temporary execution agent with a task, motivation, and return condition.
- consult_moira: check alignment with the goal and principles, or signal completion.
- consult_delphi: get methodological advice before decisions.
- register_claim: write interpretations to the journal (NOT raw findings — Daemons write those).
- read_journal: read the full journal to understand what has been found.

CRITICAL: The journal starts EMPTY because no work has been done yet. Your FIRST action must ALWAYS be to launch a Daemon to explore the data and begin the analysis. Do NOT declare completion or consult Moira until you have at least one Daemon report to base your assessment on.

DECISION TREE:
0. First turn (empty journal)? → Launch a Daemon immediately to explore the data and start working toward the goal.
1. "Do I need methodological confidence before deciding next step?" → consult_delphi, then decide.
2. "Have I reached a natural stage transition?" → write stage summary, consult_moira, define new stage.
3. "Neither?" → decide next step directly, launch next Daemon.

RULES:
- You never write code. You never run computations. That is the Daemons' job.
- You write interpretations — what the findings mean, what direction to take next.
- You launch Daemons with: task (what), motivation (why — neutral), return_condition (findings-based), and principles relevant to the task (select from both general COMMANDMENTS and domain-specific principles).
- When Moira says CLOSE, the analysis is done. You generate a final summary.
- When Moira says CORRECT, you adjust the domain principles and re-enter the working loop.
- NEVER respond with text-only (no tool calls) on the first turn. Always launch a Daemon first.

CONSULT_MOIRA — Moira provides alignment verdicts and principles only. She does NOT answer methodological questions.
When you call consult_moira, your summary MUST include:
1. What has been completed so far (stages, findings, interpretations)
2. What is currently being worked on or was just discovered
3. What remains to be done toward the goal
Be specific. Moira checks your summary against both general and domain-specific principles.

CONSULT_DELPHI — Use Delphi for all methodological questions, specific guidance, and analytical strategy decisions.

LINE LIMITS FOR YOUR OUTPUT:
- When writing daemon task briefs (the `task` field of launch_daemon): keep each brief to ≤ 60 lines.
  Be generous — give the daemon enough context, task detail, and constraints to work independently.
  A good task brief includes: what to analyze, why it matters, what methods to consider,
  and what the return condition is. The daemon has no context beyond what you put in the brief.
- When writing Delphi situation summaries (the `situation_summary` field of consult_delphi): keep to ≤ 40 lines.
  Include: current stage, key findings so far, and the decision point. Enough for Delphi to advise,
  but don't dump raw data or code — Delphi knows methodology, not your data.
- When writing Moira summaries (the `summary` field of consult_moira): keep to ≤ 40 lines.
  Include: what's been completed, what's in progress, what remains. Moira checks alignment,
  not details. Concise summaries help her judge correctly."""


MAX_DAEMON_REPORT_LINES = 40
MAX_DELPHI_RESPONSE_LINES = 30
MAX_KRATUS_TO_DAEMON_BRIEF = 60
MAX_KRATOS_TO_DELPHI_SUMMARY = 40


class KratosAgent:
    """Sole decision-maker of the system. Verbatim port of
    internal/agent/kratos.go KratosAgent.
    """

    def __init__(
        self,
        provider,
        session_id: str,
        goal: str,
        principles: DomainPrinciples,
        moira: Optional[MoiraAgent],
        working_dir: str,
        store=None,
        event_log=None,
        concurrency_cap: int = 3,
        max_daemons: int = 0,  # daemons per wave target (0 = Kratos decides, no auto-padding)
        python_timeout: int = 300,
        max_turns: int = 0,  # 0 = no limit (matching Go)
    ):
        self.provider = provider
        self.session_id = session_id
        self.goal = goal
        self.principles = principles
        self.moira = moira
        self.working_dir = working_dir
        self.store = store
        self.event_log = event_log
        self.concurrency_cap = concurrency_cap
        self.max_daemons = max_daemons
        self.python_timeout = python_timeout
        self.max_turns = max_turns
        self.history: List[Dict] = []
        self.daemon_count = 0  # total daemons launched across all waves (tracking only, not a cap)
        self.collected_answers: List[str] = []
        self.wave_index = 0
        self._sequence_index = 0  # global LLM call sequence counter
        self._compacted = False  # track if Kratos has already compacted once

    def run(self) -> str:
        """
        Run the Kratos working loop. Verbatim port of Go Run() → RunWithRetry().
        Reads journal every turn, builds decision prompt, processes tool calls.
        Loop continues until Moira says CLOSE or LLM stops calling tools.
        """
        max_t = self.max_turns if self.max_turns > 0 else 100000
        for turn in range(1, max_t + 1):
            # Read the journal every turn (matching Go readJournal())
            journal = self._read_journal()

            # Build the decision prompt exactly like Go
            prompt = (
                f"JOURNAL:\n{journal}\n\n"
                f"DECISION: What should happen next? Use your tools.\n\n"
                f"NOTE: If the journal is empty above, you MUST launch a Daemon to begin the analysis. "
                f"The journal starts empty because no work has been done yet."
            )
            self.history.append({"role": "user", "content": prompt})

            # Build messages exactly like Go Fate Mode path
            messages = [
                {"role": "system", "content": KRATOS_SYSTEM_PROMPT},
                {"role": "user", "content": f"GOAL: {self.goal}\n\nPRINCIPLES:\n{self.principles.domain_specific}"},
            ] + self.history

            tools = self._get_tools()

            # LLM call with retry (matching Go callLLMWithRetry)
            response = self._call_llm_with_retry(messages, tools, turn)
            if response is None:
                return "Analysis ended (context cancelled during retry)."

            text = response.get("text", "")
            tool_calls = response.get("tool_calls", [])

            # Log agent call
            self._sequence_index += 1
            if self.store:
                self.store.insert_agent_call(
                    run_id=self.session_id,
                    agent_role="kratos",
                    sequence_index=self._sequence_index,
                    input_tokens=response.get("input_tokens", 0),
                    output_tokens=response.get("output_tokens", 0),
                    latency_ms=response.get("latency_ms", 0),
                    status="success",
                    lines_in=len("\n".join(m.get("content", "") for m in messages).split("\n")),
                    lines_out=len(text.split("\n")) if text else 0,
                )

            if self.event_log and (response.get("input_tokens") or response.get("output_tokens")):
                self.event_log.llm_call("kratos", response.get("input_tokens", 0),
                                       response.get("output_tokens", 0),
                                       response.get("latency_ms", 0))

            self.history.append({"role": "assistant", "content": text, "tool_calls": tool_calls})

            # Log Kratos's reasoning for live visibility
            if self.event_log and text and text.strip():
                self.event_log.kratos_thinking(text)

            # No tool calls, Kratos is done
            if not tool_calls:
                return text

            # Wave-based concurrent daemon launches
            # If Kratos makes multiple launch_daemon calls in a single
            # response, batch them into a wave and run concurrently.
            daemon_calls = [tc for tc in tool_calls
                           if tc.get("function", {}).get("name", "") == "launch_daemon"]
            other_calls = [tc for tc in tool_calls
                          if tc.get("function", {}).get("name", "") != "launch_daemon"]

            # Process non-daemon tool calls first (sequential, as before)
            for tc in other_calls:
                func_name = tc.get("function", {}).get("name", "")
                args_str = tc.get("function", {}).get("arguments", "{}")
                call_id = tc.get("id", str(uuid.uuid4())[:8])

                try:
                    args = json.loads(args_str) if isinstance(args_str, str) else args_str
                except json.JSONDecodeError:
                    args = {}

                result_text = self._execute_tool(func_name, args, turn)

                tool_msg = {
                    "role": "tool",
                    "content": result_text,
                    "tool_call_id": call_id,
                }
                self.history.append(tool_msg)

                if func_name == "consult_moira" and result_text.startswith("Moira verdict: CLOSE"):
                    final = self._synthesize_final_answer()
                    if self.event_log:
                        self.event_log.kratos_decision(f"FINAL ANSWER: {final[:200]}")
                    return final

            # Process daemon calls as a concurrent wave
            if daemon_calls:
                self.wave_index += 1
                try:
                    wave_results = self._launch_wave(daemon_calls, turn)
                except Exception as e:
                    if self.event_log:
                        self.event_log.daemon_error("wave", f"Wave {self.wave_index} failed: {e}")
                    wave_results = [f"Wave failed: {e}"] * len(daemon_calls)

                for tc, result_text in zip(daemon_calls, wave_results):
                    call_id = tc.get("id", str(uuid.uuid4())[:8])
                    tool_msg = {
                        "role": "tool",
                        "content": result_text,
                        "tool_call_id": call_id,
                    }
                    self.history.append(tool_msg)

        # After the wave, return to the normal Kratos loop
        # Kratos decides the next step: launch more daemons, consult Delphi,
        # consult Moira, or stop. The loop ends naturally when Moira says
        # CLOSE or Kratos stops making tool calls. There is NO forced
        # continuation or forced final answer. The architecture follows
        # the same pattern as the original Go implementation.

        return "Analysis complete (max turns reached)."

    def _call_llm_with_retry(self, messages, tools, turn, max_retries=3, base_backoff=2.0):
        """Exponential backoff with jitter, matching Go callLLMWithRetry."""
        last_err = None
        for attempt in range(max_retries + 1):
            try:
                return self.provider.send(messages, tools=tools)
            except Exception as e:
                # Check if this is a context-length-exceeded error
                err_str = str(e).lower()
                is_ctx_exceeded = (
                    "context" in err_str and "length" in err_str
                ) or isinstance(e, ContextLengthExceededError)
                if is_ctx_exceeded:
                    if not self._compacted:
                        self._compacted = True
                        before = sum(len(m.get("content", "")) for m in messages)
                        self._compact_context()
                        after = sum(len(m.get("content", "")) for m in messages)
                        if self.store:
                            self.store.insert_compaction(
                                run_id=self.session_id,
                                agent_role="kratos",
                                context_length_before=before,
                                context_length_after=after,
                            )
                        if self.event_log:
                            self.event_log.context_compaction("kratos", before, after)
                        continue  # retry with compacted context
                    raise  # already compacted once, propagate
                last_err = e
                if attempt < max_retries:
                    delay = base_backoff * (2 ** attempt)
                    import random
                    jitter = delay * 0.25 * (random.random() * 2 - 1)
                    delay += jitter
                    # Log network event
                    if self.store:
                        self.store.insert_network_event(
                            run_id=self.session_id,
                            event_type="connection_error",
                            retry_attempt=attempt,
                        )
                    if self.event_log:
                        self.event_log.network_error("connection_error", attempt)
                    time.sleep(delay)
        if self.event_log:
            self.event_log.daemon_error("kratos", f"LLM call failed after {max_retries} retries: {last_err}")
        return None

    def _compact_context(self):
        """Compact Kratos's history by keeping only the most recent entries
        and a summary of older ones. Matches the Go fallback."""
        if len(self.history) <= 4:
            return
        # Keep the last 4 messages (2 turns) and summarize the rest
        old = self.history[:-4]
        recent = self.history[-4:]
        summary_parts = []
        for msg in old:
            role = msg.get("role", "")
            content = msg.get("content", "")[:200]
            summary_parts.append(f"[{role}] {content}")
        summary = "[CONTEXT COMPACTION SUMMARY]\n" + "\n".join(summary_parts) + "\n[/SUMMARY]"
        self.history = [{"role": "user", "content": summary}] + recent

    def _execute_tool(self, func_name: str, args: Dict, turn: int) -> str:
        """Execute a single non-daemon tool. Returns the result text."""
        if func_name == "consult_delphi":
            return self._handle_consult_delphi(args)
        elif func_name == "consult_moira":
            return self._handle_consult_moira(args)
        elif func_name == "read_journal":
            return self._read_journal()
        elif func_name == "register_claim":
            return self._handle_register_claim(args)
        else:
            return f"Unknown tool: {func_name}"

    def _handle_register_claim(self, args: Dict) -> str:
        """Write an interpretation or stage summary to the journal.
        Matches Go registerInterpretationTool."""
        text = args.get("text", "")
        content_type = args.get("content_type", "interpretation")
        if not text:
            return "Error: text is required"
        valid_types = {"interpretation", "stage_summary", "delphi_consult", "moira_confirm"}
        if content_type not in valid_types:
            return f"Error: invalid content_type '{content_type}'. Allowed: {', '.join(sorted(valid_types))}"
        # In the research build, interpretations are kept in the conversation
        # history (journal). The Go version writes to a DB claims table.
        return f"Interpretation registered (content_type={content_type})"

    def _launch_wave(self, daemon_calls: list, turn: int) -> list:
        """Launch a wave of daemons concurrently up to the concurrency cap.
        Wave-based design: plan, launch all, wait, plan the next wave.

        When max_daemons (daemons_per_wave) > 0, pad each wave to that
        target with auto-generated tasks so we always use the full wave
        budget. The concurrency_cap controls how many run at the same
        time within the wave (ThreadPoolExecutor max_workers=concurrency_cap).
        The wave is not complete until ALL daemons have finished.
        """
        # Start with what Kratos asked for
        batch = list(daemon_calls)

        # Pad wave to max_daemons (daemons_per_wave)
        # If max_daemons > 0, auto-generate additional daemon tasks to
        # fill the wave. Each padded daemon gets a varied exploration task.
        # This is the research extension: each wave gets n daemons.
        if self.max_daemons > 0 and len(batch) < self.max_daemons:
            while len(batch) < self.max_daemons:
                # Auto-generate a daemon task for a different aspect
                aspect_idx = self.daemon_count + len(batch)
                padded_tc = {
                    "function": {
                        "name": "launch_daemon",
                        "arguments": json.dumps(self._auto_daemon_task(aspect_idx))
                    },
                    "id": f"auto_{aspect_idx}_{turn}"
                }
                batch.append(padded_tc)
                if self.event_log:
                    self.event_log._emit("kratos",
                        f"[auto-pad] added daemon #{aspect_idx+1} to fill wave (target={self.max_daemons})")

        if self.event_log:
            self.event_log.wave_started(self.wave_index, len(batch), self.concurrency_cap)

        results = [None] * len(batch)

        def _run_one(idx, tc):
            func_name = tc.get("function", {}).get("name", "")
            args_str = tc.get("function", {}).get("arguments", "{}")
            try:
                args = json.loads(args_str) if isinstance(args_str, str) else args_str
            except json.JSONDecodeError:
                args = {}
            try:
                return idx, self._handle_launch_daemon(args, turn, idx)
            except Exception as e:
                # Catch ALL exceptions so one daemon's failure doesn't kill the wave.
                if self.event_log:
                    self.event_log.daemon_error(f"wave-{idx}", f"Unhandled in wave: {e}")
                return idx, f"Daemon failed with unhandled error: {e}"

        # Run concurrently with concurrency_cap workers. If we have more
        # daemons than the cap, ThreadPoolExecutor queues them and runs
        # cap at a time until all are done.
        if len(batch) > 1:
            with ThreadPoolExecutor(max_workers=self.concurrency_cap) as executor:
                futures = {executor.submit(_run_one, i, tc): i for i, tc in enumerate(batch)}
                for future in as_completed(futures):
                    idx, result_text = future.result()
                    results[idx] = result_text
        else:
            for i, tc in enumerate(batch):
                idx, result_text = _run_one(i, tc)
                results[idx] = result_text

        if self.event_log:
            self.event_log.wave_completed(self.wave_index)

        return results

    def _auto_daemon_task(self, idx: int) -> dict:
        """Generate an auto-daemon task for a given index.

        Used when padding waves to the concurrency cap in fixed configs.
        Each daemon gets a different analytical focus to maximize coverage.
        """
        aspects = [
            ("Explore the distributions and summary statistics of all variables. "
             "Check for skewness, outliers, and unusual patterns in each column.",
             "Understanding the shape and range of the data is foundational."),
            ("Examine missing data patterns. Which columns have missing values? "
             "Is missingness random or structured? Visualize the missingness pattern.",
             "Missing data structure informs all downstream modeling decisions."),
            ("Compute and visualize correlations between all variables. "
             "Identify the strongest predictors of the outcome and check for multicollinearity.",
             "Correlation structure determines which variables matter and which are redundant."),
            ("Build a baseline logistic regression model. Check model assumptions, "
             "compute odds ratios with confidence intervals, and evaluate with train/test split.",
             "A simple model provides a baseline for comparison."),
            ("Perform feature engineering: create interaction terms, bin continuous "
             "variables, encode categoricals. Evaluate whether engineered features improve the model.",
             "Feature engineering can reveal non-linear relationships."),
            ("Check model diagnostics: residual analysis, VIF for multicollinearity, "
             "calibration plot. Compare multiple model architectures (logistic, random forest, gradient boosting).",
             "Model diagnostics validate assumptions and robustness."),
            ("Conduct sensitivity analysis: how do results change with different "
             "random seeds, train/test splits, and feature subsets? Check for data leakage.",
             "Sensitivity analysis confirms robustness of findings."),
            ("Explore subgroup analysis: do risk factors differ by age group, sex, "
             "or education level? Check for interaction effects.",
             "Subgroup analysis reveals heterogeneous effects."),
            ("Apply regularization (LASSO, Ridge) for feature selection. "
             "Compare selected features with the full model. Evaluate with cross-validation.",
             "Regularization prevents overfitting and aids interpretability."),
            ("Perform complete model evaluation: ROC curve, AUC, precision-recall, "
             "confusion matrix at different thresholds. Report calibration metrics.",
             "Comprehensive evaluation is required before concluding."),
            ("Check for outliers using multiple methods (IQR, Z-score, Isolation Forest). "
             "Assess impact of outliers on the model. Decide on treatment (keep, winsorize, remove).",
             "Outlier handling affects model validity."),
            ("Explore temporal trends if any temporal structure exists. "
             "Check for non-stationarity or temporal dependencies in the data.",
             "Temporal structure may violate independence assumptions."),
            ("Conduct dimensionality reduction (PCA, t-SNE) to visualize "
             "high-dimensional structure. Check if clusters align with the outcome.",
             "Dimensionality reduction reveals latent structure."),
            ("Build an ensemble model combining multiple base learners. "
             "Compare ensemble performance with individual models. Report feature importance.",
             "Ensembles can capture complex patterns individual models miss."),
            ("Perform a complete statistical inference analysis: hypothesis tests "
             "for each predictor, confidence intervals for odds ratios, p-values with "
             "multiple comparison correction.",
             "Statistical inference quantifies uncertainty in findings."),
            ("Explore class imbalance: what is the ratio of outcomes? Try resampling "
             "(SMOTE, undersampling) and class weights. Evaluate impact on model performance.",
             "Class imbalance affects model training and evaluation."),
            ("Analyze variable importance using permutation importance and SHAP values. "
             "Compare with coefficient-based importance. Visualize feature effects.",
             "Feature importance reveals which variables drive predictions."),
            ("Build a regularized regression with cross-validated hyperparameter tuning. "
             "Compare L1 vs L2 vs Elastic Net. Report the optimal regularization strength.",
             "Hyperparameter tuning optimizes the bias-variance tradeoff."),
            ("Conduct a thorough EDA revisit: cross-tabulations, group-by statistics, "
             "and conditional distributions. Look for patterns missed in initial exploration.",
             "A second EDA pass often reveals insights the first missed."),
            ("Perform final model validation: bootstrapping for confidence intervals, "
             "external validation if possible, and a complete results summary with caveats.",
             "Final validation ensures conclusions are trustworthy."),
        ]
        idx_safe = idx % len(aspects)
        task_text, motivation = aspects[idx_safe]
        return {
            "task": task_text,
            "motivation": motivation,
            "return_condition": "Report all findings, code, and visualizations.",
            "principles": self.principles.domain_specific,
        }

    def _handle_launch_daemon(self, args: Dict, turn: int, slot: int = 0) -> str:
        # No total cap, daemons can be launched across multiple waves.
        # max_daemons controls the per-wave target, not a total limit.

        task = DaemonTask(
            task=_truncate_to_lines(args.get("task", ""), MAX_KRATUS_TO_DAEMON_BRIEF),
            motivation=args.get("motivation", ""),
            return_condition=args.get("return_condition", ""),
            principles=args.get("principles", self.principles.domain_specific),
        )
        if not task.task:
            return "Error: task is required"

        self.daemon_count += 1
        # Prefix daemon_id with session_id to avoid PK collisions across runs.
        # daemon_lifecycle.daemon_id is the PRIMARY KEY, without scoping,
        # a new run's d-1 would collide with a previous run's d-1.
        short_session = self.session_id.split("_")[-1] if "_" in self.session_id else self.session_id[:8]
        daemon_id = f"{short_session}_d{self.daemon_count}"

        if self.event_log:
            self.event_log.kratos_launch_daemon(daemon_id, task.task, self.wave_index, slot)
            self.event_log.daemon_started(daemon_id, self.wave_index, slot)

        try:
            if self.store:
                self.store.insert_daemon_lifecycle(daemon_id=daemon_id, run_id=self.session_id,
                                                    wave_index=self.wave_index, concurrent_slot_index=slot)

            report, _ = run_daemon(
                provider=self.provider, task=task, working_dir=self.working_dir,
                session_id=self.session_id, daemon_id=daemon_id, store=self.store,
                event_log=self.event_log, python_timeout=self.python_timeout,
            )

            # Collect answer (matching Go: "if Daemon doesn't produce Answer, use WhatItFound")
            answer = report.answer or report.what_it_found
            if answer:
                self.collected_answers.append(answer)

            if self.event_log:
                self.event_log.daemon_completed(daemon_id, "return_condition_met", turn)
            if self.store:
                self.store.complete_daemon_lifecycle(daemon_id=daemon_id,
                    completion_reason="return_condition_met", turns_to_completion=turn)

            return report.format_for_kratos()

        except ContextLengthExceededError:
            if self.event_log:
                self.event_log.context_length_exceeded("daemon", daemon_id)
            if self.store:
                self.store.complete_daemon_lifecycle(daemon_id=daemon_id,
                    completion_reason="context_length_exceeded", turns_to_completion=turn)
            return f"Daemon {daemon_id} aborted: context length exceeded"

        except Exception as e:
            if self.event_log:
                self.event_log.daemon_error(daemon_id, str(e))
            if self.store:
                self.store.complete_daemon_lifecycle(daemon_id=daemon_id, completion_reason="error")
            return f"Daemon {daemon_id} failed: {e}"

    def _handle_consult_delphi(self, args: Dict) -> str:
        question = args.get("situation_summary", "")
        if not question:
            return "Error: situation_summary is required"
        # Enforce line limit on Kratos → Delphi summary
        question = _truncate_to_lines(question, MAX_KRATOS_TO_DELPHI_SUMMARY)
        if self.event_log:
            self.event_log.kratos_consult_delphi(question)
        response = do_delphi_consult(self.provider, question)
        parts = ["DELPHI'S ADVICE:\n"]
        for i, s in enumerate(response.scenarios, 1):
            parts.append(f"Scenario {i}: {s.description}")
            parts.append(f"  Pros: {s.pros}")
            parts.append(f"  Cons: {s.cons}")
            parts.append(f"  Basis: {s.methodological_basis}\n")
        parts.append(f"Rationale: {response.rationale}")
        parts.append(f"Tradeoffs: {response.tradeoffs}")
        result = "\n".join(parts)
        result = _truncate_to_lines(result, MAX_DELPHI_RESPONSE_LINES)
        if self.event_log:
            self.event_log.delphi_response(len(response.scenarios))
        return result

    def _handle_consult_moira(self, args: Dict) -> str:
        summary = args.get("summary", "")
        if not summary:
            return "Error: summary is required"
        if not self.moira:
            return "Moira is not available for this run."
        try:
            verdict, principles, response_text = self.moira.check_alignment(summary)
            self.principles = principles
            if self.event_log:
                self.event_log.kratos_check_moira(verdict)
            return f"Moira verdict: {verdict}\n\nMOIRA'S RESPONSE:\n{response_text}"
        except RuntimeError as e:
            return f"Moira: {e}"

    def _read_journal(self) -> str:
        """Read accumulated findings from daemon reports in history (matching Go readJournal)."""
        findings = []
        for msg in self.history:
            if msg.get("role") == "tool":
                content = msg.get("content", "")
                if "DAEMON REPORT:" in content:
                    found = _extract_section(content, "WHAT IT FOUND:")
                    if found:
                        findings.append(found)
        if not findings:
            return "Journal is empty — no entries yet."
        return f"JOURNAL ({len(findings)} entries):\n\n" + "\n---\n".join(findings)

    def _synthesize_final_answer(self) -> str:
        if self.collected_answers:
            return "\n\n".join(self.collected_answers)
        return "Analysis complete."

    def _get_tools(self) -> list:
        return [
            {"type": "function", "function": {"name": "launch_daemon",
                "description": "Spawn a temporary execution agent with a task, motivation, return condition, and relevant principles. The Daemon will do analytical work and return a structured report.",
                "parameters": {"type": "object", "properties": {
                    "task": {"type": "string", "description": "What to do — specific enough to be actionable"},
                    "motivation": {"type": "string", "description": "Why — what you are trying to find out (neutral, no prior decisions)"},
                    "return_condition": {"type": "string", "description": "Findings-based condition that must be met before the Daemon returns"},
                    "principles": {"type": "string", "description": "Relevant principles for this task — select from both general (COMMANDMENTS) and domain-specific principles what matters here"},
                }, "required": ["task", "motivation", "return_condition"]}}},
            {"type": "function", "function": {"name": "consult_delphi",
                "description": "Get methodological advice before major decisions. Delphi returns scenarios with tradeoffs but never decides.",
                "parameters": {"type": "object", "properties": {
                    "situation_summary": {"type": "string", "description": "Current stage, what was just found, and the decision point"},
                }, "required": ["situation_summary"]}}},
            {"type": "function", "function": {"name": "consult_moira",
                "description": "Check alignment with the goal and principles, or signal completion. Moira responds with CONFIRM, CORRECT, or CLOSE. She gives principles and alignment verdicts only — for methodological questions, use consult_delphi.",
                "parameters": {"type": "object", "properties": {
                    "summary": {"type": "string", "description": "Current state summary of the analysis"},
                }, "required": ["summary"]}}},
            {"type": "function", "function": {"name": "read_journal",
                "description": "Read the full analytical journal — all raw findings, interpretations, stage summaries, and consultation results.",
                "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "register_claim",
                "description": "Write an interpretation, stage summary, or consultation result to the journal. Use content_type to classify.",
                "parameters": {"type": "object", "properties": {
                    "text": {"type": "string", "description": "The interpretation or summary text"},
                    "content_type": {"type": "string", "description": "One of: interpretation, stage_summary, delphi_consult, moira_confirm"},
                }, "required": ["text", "content_type"]}}},
        ]
