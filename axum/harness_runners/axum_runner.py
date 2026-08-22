"""
Drives the Axum agent stack.

This is the primary runner that orchestrates Moira → Kratos → Daemons → Delphi.
It configures the provider, creates the agents, and runs the Fate's Loop.
"""
import json
import time
import os
from typing import Optional, Dict

from axum.agents.moira import MoiraAgent, DomainPrinciples, run_moira_init
from axum.agents.kratos import KratosAgent
from axum.eventlogging.event_log import EventLog
from axum.run_matrix import DATASETS


def run_axum(
    config: Dict,
    goal: str,
    dataset_path: str,
    dataset_id: str,
    run_id: str,
    store=None,
    event_log: Optional[EventLog] = None,
) -> Dict:
    """
    Run the full Axum pipeline: Moira → Kratos → Daemons → Delphi.
    """
    from axum.llm_provider import OllamaProvider
    from axum.model_config import get_model_config

    model_tag = config.get("model_tag", "gemma4:31b-cloud")
    endpoint = config.get("endpoint", "https://ollama.com")
    api_key = config.get("api_key", "")
    concurrency_cap = config.get("concurrency_cap", 3)
    total_daemon_target = config.get("total_daemon_target", 4)  # daemons per wave (0 = Kratos decides)
    python_timeout = config.get("python_timeout", 300)

    # Get per-model configuration (thinking level, context window, timeout)
    model_cfg = get_model_config(model_tag)
    provider = OllamaProvider(
        model=model_tag,
        endpoint=endpoint,
        api_key=api_key,
        num_ctx=model_cfg.num_ctx,
        thinking_level=model_cfg.thinking_level,
        timeout=model_cfg.timeout,
    )

    # Read COMMANDMENTS.md
    commandments_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "COMMANDMENTS.md")
    with open(commandments_path) as f:
        commandments = f.read()

    working_dir = os.path.join(os.path.abspath(config.get("output_dir", "results")), run_id)
    os.makedirs(working_dir, exist_ok=True)

    # Copy the dataset CSV into the working directory so daemons can find it.
    # Daemons run Python with cwd=working_dir and look for the CSV there.
    ds_info = DATASETS.get(dataset_id, {})
    ds_dir = ds_info.get("csv_dir", f"datasets/{dataset_id}")
    axum_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ds_abs = os.path.join(axum_root, ds_dir)
    if os.path.isdir(ds_abs):
        csvs = [f for f in os.listdir(ds_abs) if f.endswith('.csv')]
        if csvs:
            import shutil
            src = os.path.join(ds_abs, csvs[0])
            dst = os.path.join(working_dir, csvs[0])
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
            os.chmod(dst, 0o644)
    # Also copy COMMANDMENTS.md
    cmd_src = os.path.join(axum_root, "COMMANDMENTS.md")
    cmd_dst = os.path.join(working_dir, "COMMANDMENTS.md")
    if os.path.exists(cmd_src) and not os.path.exists(cmd_dst):
        shutil.copy2(cmd_src, cmd_dst)
        os.chmod(cmd_dst, 0o644)

    if event_log:
        event_log.set_context(run_id, dataset_id)
        event_log.run_started("axum", model_tag, dataset_id, f"concurrency={concurrency_cap}")

    start_time = time.time()

    try:
        # Step 1: Moira initializes domain principles
        if event_log:
            event_log._emit("moira", "[initializing domain principles]")

        principles = run_moira_init(provider, goal, commandments)

        if event_log:
            event_log.moira_initialized(principles.domain_specific[:200])

        # Log Moira init call
        if store:
            store.insert_agent_call(
                run_id=run_id,
                agent_role="moira",
                sequence_index=0,
                input_tokens=provider.total_input_tokens,
                output_tokens=provider.total_output_tokens,
                status="success",
            )

        # Step 2: Create Moira agent for ongoing check-ins
        moira = MoiraAgent(provider, goal, principles)

        # Step 3: Initial Moira check-in
        before_tokens = provider.total_input_tokens + provider.total_output_tokens
        verdict, updated_principles, _ = moira.check_alignment(
            f"Starting analysis of: {goal}\n\nDomain principles created. Ready to begin."
        )
        after_tokens = provider.total_input_tokens + provider.total_output_tokens

        if store:
            store.insert_agent_call(
                run_id=run_id,
                agent_role="moira",
                sequence_index=1,
                input_tokens=after_tokens - before_tokens,
                output_tokens=0,
                status="success",
            )

        if event_log:
            event_log.kratos_check_moira(verdict)

        if verdict == "CLOSE":
            return {
                "final_answer": "Goal already satisfied before analysis began.",
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "status": "completed",
                "duration_s": time.time() - start_time,
            }

        principles = updated_principles

        # Step 4: Create Kratos and run the working loop
        kratos = KratosAgent(
            provider=provider,
            session_id=run_id,
            goal=goal,
            principles=principles,
            moira=moira,
            working_dir=working_dir,
            store=store,
            event_log=event_log,
            concurrency_cap=concurrency_cap,
            max_daemons=total_daemon_target,
            python_timeout=python_timeout,
        )

        final_answer = kratos.run()

        duration = time.time() - start_time
        total_in = provider.total_input_tokens
        total_out = provider.total_output_tokens

        # Compute cost
        from axum.pricing import compute_cost
        cost = compute_cost(model_tag, total_in, total_out)

        if event_log:
            event_log.run_completed(total_in, total_out, duration)

        return {
            "final_answer": final_answer,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_cost_usd": cost,
            "status": "completed",
            "duration_s": duration,
        }

    except Exception as e:
        duration = time.time() - start_time
        # Even on failure, report the tokens that were actually consumed
        total_in = getattr(provider, 'total_input_tokens', 0) if 'provider' in dir() else 0
        total_out = getattr(provider, 'total_output_tokens', 0) if 'provider' in dir() else 0
        if event_log:
            event_log.run_failed(str(e))
        return {
            "final_answer": "",
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "status": "failed",
            "error": str(e),
            "duration_s": duration,
        }
