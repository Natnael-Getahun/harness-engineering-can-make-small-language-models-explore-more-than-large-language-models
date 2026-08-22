#!/usr/bin/env python3
"""Integration tests. Run from the repo root."""
import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

passed = 0
failed = 0

def test(name, fn):
    global passed, failed
    try:
        fn()
        print(f"  PASS: {name}")
        passed += 1
    except Exception as e:
        print(f"  FAIL: {name}: {e}")
        failed += 1

print("=== Test 1: Imports ===")
def t_imports():
    from axum.db.store import Store
    from axum.eventlogging.event_log import EventLog
    from axum.agents.moira import MoiraAgent, DomainPrinciples, run_moira_init
    from axum.agents.delphi import consult_delphi, DelphiResponse
    from axum.agents.daemon import DaemonTask, DaemonReport, run_daemon, parse_daemon_report, execute_python
    from axum.agents.kratos import KratosAgent
    from axum.run_matrix import generate_full_matrix, get_summary, DATASETS
    from axum.taxonomy.move_schema import extract_moves_static, ALL_MOVES, resolve_synonym
    from axum.llm_provider import OllamaProvider
test("All imports", t_imports)

print("=== Test 2: Run Matrix ===")
def t_run_matrix():
    from axum.run_matrix import generate_full_matrix, get_summary
    cells = generate_full_matrix()
    summary = get_summary(cells)
    assert summary["total"] == 255, f"Expected 255, got {summary['total']}"
    assert summary["by_arm"]["A"] == 135
    assert summary["by_arm"]["B"] == 60
    assert summary["by_arm"]["C"] == 60
    print(f"    {summary['total']} cells: A={summary['by_arm']['A']}, B={summary['by_arm']['B']}, C={summary['by_arm']['C']}")
test("Run matrix 255 cells", t_run_matrix)

print("=== Test 3: Store ===")
def t_store():
    from axum.db.store import Store
    db_path = os.path.join(tempfile.mkdtemp(), "test.db")
    s = Store(db_path)
    rid = s.create_run("axum", "gemma4:31b-cloud", "framingham", 0, concurrency_cap=3, total_daemon_target=4)
    s.insert_daemon_lifecycle("d-1", rid, wave_index=0, concurrent_slot_index=0)
    eid = s.insert_code_execution(rid, "print(42)", daemon_id="d-1", execution_status="success")
    s.insert_move(rid, "descriptive_statistics", daemon_id="d-1", source_execution_id=eid)
    s.insert_agent_call(rid, "kratos", 0, input_tokens=100, output_tokens=50, latency_ms=2000)
    s.insert_compaction(rid, "kratos", context_length_before=18400, context_length_after=6200)
    s.insert_network_event(rid, "timeout", retry_attempt=1)
    s.complete_daemon_lifecycle("d-1", "return_condition_met", turns_to_completion=5)
    s.complete_run(rid, "completed", 100, 50)
    run = s.get_run(rid)
    assert run["status"] == "completed"
    assert run["total_input_tokens"] == 100
    moves = s.get_unique_moves_for_run(rid)
    assert len(moves) == 1
    assert moves[0] == "descriptive_statistics"
    curve = s.coverage_over_time(rid)
    assert len(curve) == 1
    assert curve[0]["cumulative_unique"] == 1
    breakdown = s.token_breakdown_by_role(rid)
    assert len(breakdown) == 1
    err_rate = s.execution_error_rate(rid)
    assert err_rate["rate"] == 0.0
    s.close()
    os.unlink(db_path)
test("Store full lifecycle", t_store)

print("=== Test 4: Move Extraction ===")
def t_moves():
    from axum.taxonomy.move_schema import extract_moves_static, resolve_synonym
    code = (
        "import pandas as pd\n"
        "import numpy as np\n"
        "from scipy import stats\n"
        "from sklearn.linear_model import LinearRegression\n"
        "import matplotlib.pyplot as plt\n"
        "df = pd.read_csv('data.csv')\n"
        "print(df.describe())\n"
        "df.hist()\n"
        "plt.show()\n"
        "model = LinearRegression()\n"
        "model.fit(X, y)\n"
    )
    moves = extract_moves_static(code)
    assert "data_loading/read_csv" in moves, f"Missing data_loading/read_csv in {moves}"
    assert "eda/summary_statistics" in moves
    assert "reporting/results_display" in moves
    assert "environment/library_import" in moves
    print(f"    Extracted {len(moves)} moves: {moves}")
    # Entity resolution
    assert resolve_synonym("outlier detection") == "outlier_detection_statistical"
    assert resolve_synonym("summary stats") == "summary_statistics"
    assert resolve_synonym("model fitting") == "model_fitting"
test("Move extraction + entity resolution", t_moves)

print("=== Test 5: Report Parsing ===")
def t_report():
    from axum.agents.daemon import parse_daemon_report
    fake = [{
        "role": "assistant",
        "content": (
            "=== COMPLETION REPORT ===\n"
            "WHAT IT DID:\nLoaded the dataset and computed summary statistics.\n\n"
            "HOW IT DID IT:\nUsed pandas describe() for numerical summaries.\n\n"
            "WHAT IT FOUND:\nThe mean MPG is 20.09. There are 32 cars. Cylinders range from 4 to 8.\n\n"
            "WHAT COULD NOT RESOLVE:\nNone — all questions answered.\n\n"
            "ANSWER:\n20.09\n\n"
            "CODE SECTION:\nnone\n\n"
            "CHARTS GENERATED:\nnone\n"
            "=== END REPORT ==="
        )
    }]
    report = parse_daemon_report(fake)
    assert report.is_complete(), "Report should be complete"
    assert report.answer == "20.09", f"Expected '20.09', got '{report.answer}'"
    assert "mean MPG" in report.what_it_found
    assert "Loaded" in report.what_it_did
    assert "pandas" in report.how_it_did_it
    formatted = report.format_for_kratos()
    assert "DAEMON REPORT:" in formatted
    assert "20.09" in formatted
test("Daemon report parsing", t_report)

print("=== Test 6: Event Log ===")
def t_eventlog():
    from axum.eventlogging.event_log import EventLog
    log_path = os.path.join(tempfile.mkdtemp(), "test.log")
    log = EventLog(log_path, "run_abc", "framingham")
    log.kratos_decision("Starting analysis")
    log.kratos_launch_daemon("d-1", "Check missing values", 0, 0)
    log.daemon_started("d-1", 0, 0)
    log.daemon_executed("d-1", 14, "success", 400)
    log.daemon_moves("d-1", ["missing_value_check", "dtype_audit"])
    log.daemon_completed("d-1", "return_condition_met", 5)
    log.llm_call("kratos", 1200, 340, 2000)
    log.context_compaction("kratos", 18400, 6200)
    log.run_completed(100, 50, 12.5)
    log.close()
    with open(log_path) as f:
        lines = f.readlines()
    assert len(lines) >= 8, f"Expected >= 8 log lines, got {len(lines)}"
    # Check format: [HH:MM:SS][run_id][dataset]...
    for line in lines:
        assert line.startswith("["), f"Bad log format: {line[:50]}"
    print(f"    {len(lines)} structured log lines written")
    os.unlink(log_path)
test("Event log structured output", t_eventlog)

print("=== Test 7: Delphi Parsing ===")
def t_delphi():
    from axum.agents.delphi import _parse_delphi_response
    text = (
        "SCENARIOS:\n"
        "1. Use linear regression for baseline modeling\n"
        "   Pros: Simple, interpretable, fast\n"
        "   Cons: Assumes linearity, sensitive to outliers\n"
        "   Basis: Standard statistical practice for continuous outcomes\n\n"
        "2. Use gradient boosting for predictive modeling\n"
        "   Pros: Captures non-linear relationships, handles interactions\n"
        "   Cons: Less interpretable, requires tuning\n"
        "   Basis: Modern ML best practices for tabular data\n\n"
        "RATIONALE: These two scenarios represent the interpretability-accuracy tradeoff.\n\n"
        "TRADEOFFS: Linear regression gives transparency; gradient boosting gives performance."
    )
    resp = _parse_delphi_response(text)
    assert len(resp.scenarios) == 2, f"Expected 2 scenarios, got {len(resp.scenarios)}"
    assert resp.scenarios[0].description == "Use linear regression for baseline modeling"
    assert resp.scenarios[0].pros == "Simple, interpretable, fast"
    assert resp.scenarios[1].description == "Use gradient boosting for predictive modeling"
    assert "transparency" in resp.tradeoffs.lower()
    assert "tradeoff" in resp.rationale.lower()
test("Delphi response parsing", t_delphi)

print("=== Test 8: Python Execution ===")
def t_python_exec():
    from axum.agents.daemon import execute_python
    r = execute_python("print(2 + 2)", os.getcwd())
    assert r["stdout"].strip() == "4"
    assert r["exit_code"] == 0
    assert r["status"] == "success"
    r2 = execute_python("raise ValueError('test')", os.getcwd())
    assert r2["exit_code"] != 0
    assert r2["status"] == "error"
    r3 = execute_python("import time; time.sleep(60)", os.getcwd(), timeout_seconds=1)
    assert r3["status"] == "timeout"
test("Python execution", t_python_exec)

print("=== Test 9: Ollama Provider ===")
def t_provider():
    from axum.llm_provider import OllamaProvider
    p = OllamaProvider(model="gemma4:31b-cloud", endpoint="https://ollama.com")
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2+2?"},
    ]
    tools = [{
        "type": "function",
        "function": {
            "name": "python_exec",
            "description": "Execute Python code",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }]
    # Don't actually call the API
    built = p._build_messages(messages)
    assert len(built) == 2
    assert built[0]["role"] == "system"
    assert built[1]["role"] == "user"
    built_tools = p._build_tools(tools)
    assert len(built_tools) == 1
    assert built_tools[0]["function"]["name"] == "python_exec"
test("Ollama provider request building", t_provider)

print("=== Test 10: Agent Data Classes ===")
def t_dataclasses():
    from axum.agents.daemon import DaemonTask, DaemonReport
    task = DaemonTask(
        task="Check for missing values",
        motivation="Understanding data completeness",
        return_condition="When you can characterize the missingness pattern",
        principles="Follow COMMANDMENTS principle VII",
    )
    assert task.task == "Check for missing values"
    assert task.return_condition.startswith("When you can characterize")
    report = DaemonReport()
    assert not report.is_complete()
    report.what_it_found = "15% of values missing in column X"
    assert report.is_complete()
    formatted = report.format_for_kratos()
    assert "DAEMON REPORT:" in formatted
test("Agent data classes", t_dataclasses)

print(f"\n{'='*40}")
print(f"RESULTS: {passed} passed, {failed} failed")
print(f"{'='*40}")
sys.exit(1 if failed else 0)
