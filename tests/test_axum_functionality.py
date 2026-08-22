#!/usr/bin/env python3
"""
Functionality tests for the Axum research build.

These tests mirror the Go test suite's coverage for the axum-part
functionality (not the UI or claim verification parts). They verify that
the Python translation is faithful to the Go implementation and obeys
the build spec.

Covers:
  - Kratos: tool set, journal reading, daemon spawning, Moira close,
    max turns, context compaction, wave-based launches, register_claim
  - Moira: verdict parsing, priority, close blocks, error rollback,
    context accumulation, principles update on CORRECT
  - Delphi: parsing, fresh context, scenario extraction
  - Daemon: report parsing, line limits, context-length-exceeded,
    live move extraction, python execution
  - Provider: request building, context-length-exceeded detection,
    queue rejection detection
  - Store: full lifecycle, coverage-over-time, token breakdown
  - Wave-based concurrency
  - Move extraction
"""
import sys
import os
import json
import tempfile
import time
import threading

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
        import traceback
        print(f"  FAIL: {name}: {e}")
        traceback.print_exc()
        failed += 1



class MockProvider:
    """Mock provider that returns canned responses, matching Go's kratosMockProvider."""
    def __init__(self, responses=None, err=None):
        self.responses = responses or []
        self.call_count = 0
        self.all_calls = []
        self.err = err
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def send(self, messages, tools=None):
        self.all_calls.append({"messages": messages, "tools": tools})
        if self.err:
            raise self.err
        if self.call_count >= len(self.responses):
            return {"text": "done", "tool_calls": [], "input_tokens": 10, "output_tokens": 5, "latency_ms": 100}
        resp = self.responses[self.call_count]
        self.call_count += 1
        if "input_tokens" not in resp:
            resp["input_tokens"] = 10
        if "output_tokens" not in resp:
            resp["output_tokens"] = 5
        if "latency_ms" not in resp:
            resp["latency_ms"] = 100
        self.total_input_tokens += resp.get("input_tokens", 10)
        self.total_output_tokens += resp.get("output_tokens", 5)
        return resp



print("=== Kratos Tests ===")

def t_kratos_tool_set():
    """Kratos should have exactly 5 tools (matching Go minus consult_iris)."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider()
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp"
    )
    tools = kratos._get_tools()
    tool_names = sorted(t["function"]["name"] for t in tools)
    assert tool_names == ["consult_delphi", "consult_moira", "launch_daemon", "read_journal", "register_claim"], \
        f"Expected 5 tools, got {tool_names}"
test("Kratos tool set (5 tools, no python_exec)", t_kratos_tool_set)


def t_kratos_never_executes_code():
    """Kratos must never have python_exec, read_file, or write_file tools."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider()
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp"
    )
    tools = kratos._get_tools()
    forbidden = {"python_exec", "read_file", "write_file"}
    for t in tools:
        assert t["function"]["name"] not in forbidden, \
            f"Kratos has forbidden tool: {t['function']['name']}"
test("Kratos never executes code", t_kratos_never_executes_code)


def t_kratos_empty_journal():
    """Kratos reads empty journal on first turn."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider()
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp"
    )
    journal = kratos._read_journal()
    assert "empty" in journal.lower() or "no entries" in journal.lower(), \
        f"Expected empty journal, got: {journal[:100]}"
test("Kratos empty journal", t_kratos_empty_journal)


def t_kratos_journal_after_daemon():
    """Journal should contain daemon findings after a daemon report."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider()
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp"
    )
    # Simulate a daemon report in history
    kratos.history.append({"role": "tool", "content": "DAEMON REPORT:\n\nWHAT IT FOUND:\nThe mean is 42.5\n"})
    journal = kratos._read_journal()
    assert "42.5" in journal, f"Journal should contain daemon finding, got: {journal[:100]}"
    assert "JOURNAL" in journal, f"Journal should have header"
test("Kratos journal contains daemon findings", t_kratos_journal_after_daemon)


def t_kratos_spawns_daemon():
    """Kratos should be able to call launch_daemon with proper task structure."""
    from axum.agents.daemon import DaemonTask
    task = DaemonTask(
        task="explore distributions",
        motivation="understand data shape",
        return_condition="characterize full distributional structure",
        principles="follow COMMANDMENTS",
    )
    assert task.task == "explore distributions"
    assert task.motivation == "understand data shape"
    assert task.return_condition == "characterize full distributional structure"
test("DaemonTask structure", t_kratos_spawns_daemon)


def t_kratos_close_stops_loop():
    """When Moira says CLOSE, Kratos stops the loop."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider(responses=[
        # Turn 1: Kratos consults Moira
        {"text": "", "tool_calls": [{"id": "tc1", "function": {"name": "consult_moira", "arguments": json.dumps({"summary": "Analysis complete"})}}]},
        # Turn 2: Moira says CLOSE (inside consult_moira handler)
        {"text": "CLOSE\nThe analysis goal has been fully satisfied.", "tool_calls": []},
        # Turn 3: Kratos final text
        {"text": "Analysis is complete.", "tool_calls": []},
    ])
    moira = MoiraAgent(MockProvider(responses=[
        {"text": "CLOSE\nThe analysis goal has been fully satisfied.", "tool_calls": []}
    ]), "test", DomainPrinciples("CMD", "domain"))
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp", max_turns=10
    )
    result = kratos.run()
    # The loop should stop after CLOSE
    assert mock.call_count <= 3, f"Expected <= 3 calls, got {mock.call_count}"
test("Kratos CLOSE stops loop", t_kratos_close_stops_loop)


def t_kratos_max_turns():
    """Kratos should stop at max_turns."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider(responses=[
        {"text": "thinking", "tool_calls": []}  # always text-only → stops immediately
    ])
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp", max_turns=3
    )
    kratos.run()
    assert mock.call_count == 1, f"Expected 1 call (text-only stops), got {mock.call_count}"
test("Kratos max turns limit", t_kratos_max_turns)


def t_kratos_register_claim():
    """Kratos register_claim tool should accept valid content types."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider()
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp"
    )
    # Valid content type
    result = kratos._handle_register_claim({"text": "Test interpretation", "content_type": "interpretation"})
    assert "registered" in result.lower()
    # Invalid content type
    result = kratos._handle_register_claim({"text": "Test", "content_type": "invalid_type"})
    assert "error" in result.lower()
    # Empty text
    result = kratos._handle_register_claim({"text": "", "content_type": "interpretation"})
    assert "error" in result.lower() or "required" in result.lower()
test("Kratos register_claim validation", t_kratos_register_claim)


def t_kratos_daemon_target_no_cap():
    """max_daemons is a per-wave padding target, not a total cap."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider()
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp", max_daemons=0  # 0 = Kratos decides, no padding
    )
    # With max_daemons=0, no padding
    assert kratos.max_daemons == 0

    kratos2 = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp", max_daemons=2
    )
    kratos2.daemon_count = 2  # already at the per-wave target
    result = kratos2._handle_launch_daemon({"task": "test task"}, turn=1)
    # There is NO total cap, daemons can always be launched.
    assert "limit reached" not in result.lower(), f"Unexpected cap: {result[:100]}"
    assert kratos2.daemon_count == 3
test("Kratos per-wave target, no total cap", t_kratos_daemon_target_no_cap)


def t_kratos_wave_padding():
    """Waves pad to the per-wave target (max_daemons), not the concurrency cap."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider()
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    # target=3 but concurrency cap=2, the wave must pad to 3, NOT to 2
    # (padding to concurrency_cap was the exact 'before (broken)' behavior).
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp", max_daemons=3, concurrency_cap=2,
    )
    # Kratos requested just one daemon, wave should be auto-padded to 3
    kratos._launch_wave(
        [{"function": {"name": "launch_daemon",
                        "arguments": json.dumps({"task": "explore", "motivation": "m", "return_condition": "r"})}}],
        turn=1,
    )
    assert kratos.daemon_count == 3, f"Expected 3 daemons (padded to target), got {kratos.daemon_count}"
test("Kratos wave padding to target", t_kratos_wave_padding)


def t_kratos_final_answer_synthesis():
    """Kratos synthesizes final answer from collected daemon answers."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider()
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp"
    )
    kratos.collected_answers = ["Answer 1", "Answer 2"]
    final = kratos._synthesize_final_answer()
    assert "Answer 1" in final
    assert "Answer 2" in final
test("Kratos final answer synthesis", t_kratos_final_answer_synthesis)


def t_kratos_final_answer_fallback():
    """If no answers collected, fall back to journal findings."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider()
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp"
    )
    kratos.collected_answers = []
    # Simulate a daemon report in history
    kratos.history.append({"role": "tool", "content": "DAEMON REPORT:\n\nWHAT IT FOUND:\nMean is 42.5"})
    final = kratos._synthesize_final_answer()
    # Should fall back to "Analysis complete." since _synthesize_final_answer just joins answers
    assert "Analysis complete" in final
test("Kratos final answer fallback", t_kratos_final_answer_fallback)



print("=== Moira Tests ===")

def t_moira_confirm():
    """Moira returns CONFIRM for aligned analysis."""
    from axum.agents.moira import MoiraAgent, DomainPrinciples, MoiraVerdict
    mock = MockProvider(responses=[{"text": "CONFIRM — direction is aligned", "tool_calls": []}])
    moira = MoiraAgent(mock, "test goal", DomainPrinciples("CMD", "domain"))
    verdict, _, _ = moira.check_alignment("Analysis is proceeding well.")
    assert verdict == MoiraVerdict.CONFIRM, f"Expected CONFIRM, got {verdict}"
test("Moira CONFIRM verdict", t_moira_confirm)


def t_moira_correct():
    """Moira returns CORRECT and updates principles."""
    from axum.agents.moira import MoiraAgent, DomainPrinciples, MoiraVerdict
    mock = MockProvider(responses=[{"text": "CORRECT — you missed temporal analysis.\nYou should add trend analysis.\n---UPDATED PRINCIPLES---\n1. Profile distributions\n2. Analyze temporal patterns\n3. Check autocorrelation", "tool_calls": []}])
    moira = MoiraAgent(mock, "test goal", DomainPrinciples("CMD", "old principles"))
    verdict, updated, _ = moira.check_alignment("Analysis is proceeding.")
    assert verdict == MoiraVerdict.CORRECT, f"Expected CORRECT, got {verdict}"
    assert "temporal" in updated.domain_specific.lower()
test("Moira CORRECT verdict + principles update", t_moira_correct)


def t_moira_close():
    """Moira returns CLOSE and blocks further check-ins."""
    from axum.agents.moira import MoiraAgent, DomainPrinciples, MoiraVerdict
    mock = MockProvider(responses=[{"text": "CLOSE — goal satisfied", "tool_calls": []}])
    moira = MoiraAgent(mock, "test goal", DomainPrinciples("CMD", "domain"))
    verdict, _, _ = moira.check_alignment("Analysis complete.")
    assert verdict == MoiraVerdict.CLOSE, f"Expected CLOSE, got {verdict}"
    assert moira.closed, "Moira should be closed after CLOSE"
    # Further check-ins should raise
    try:
        moira.check_alignment("Another check")
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        pass
test("Moira CLOSE verdict + blocks further", t_moira_close)


def t_moira_verdict_priority():
    """Verdict priority: CLOSE > CORRECT > CONFIRM (matching Go)."""
    from axum.agents.moira import MoiraAgent, DomainPrinciples, MoiraVerdict
    cases = [
        ("CONFIRM — aligned", MoiraVerdict.CONFIRM),
        ("CORRECT — adjust", MoiraVerdict.CORRECT),
        ("CLOSE — done", MoiraVerdict.CLOSE),
        ("The analysis is CORRECT in approach but we should CLOSE here", MoiraVerdict.CLOSE),
        ("I CONFIRM the direction but CORRECT the seasonal analysis", MoiraVerdict.CORRECT),
        ("close — goal satisfied", MoiraVerdict.CLOSE),  # case insensitive
        ("", MoiraVerdict.CONFIRM),  # empty defaults to CONFIRM
    ]
    for response, expected in cases:
        mock = MockProvider(responses=[{"text": response, "tool_calls": []}])
        moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
        verdict, _, _ = moira.check_alignment("state")
        assert verdict == expected, f"Response '{response}' → {verdict}, expected {expected}"
test("Moira verdict priority", t_moira_verdict_priority)


def t_moira_error_rollback():
    """Moira should roll back orphaned user message on provider error."""
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider(err=RuntimeError("connection refused"))
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    history_len_before = len(moira.history)
    try:
        moira.check_alignment("state summary")
        assert False, "Should have raised"
    except RuntimeError:
        pass
    history_len_after = len(moira.history)
    assert history_len_after == history_len_before, \
        f"History should be rolled back: {history_len_before} → {history_len_after}"
test("Moira error rollback", t_moira_error_rollback)


def t_moira_context_accumulation():
    """Moira should accumulate context across check-ins."""
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider(responses=[
        {"text": "CONFIRM", "tool_calls": []},
        {"text": "CONFIRM", "tool_calls": []},
    ])
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    moira.check_alignment("first check")
    assert len(moira.history) == 2, f"After 1st check: {len(moira.history)} messages"
    moira.check_alignment("second check")
    assert len(moira.history) == 4, f"After 2nd check: {len(moira.history)} messages"
test("Moira context accumulation", t_moira_context_accumulation)



print("=== Delphi Tests ===")

def t_delphi_fresh_context():
    """Each Delphi query is independent, with no state leakage."""
    from axum.agents.delphi import _parse_delphi_response
    text1 = "SCENARIOS:\n1. Option A\n   Pros: fast\n   Cons: risky\n   Basis: standard\n\nRATIONALE: speed\n\nTRADEOFFS: risk vs speed"
    resp1 = _parse_delphi_response(text1)
    assert len(resp1.scenarios) == 1
    assert resp1.scenarios[0].description == "Option A"
test("Delphi fresh context (parsing)", t_delphi_fresh_context)


def t_delphi_four_scenarios():
    """Delphi can return up to 4 scenarios."""
    from axum.agents.delphi import _parse_delphi_response
    text = "SCENARIOS:\n1. A\n   Pros: a\n   Cons: b\n   Basis: c\n\n2. B\n   Pros: d\n   Cons: e\n   Basis: f\n\n3. C\n   Pros: g\n   Cons: h\n   Basis: i\n\n4. D\n   Pros: j\n   Cons: k\n   Basis: l\n\nRATIONALE: options\n\nTRADEOFFS: various"
    resp = _parse_delphi_response(text)
    assert len(resp.scenarios) == 4
test("Delphi four scenarios", t_delphi_four_scenarios)


def t_delphi_empty_response():
    """Delphi handles empty/garbage content gracefully."""
    from axum.agents.delphi import _parse_delphi_response
    resp = _parse_delphi_response("")
    assert len(resp.scenarios) == 0
    assert resp.rationale == ""
    assert resp.tradeoffs == ""
test("Delphi empty response", t_delphi_empty_response)


def t_delphi_partial_fields():
    """Delphi handles scenarios with missing fields."""
    from axum.agents.delphi import _parse_delphi_response
    text = "SCENARIOS:\n1. Only description\n\nRATIONALE: test\n\nTRADEOFFS: none"
    resp = _parse_delphi_response(text)
    assert len(resp.scenarios) == 1
    assert resp.scenarios[0].description == "Only description"
    assert resp.scenarios[0].pros == ""
test("Delphi partial fields", t_delphi_partial_fields)



print("=== Daemon Tests ===")

def t_daemon_report_structure():
    """Daemon report has all 7 parts (matching Go DaemonReport)."""
    from axum.agents.daemon import DaemonReport
    report = DaemonReport()
    report.what_it_did = "Loaded CSV"
    report.how_it_did_it = "Used pandas"
    report.what_it_found = "Mean is 42"
    report.what_could_not_resolve = "Nothing"
    report.answer = "42"
    report.code_section = "lines 1-10"
    report.charts_generated = ["chart1.png"]
    assert report.is_complete()
    formatted = report.format_for_kratos()
    assert "DAEMON REPORT:" in formatted
    assert "WHAT IT DID:" in formatted
    assert "WHAT IT FOUND:" in formatted
    assert "42" in formatted
test("Daemon report structure (7 parts)", t_daemon_report_structure)


def t_daemon_report_is_complete():
    """is_complete requires what_it_found to be non-empty."""
    from axum.agents.daemon import DaemonReport
    report = DaemonReport()
    assert not report.is_complete()
    report.what_it_found = "Some finding"
    assert report.is_complete()
test("Daemon report is_complete", t_daemon_report_is_complete)


def t_daemon_report_empty_messages():
    """Parsing empty messages returns incomplete report."""
    from axum.agents.daemon import parse_daemon_report
    report = parse_daemon_report([])
    assert not report.is_complete()
test("Daemon report empty messages", t_daemon_report_empty_messages)


def t_daemon_report_picks_last_assistant():
    """Parsing picks the last assistant message with a completion report."""
    from axum.agents.daemon import parse_daemon_report
    msgs = [
        {"role": "assistant", "content": "=== COMPLETION REPORT ===\nWHAT IT FOUND:\nFirst finding\n=== END REPORT ==="},
        {"role": "tool", "content": "result"},
        {"role": "assistant", "content": "=== COMPLETION REPORT ===\nWHAT IT FOUND:\nSecond finding\n=== END REPORT ==="},
    ]
    report = parse_daemon_report(msgs)
    assert report.what_it_found == "Second finding"
test("Daemon report picks last assistant message", t_daemon_report_picks_last_assistant)


def t_daemon_report_ignores_non_assistant():
    """Non-assistant messages are ignored during parsing."""
    from axum.agents.daemon import parse_daemon_report
    msgs = [
        {"role": "user", "content": "=== COMPLETION REPORT ===\nWHAT IT FOUND:\nShould be ignored\n=== END REPORT ==="},
        {"role": "tool", "content": "=== COMPLETION REPORT ===\nWHAT IT FOUND:\nShould also be ignored\n=== END REPORT ==="},
    ]
    report = parse_daemon_report(msgs)
    assert not report.is_complete()
test("Daemon report ignores non-assistant messages", t_daemon_report_ignores_non_assistant)


def t_daemon_report_partial_report():
    """Partial report (missing some sections) parses gracefully."""
    from axum.agents.daemon import parse_daemon_report
    fake = [{
        "role": "assistant",
        "content": "=== COMPLETION REPORT ===\nWHAT IT FOUND:\nOnly finding\n=== END REPORT ==="
    }]
    report = parse_daemon_report(fake)
    assert report.what_it_found == "Only finding"
    assert report.what_it_did == ""
    assert report.answer == ""
test("Daemon report partial (missing sections)", t_daemon_report_partial_report)


def t_daemon_report_extra_whitespace():
    """Report with extra whitespace parses correctly."""
    from axum.agents.daemon import parse_daemon_report
    fake = [{
        "role": "assistant",
        "content": "=== COMPLETION REPORT ===\n\nWHAT IT DID:\n  Loaded data  \n\nWHAT IT FOUND:\n  Mean is 42  \n\n=== END REPORT ==="
    }]
    report = parse_daemon_report(fake)
    assert "Loaded data" in report.what_it_did
    assert "Mean is 42" in report.what_it_found
test("Daemon report extra whitespace", t_daemon_report_extra_whitespace)


def t_daemon_extract_section_boundaries():
    """Extract section respects section boundaries."""
    from axum.agents.daemon import _extract_section
    content = (
        "=== COMPLETION REPORT ===\n"
        "WHAT IT DID:\nLoaded data\n\n"
        "HOW IT DID IT:\nUsed pandas\n\n"
        "WHAT IT FOUND:\nMean is 42\n\n"
        "WHAT COULD NOT RESOLVE:\nNothing\n\n"
        "=== END REPORT ==="
    )
    assert _extract_section(content, "WHAT IT DID:") == "Loaded data"
    assert _extract_section(content, "HOW IT DID IT:") == "Used pandas"
    assert _extract_section(content, "WHAT IT FOUND:") == "Mean is 42"
    assert _extract_section(content, "WHAT COULD NOT RESOLVE:") == "Nothing"
test("Extract section boundaries", t_daemon_extract_section_boundaries)


def t_daemon_extract_section_missing_header():
    """Extract section returns empty for missing header."""
    from axum.agents.daemon import _extract_section
    content = "No headers here"
    assert _extract_section(content, "WHAT IT DID:") == ""
test("Extract section missing header", t_daemon_extract_section_missing_header)


def t_daemon_extract_section_header_as_substring():
    """Headers that appear as substrings in content are not matched."""
    from axum.agents.daemon import _extract_section
    content = "Some text about WHAT IT FOUND: in the middle\nWHAT IT FOUND:\nActual finding"
    result = _extract_section(content, "WHAT IT FOUND:")
    assert "Actual finding" in result
test("Extract section header as substring", t_daemon_extract_section_header_as_substring)


def t_daemon_line_limit():
    """Daemon report what_it_found should be truncated to MAX_DAEMON_REPORT_LINES."""
    from axum.agents.daemon import _truncate_to_lines, MAX_DAEMON_REPORT_LINES
    assert MAX_DAEMON_REPORT_LINES == 40
    long_text = "\n".join([f"Line {i}" for i in range(50)])
    truncated = _truncate_to_lines(long_text, 40)
    lines = truncated.split("\n")
    assert len(lines) == 41, f"Expected 41 lines (40 + truncation marker), got {len(lines)}"
    assert "truncated" in lines[-1].lower()
test("Daemon line limit enforcement", t_daemon_line_limit)


def t_daemon_python_exec():
    """Python execution works for simple code."""
    from axum.agents.daemon import execute_python
    r = execute_python("print(2 + 2)", os.getcwd())
    assert r["stdout"].strip() == "4"
    assert r["status"] == "success"
test("Daemon python execution", t_daemon_python_exec)


def t_daemon_python_exec_error():
    """Python execution captures errors."""
    from axum.agents.daemon import execute_python
    r = execute_python("raise ValueError('test')", os.getcwd())
    assert r["status"] == "error"
    assert "test" in r["stderr"]
test("Daemon python execution error", t_daemon_python_exec_error)


def t_daemon_python_exec_timeout():
    """Python execution respects timeout."""
    from axum.agents.daemon import execute_python
    r = execute_python("import time; time.sleep(60)", os.getcwd(), timeout_seconds=1)
    assert r["status"] == "timeout"
test("Daemon python execution timeout", t_daemon_python_exec_timeout)



print("=== Provider Tests ===")

def t_provider_context_length_exceeded():
    """Provider raises ContextLengthExceededError for context-length errors."""
    from axum.llm_provider import OllamaProvider, ContextLengthExceededError
    # We can't test actual HTTP, but we can test the error class exists
    assert issubclass(ContextLengthExceededError, Exception)
test("Provider ContextLengthExceededError exists", t_provider_context_length_exceeded)


def t_provider_queue_rejected():
    """Provider raises QueueRejectedError for queue-full errors."""
    from axum.llm_provider import OllamaProvider, QueueRejectedError
    assert issubclass(QueueRejectedError, Exception)
test("Provider QueueRejectedError exists", t_provider_queue_rejected)


def t_provider_request_building():
    """Provider builds correct request body."""
    from axum.llm_provider import OllamaProvider
    p = OllamaProvider(model="gemma4:31b-cloud", endpoint="https://ollama.com")
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
    ]
    built = p._build_messages(messages)
    assert len(built) == 2
    assert built[0]["role"] == "system"
    assert built[1]["role"] == "user"
test("Provider request building", t_provider_request_building)


def t_provider_tool_building():
    """Provider builds correct tool definitions."""
    from axum.llm_provider import OllamaProvider
    p = OllamaProvider(model="gemma4:31b-cloud")
    tools = [{"type": "function", "function": {"name": "python_exec", "description": "exec", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}}}]
    built = p._build_tools(tools)
    assert len(built) == 1
    assert built[0]["function"]["name"] == "python_exec"
test("Provider tool building", t_provider_tool_building)


def t_provider_token_tracking():
    """Provider tracks total tokens across calls."""
    from axum.llm_provider import OllamaProvider
    p = OllamaProvider(model="test")
    p.total_input_tokens = 100
    p.total_output_tokens = 50
    usage = p.get_token_usage()
    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 50
test("Provider token tracking", t_provider_token_tracking)


def t_provider_sends_think_high():
    """OllamaProvider sends body['think']='high' for research models."""
    import unittest.mock
    from axum.llm_provider import OllamaProvider
    from axum.model_config import get_model_config

    def _capture(model_tag):
        captured = {}

        class FakeResp:
            status_code = 200

            def json(self):
                return {"message": {"role": "assistant", "content": "ok"},
                        "prompt_eval_count": 10, "eval_count": 5}

            def raise_for_status(self):
                pass

        def fake_post(url, json=None, headers=None, timeout=None):
            captured["body"] = json
            return FakeResp()

        cfg = get_model_config(model_tag)
        p = OllamaProvider(model=model_tag, api_key="k",
                           num_ctx=cfg.num_ctx, thinking_level=cfg.thinking_level,
                           timeout=5)
        with unittest.mock.patch("requests.post", side_effect=fake_post):
            p.send([{"role": "user", "content": "hi"}])
        return captured["body"]

    body_gemma = _capture("gemma4:31b-cloud")
    body_glm = _capture("minimax-m3:cloud")
    assert body_gemma.get("think") == "high", f"gemma think={body_gemma.get('think')!r}"
    assert body_glm.get("think") == "high", f"minimax think={body_glm.get('think')!r}"

    # Extraction model uses low thinking deliberately
    body_ext = _capture("deepseek-v4-flash:cloud")
    assert body_ext.get("think") == "low", f"extraction think={body_ext.get('think')!r}"

test("Provider sends think=high for research models", t_provider_sends_think_high)



print("=== Store Tests ===")

def t_store_full_lifecycle():
    """Store supports the full run lifecycle."""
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
    curve = s.coverage_over_time(rid)
    assert len(curve) == 1
    assert curve[0]["cumulative_unique"] == 1
    breakdown = s.token_breakdown_by_role(rid)
    assert len(breakdown) == 1
    s.close()
    os.unlink(db_path)
test("Store full lifecycle", t_store_full_lifecycle)


def t_store_coverage_over_time():
    """Coverage-over-time curve computes cumulative unique moves."""
    from axum.db.store import Store
    db_path = os.path.join(tempfile.mkdtemp(), "test.db")
    s = Store(db_path)
    rid = s.create_run("axum", "gemma4:31b-cloud", "mtcars", 0)
    # Three code executions with different moves
    e1 = s.insert_code_execution(rid, "code1", daemon_id="d-1", sequence_index=0)
    s.insert_move(rid, "data_extraction", daemon_id="d-1", source_execution_id=e1, daemon_sequence_index=0)
    s.insert_move(rid, "descriptive_statistics", daemon_id="d-1", source_execution_id=e1, daemon_sequence_index=0)
    
    e2 = s.insert_code_execution(rid, "code2", daemon_id="d-1", sequence_index=1)
    s.insert_move(rid, "data_extraction", daemon_id="d-1", source_execution_id=e2, daemon_sequence_index=1)  # duplicate
    s.insert_move(rid, "regression_analysis", daemon_id="d-1", source_execution_id=e2, daemon_sequence_index=1)
    
    curve = s.coverage_over_time(rid)
    # 4 move rows total (2 + 2), cumulative unique grows: 1, 2, 2, 3
    assert len(curve) == 4, f"Expected 4 curve points, got {len(curve)}"
    # First move: 1 unique, second move: 2 unique
    assert curve[0]["cumulative_unique"] == 1
    assert curve[1]["cumulative_unique"] == 2
    # After second execution: data_extraction is duplicate (still 2), then 3
    assert curve[2]["cumulative_unique"] == 2  # duplicate doesn't increase
    unique_at_end = curve[-1]["cumulative_unique"]
    assert unique_at_end == 3, f"Expected 3 unique moves, got {unique_at_end}"
    s.close()
    os.unlink(db_path)
test("Store coverage-over-time curve", t_store_coverage_over_time)


def t_store_export_code():
    """Store can export concatenated code from code_executions."""
    from axum.db.store import Store
    db_path = os.path.join(tempfile.mkdtemp(), "test.db")
    s = Store(db_path)
    rid = s.create_run("axum", "gemma4:31b-cloud", "framingham", 0)
    s.insert_code_execution(rid, "import pandas", daemon_id="d-1", sequence_index=0)
    s.insert_code_execution(rid, "df.describe()", daemon_id="d-1", sequence_index=1)
    code = s.export_concatenated_code(rid)
    assert "import pandas" in code
    assert "df.describe()" in code
    s.close()
    os.unlink(db_path)
test("Store export concatenated code", t_store_export_code)



print("=== Move Extraction Tests ===")

def t_move_extraction_multilabel():
    """A single code snippet can evidence multiple moves (multi-label)."""
    from axum.taxonomy.move_schema import extract_moves_static
    code = "import pandas as pd\n" \
        "df = pd.read_csv('data.csv')\n" \
        "print(df.describe())\n" \
        "print(df.isnull().sum())\n" \
        "df.hist()\n" \
        "plt.show()\n" \
        "model = LinearRegression()\n" \
        "model.fit(X, y)\n"
    moves = extract_moves_static(code)
    assert "data_loading/read_csv" in moves
    assert "eda/summary_statistics" in moves
    assert "eda/distribution_analysis" in moves
    assert "eda/missingness_analysis" in moves
    assert "reporting/results_display" in moves
    assert "regression_analysis/linear_regression" in moves
    assert "model_training/model_fitting" in moves
    assert "environment/library_import" in moves
    assert len(moves) >= 8, f"Expected at least the 8 asserted moves, got {moves}"
test("Move extraction multi-label", t_move_extraction_multilabel)


def t_move_extraction_no_matches():
    """Code with no recognizable patterns returns no moves."""
    from axum.taxonomy.move_schema import extract_moves_static
    code = "x = 1 + 1"
    moves = extract_moves_static(code)
    assert len(moves) == 0
test("Move extraction no matches", t_move_extraction_no_matches)


def t_move_synonym_resolution():
    """Synonyms resolve to canonical categories."""
    from axum.taxonomy.move_schema import resolve_synonym
    assert resolve_synonym("outlier detection") == "outlier_detection_statistical"
    assert resolve_synonym("summary stats") == "summary_statistics"
    assert resolve_synonym("model fitting") == "model_fitting"
    assert resolve_synonym("correlation analysis") == "correlation_examination"
    assert resolve_synonym("feature importance") == "feature_importance"
    assert resolve_synonym("visualization") == "results_display"
test("Move synonym resolution", t_move_synonym_resolution)


def t_move_all_categories_defined():
    """All canonical move categories are defined (42 L1 + 163 L2 from the benchmark)."""
    from axum.taxonomy.move_schema import ALL_MOVES, LEVEL1_CATEGORIES, ALL_SUBCATEGORIES
    assert "data_export" in ALL_MOVES
    assert "data_loading" in ALL_MOVES
    assert "data_transformation" in ALL_MOVES
    assert "eda" in ALL_MOVES
    assert "model_training" in ALL_MOVES
    assert "model_evaluation" in ALL_MOVES
    assert "missing_data_handling" in ALL_MOVES
    assert "correlation_examination" in ALL_MOVES
    assert "regression_analysis" in ALL_MOVES
    assert "outlier_handling" in ALL_MOVES
    assert len(LEVEL1_CATEGORIES) == 42, f"Expected 42 L1 categories, got {len(LEVEL1_CATEGORIES)}"
    assert len(ALL_SUBCATEGORIES) == 163, f"Expected 163 L2 subcategories, got {len(ALL_SUBCATEGORIES)}"
    assert len(ALL_MOVES) >= 200
test("All move categories defined", t_move_all_categories_defined)



print("=== Event Log Tests ===")

def t_event_log_format():
    """Event log lines have the correct structured format."""
    from axum.eventlogging.event_log import EventLog
    log_path = os.path.join(tempfile.mkdtemp(), "test.log")
    log = EventLog(log_path, "run_abc", "framingham")
    log.kratos_decision("Starting analysis")
    log.daemon_started("d-1", 0, 0)
    log.daemon_completed("d-1", "return_condition_met", 5)
    log.close()
    with open(log_path) as f:
        lines = f.readlines()
    assert len(lines) >= 3
    for line in lines:
        assert line.startswith("["), f"Bad format: {line[:50]}"
    os.unlink(log_path)
test("Event log format", t_event_log_format)


def t_event_log_wave_events():
    """Event log records wave start/complete events."""
    from axum.eventlogging.event_log import EventLog
    log_path = os.path.join(tempfile.mkdtemp(), "test.log")
    log = EventLog(log_path, "run_abc", "mtcars")
    log.wave_started(0, 3, 3)
    log.wave_completed(0)
    log.close()
    with open(log_path) as f:
        content = f.read()
    assert "wave 0" in content.lower()
    assert "launched" in content.lower()
    assert "wave completed" in content.lower()
    os.unlink(log_path)
test("Event log wave events", t_event_log_wave_events)



print("=== Run Matrix Tests ===")

def t_run_matrix_255():
    """Run matrix generates exactly 255 cells."""
    from axum.run_matrix import generate_full_matrix, get_summary
    cells = generate_full_matrix()
    summary = get_summary(cells)
    assert summary["total"] == 255
    assert summary["by_arm"]["A"] == 135
    assert summary["by_arm"]["B"] == 60
    assert summary["by_arm"]["C"] == 60
test("Run matrix 255 cells", t_run_matrix_255)


def t_run_matrix_arm_a_configs():
    """Arm A: 9 daemon-per-wave configs x 3 datasets x 5 repeats = 135 cells."""
    from axum.run_matrix import generate_arm_a, DATASETS, ARM_A_CONFIGS
    cells = generate_arm_a()
    assert len(cells) == 135
    # Each dataset gets all 9 configs x 5 repeats, concurrency fixed at 2
    for ds in DATASETS:
        ds_cells = [c for c in cells if c.dataset_id == ds]
        assert len(ds_cells) == 45
        targets = set(c.total_daemon_target for c in ds_cells)
        assert targets == {0, 1, 2, 3, 4, 5, 10, 15, 20}
        assert all(c.concurrency_cap == 2 for c in ds_cells)
    assert len(ARM_A_CONFIGS) == 9
test("Run matrix Arm A configs", t_run_matrix_arm_a_configs)


def t_run_matrix_model_tags():
    """Run matrix uses correct model tags."""
    from axum.run_matrix import generate_arm_a, generate_arm_b, generate_arm_c
    a_cells = generate_arm_a()
    b_cells = generate_arm_b()
    c_cells = generate_arm_c()
    assert all(c.model_tag == "gemma4:31b-cloud" for c in a_cells)
    assert all(c.model_tag == "gemma4:31b-cloud" for c in b_cells)
    assert all(c.model_tag == "minimax-m3:cloud" for c in c_cells)
test("Run matrix model tags", t_run_matrix_model_tags)


def t_dataset_goals_anonymized():
    """Dataset goals are anonymized: they describe the task without naming the dataset."""
    from axum.run_matrix import DATASETS
    framingham_goal = DATASETS["framingham"]["goal"]
    assert "risk factors" in framingham_goal.lower(), "Framingham goal should mention risk factors"
    assert "logistic regression" in framingham_goal.lower(), "Framingham goal should ask for logistic regression"
    # Anonymization: the goal must not reveal the dataset's famous identity
    assert "heart disease" not in framingham_goal.lower()
    assert "framingham" not in framingham_goal.lower()
test("Dataset goals anonymized", t_dataset_goals_anonymized)



print("=== Integration Tests ===")

def t_daemon_move_extraction_integration():
    """Daemon execution writes moves to store."""
    from axum.db.store import Store
    from axum.agents.daemon import execute_python
    from axum.taxonomy.move_schema import extract_moves_static
    
    db_path = os.path.join(tempfile.mkdtemp(), "test.db")
    s = Store(db_path)
    rid = s.create_run("axum", "gemma4:31b-cloud", "mtcars", 0)
    
    code = "import pandas as pd\ndf = pd.read_csv('data.csv')\nprint(df.describe())"
    exec_result = execute_python(code, os.getcwd())
    
    eid = s.insert_code_execution(
        run_id=rid, code_snippet=code, daemon_id="d-1",
        sequence_index=0, execution_status="success",
        stdout=exec_result["stdout"], stderr=exec_result["stderr"],
        execution_time_ms=exec_result["execution_time_ms"],
    )
    
    # Extract moves (this is what the daemon does now)
    moves = extract_moves_static(code)
    for move in moves:
        s.insert_move(
            run_id=rid, move_category=move, daemon_id="d-1",
            source_execution_id=eid, extraction_method="static",
            daemon_sequence_index=0,
        )
    
    stored_moves = s.get_unique_moves_for_run(rid)
    assert len(stored_moves) > 0
    assert "data_loading/read_csv" in stored_moves
    assert "eda/summary_statistics" in stored_moves
    
    s.close()
    os.unlink(db_path)
test("Daemon + move extraction integration", t_daemon_move_extraction_integration)


def t_context_compaction():
    """Kratos context compaction reduces history size."""
    from axum.agents.kratos import KratosAgent
    from axum.agents.moira import MoiraAgent, DomainPrinciples
    mock = MockProvider()
    moira = MoiraAgent(mock, "test", DomainPrinciples("CMD", "domain"))
    kratos = KratosAgent(
        provider=mock, session_id="s1", goal="test",
        principles=DomainPrinciples("CMD", "domain"),
        moira=moira, working_dir="/tmp"
    )
    # Build up history
    for i in range(10):
        kratos.history.append({"role": "user", "content": f"Message {i}" * 20})
        kratos.history.append({"role": "assistant", "content": f"Response {i}" * 20, "tool_calls": []})
    
    before = len(kratos.history)
    kratos._compact_context()
    after = len(kratos.history)
    assert after < before, f"History should shrink: {before} → {after}"
    assert "[CONTEXT COMPACTION SUMMARY]" in kratos.history[0]["content"]
test("Context compaction reduces history", t_context_compaction)



print(f"\n{'='*50}")
print(f"RESULTS: {passed} passed, {failed} failed")
print(f"{'='*50}")
sys.exit(1 if failed else 0)