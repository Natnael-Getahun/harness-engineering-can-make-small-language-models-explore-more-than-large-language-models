#!/usr/bin/env python3
"""
Tests for CLI harness move extraction.

The CLI harnesses (claude_code / codex / opencode / pi) run inside ollama
launch's bwrap sandbox. They don't execute code where we can see it, they
WRITE .py files. Extraction must capture EVERY create/update. These tests
verify each extraction channel:

  1. monitor_analysis_file: content-hash detection catches every .py
                                    change: create, append, SAME-LENGTH edit,
                                    and a second file (the old size-based
                                    monitor missed same-length rewrites)
  2. extract_from_stdout: CODE_START/CODE_END delimiters + fenced blocks
  3. _parse_opencode_json_events: opencode write/bash NDJSON tool events
  4. _parse_json_stream (pi): bash python3 -c extraction + usage dedup
  5. extract_python_blocks: generic fallback over a transcript
"""
import os
import sys
import json
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from axum.db.store import Store
import axum.harness_runners.cli_setup as cli_setup
from axum.harness_runners.opencode_runner import _parse_opencode_json_events
from axum.harness_runners.pi_runner import _parse_json_stream
from axum.harness_runners.code_extraction import extract_python_blocks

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


print("=== Test 1: monitor_analysis_file (file-based extraction) ===")


def t_monitor():
    tmp = tempfile.mkdtemp()
    old_root, old_code = cli_setup.WORKSPACE_ROOT, cli_setup.ANALYSIS_CODE_DIR
    cli_setup.WORKSPACE_ROOT = tmp
    cli_setup.ANALYSIS_CODE_DIR = os.path.join(tmp, "analysis_code")
    try:
        s = Store(os.path.join(tmp, "test.db"))
        rid = s.create_run("codex", "gemma4:31b-cloud", "framingham", 0)

        # Stale .py from a PREVIOUS run in the shared analysis_code dir must
        # NOT be captured by this run's monitor (shared-dir pollution fix).
        os.makedirs(cli_setup.ANALYSIS_CODE_DIR, exist_ok=True)
        with open(os.path.join(cli_setup.ANALYSIS_CODE_DIR, "run_other123.py"), "w") as f:
            f.write("from sklearn.cluster import KMeans\nkm = KMeans()\nkm.fit(X)\n")

        stop = threading.Event()
        result = {}

        def _mon():
            result["out"] = cli_setup.monitor_analysis_file(
                rid, s, "framingham", interval=0.05, stop_event=stop)

        t = threading.Thread(target=_mon)
        t.start()

        ws = os.path.join(tmp, rid)  # where the sandbox persists writes
        os.makedirs(ws, exist_ok=True)
        ap = os.path.join(ws, "analysis.py")

        # 1) create
        with open(ap, "w") as f:
            f.write("import pandas as pd\ndf = pd.read_csv('data.csv')\nprint(df.corr())\n")
        time.sleep(0.3)
        # 2) append
        with open(ap, "a") as f:
            f.write("print(df.describe())\n")
        time.sleep(0.3)
        # 3) SAME-LENGTH edit: corr() -> info(), byte-identical length.
        # The old size/mtime monitor skipped this; content-hash must catch it.
        with open(ap, "w") as f:
            f.write("import pandas as pd\ndf = pd.read_csv('data.csv')\nprint(df.info())\nprint(df.describe())\n")
        time.sleep(0.3)
        # 4) a second .py file
        with open(os.path.join(ws, "model.py"), "w") as f:
            f.write("from sklearn.linear_model import LogisticRegression\nm = LogisticRegression()\nm.fit(X, y)\n")
        time.sleep(0.3)

        stop.set()
        t.join(timeout=10)

        execs = s.conn.execute(
            "SELECT COUNT(*) FROM code_executions WHERE run_id=?", (rid,)).fetchone()[0]
        moves = s.conn.execute(
            "SELECT COUNT(*) FROM moves WHERE run_id=?", (rid,)).fetchone()[0]
        unique = s.get_unique_moves_for_run(rid)
        snaps = result["out"][0]
        print(f"    snapshots={snaps} execs={execs} moves={moves} unique={len(unique)}")
        print(f"    unique: {sorted(unique)}")

        assert snaps >= 4, f"Expected >=4 snapshots, got {snaps}"
        assert execs >= 4, f"Expected >=4 code_executions, got {execs}"
        assert "environment/library_import" in unique
        assert "data_loading/read_csv" in unique
        assert "eda/correlation_examination" in unique       # from df.corr()
        assert "eda/summary_statistics" in unique            # from df.describe()
        assert "eda/column_inspection" in unique             # from df.info(), the same-length edit
        assert "regression_analysis/logistic_regression" in unique
        assert "model_training/model_fitting" in unique
        # shared-dir pollution: the stale other-run file must NOT appear
        assert "clustering/kmeans" not in unique, f"stale file leaked in: {sorted(unique)}"
        s.close()
    finally:
        cli_setup.WORKSPACE_ROOT, cli_setup.ANALYSIS_CODE_DIR = old_root, old_code


test("monitor captures create/append/same-length-edit/new-file", t_monitor)


print("=== Test 2: extract_from_stdout (CODE_START/END + fenced) ===")


def t_stdout():
    from axum.harness_runners.cli_setup import extract_from_stdout
    tmp = tempfile.mkdtemp()
    s = Store(os.path.join(tmp, "t.db"))
    rid = s.create_run("claude_code", "gemma4:31b-cloud", "mtcars", 0)
    stdout = (
        "# === CODE_START ===\n"
        "import pandas as pd\ndf = pd.read_csv('cars.csv')\nprint(df.describe())\n"
        "# === CODE_END ===\n"
        "```python\n"
        "from sklearn.linear_model import LinearRegression\nm = LinearRegression()\nm.fit(X, y)\n"
        "```\n"
    )
    blocks, moves = extract_from_stdout(stdout, rid, s, "mtcars", harness="claude_code")
    print(f"    blocks={len(blocks)} moves={moves}")
    assert len(blocks) >= 2
    uniq = set(moves)
    assert "data_loading/read_csv" in uniq
    assert "eda/summary_statistics" in uniq
    assert "regression_analysis/linear_regression" in uniq
    assert "model_training/model_fitting" in uniq
    s.close()


test("stdout delimiter extraction", t_stdout)


print("=== Test 3: opencode NDJSON tool events ===")


def t_opencode():
    ndjson = (
        '{"type":"tool_use","part":{"tool":"write","state":{"input":{'
        '"filePath":"analysis.py","content":"import pandas as pd\\ndf = pd.read_csv(\'d.csv\')\\nprint(df.describe())\\n"}}}}\n'
        '{"type":"tool_use","part":{"tool":"bash","state":{"input":{'
        '"command":"python3 -c \\"import numpy as np\\nprint(np.mean([1,2]))\\""}}}}\n'
        '{"type":"event","part":{}}\n'
    )
    blocks = _parse_opencode_json_events(ndjson)
    print(f"    blocks={len(blocks)}")
    assert len(blocks) >= 2, f"Expected >=2 blocks, got {len(blocks)}"
    assert any("read_csv" in b for b in blocks)
    assert any("np.mean" in b for b in blocks)


test("opencode JSON write/bash extraction", t_opencode)


print("=== Test 4: pi NDJSON stream (bash python + usage dedup) ===")


def t_pi():
    events = [
        {"message": {"role": "user", "usage": {"input": 100, "output": 5}}},
        # duplicate usage event for the same turn, must be deduped
        {"message": {"role": "assistant", "usage": {"input": 100, "output": 5},
                     "content": [{"type": "text", "text": "thinking..."}]}},
        {"message": {"role": "assistant", "usage": {"input": 500, "output": 40},
                     "content": [{"type": "toolCall", "name": "bash",
                                  "arguments": {"command": "python3 -c 'import pandas as pd; print(1)'"}}]}},
        {"message": {"role": "assistant", "usage": {"input": 900, "output": 80},
                     "content": [{"type": "text", "text": "Final answer: mean mpg is 20"}]}},
    ]
    stream = "\n".join(json.dumps(e) for e in events)
    parsed = _parse_json_stream(stream)
    print(f"    in={parsed['input_tokens']} out={parsed['output_tokens']} "
          f"blocks={len(parsed['code_blocks'])} answer={parsed['final_answer']!r}")
    # dedup: 100 (duplicate skipped) + 500 + 900 = 1500 in; 5 + 40 + 80 = 125 out
    assert parsed["input_tokens"] == 1500, f"input={parsed['input_tokens']}"
    assert parsed["output_tokens"] == 125, f"output={parsed['output_tokens']}"
    assert len(parsed["code_blocks"]) >= 1
    assert "Final answer" in parsed["final_answer"]


test("pi JSON parsing + token dedup", t_pi)


print("=== Test 5: generic transcript extraction (fallback) ===")


def t_generic():
    transcript = (
        "executing python\n"
        "import pandas as pd\n"
        "df = pd.read_csv('data.csv')\n"
        "print(df.corr())\n"
        "\n"
        "Here is what I found...\n"
    )
    blocks = extract_python_blocks(transcript)
    print(f"    blocks={len(blocks)}")
    assert len(blocks) >= 1, "Expected at least 1 block from the transcript"


test("generic python block extraction", t_generic)


print(f"\n{'='*50}")
print(f"RESULTS: {passed} passed, {failed} failed")
print(f"{'='*50}")
sys.exit(1 if failed else 0)
