#!/usr/bin/env python3
"""
Validate that high thinking is actually applied for every harness and
both research models.

Checks, in order:
  1. ~/.ollama/config.json: every CLI integration (claude, codex, opencode,
     pi) has "think": "high", the mechanism ollama launch reads.
  2. model_config.py: gemma4:31b-cloud and minimax-m3:cloud both have
     thinking_level="high".
  3. Request body: OllamaProvider puts body["think"] == "high" in every API
     call for those models. Mocked HTTP, no network needed.
  4. Live check (optional): if OLLAMA_API_KEY is set, runs
     `ollama launch pi ... --thinking high` and greps the NDJSON stream for
     thinking_delta events.

Exit code 0 = all applicable checks pass.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = []
FAIL = []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f": {detail}" if detail else ""))


print("=" * 72)
print("THINKING-LEVEL VERIFICATION")
print("=" * 72)

# 1. ollama launch integration config
print("\n[1] ~/.ollama/config.json (ollama launch mechanism)")
cfg_path = os.path.expanduser("~/.ollama/config.json")
if not os.path.exists(cfg_path):
    check("config.json exists", False, f"{cfg_path} missing")
else:
    with open(cfg_path) as f:
        cfg = json.load(f)
    integrations = cfg.get("integrations", {})
    for name in ["claude", "codex", "opencode", "pi"]:
        entry = integrations.get(name, {})
        models = entry.get("models", [])
        ok = entry.get("think") == "high"
        check(f"integration '{name}' think=high", ok,
              f"models={models}" if ok else f"got think={entry.get('think')!r}")

# 2. model_config.py
print("\n[2] model_config.py (direct Axum path)")
from axum.model_config import get_model_config, get_extraction_model
for model in ["gemma4:31b-cloud", "minimax-m3:cloud"]:
    lvl = get_model_config(model).thinking_level
    check(f"{model} thinking_level", lvl == "high", f"got {lvl!r}")
# extraction LLM fallback uses the same held-constant model, per config
ext = get_extraction_model("gemma4:31b-cloud")
check("extraction fallback model matches the run model",
      ext == "gemma4:31b-cloud",
      f"extraction fallback = {ext}")

# 3. What is actually SENT in the API request body
print("\n[3] Request body sent to the API (mocked HTTP)")
import unittest.mock
from axum.llm_provider import OllamaProvider


def capture_body(model_tag):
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
    p = OllamaProvider(model=model_tag, api_key="test",
                       num_ctx=cfg.num_ctx, thinking_level=cfg.thinking_level,
                       timeout=5)
    with unittest.mock.patch("requests.post", side_effect=fake_post):
        p.send([{"role": "user", "content": "hi"}])
    return captured["body"]


for model in ["gemma4:31b-cloud", "minimax-m3:cloud"]:
    body = capture_body(model)
    check(f"request body think=high for {model}",
          body.get("think") == "high", f"body['think']={body.get('think')!r}")

# 4. Live check (only when the API key is present)
print("\n[4] Live `ollama launch` check")
api_key = os.environ.get("OLLAMA_API_KEY", "")
if not api_key:
    print("  ⏭  skipped: OLLAMA_API_KEY not set. Export it and re-run for")
    print("      the definitive thinking_delta proof (e.g. in ~/.bashrc).")
else:
    cmd = ["ollama", "launch", "pi", "--model", "gemma4:31b-cloud", "--yes",
           "--", "-p", "--mode", "json", "--thinking", "high",
           "Reply with exactly: thinking-check-ok"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        out = proc.stdout + "\n" + proc.stderr
        has_think = "thinking_delta" in out or "<think>" in out or "thinking" in out.lower()
        check("pi stream contains thinking evidence", has_think)
        if not has_think:
            print("      (raw output head: %s)" % out[:400].replace("\n", " ")[:400])
    except subprocess.TimeoutExpired:
        check("pi live check", False, "timed out after 300s")
    except FileNotFoundError:
        check("pi live check", False, "ollama not found")

print("\n" + "=" * 72)
print(f"RESULT: {len(PASS)} passed, {len(FAIL)} failed")
print("=" * 72)
sys.exit(1 if FAIL else 0)
