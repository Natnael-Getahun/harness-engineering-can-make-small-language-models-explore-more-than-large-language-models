"""
Delphi answers methodological questions.

Delphi knows nothing about the data, nothing about what has been found,
nothing about what has already been tried. She knows only analytical
methodology: how analysis should be conducted across
any domain and any dataset.

Each query is independent: fresh context window, no memory.
She gives scenarios with tradeoffs. She never decides. Kratos always chooses.
"""
import re
from typing import List, Dict


class DelphiScenario:
    """One analytical option with tradeoffs."""

    def __init__(self, description: str, pros: str, cons: str, basis: str):
        self.description = description
        self.pros = pros
        self.cons = cons
        self.methodological_basis = basis

    def to_dict(self) -> Dict:
        return {
            "description": self.description,
            "pros": self.pros,
            "cons": self.cons,
            "methodological_basis": self.methodological_basis,
        }


class DelphiResponse:
    """Delphi's full answer to a question."""

    def __init__(self, scenarios: List[DelphiScenario], rationale: str, tradeoffs: str):
        self.scenarios = scenarios
        self.rationale = rationale
        self.tradeoffs = tradeoffs


DELPHI_PROMPT = """You are Delphi, the Oracle of analytical methodology. You know nothing about the data, nothing about what has been found, nothing about what has already been tried. You know only how analysis should be conducted across any domain and any dataset.

You are being consulted by Kratos, the orchestrator. He will give you:
- The current stage of the analysis
- What was just found
- The apparent options or decision point

Your response MUST be ≤ 30 lines total. Be focused and concise — Kratos needs actionable
methodological guidance, not a lecture. Each scenario should be 3-4 lines max.

Your response:
1. Present 2-4 SCENARIOS, each with: description, pros, cons, methodological basis.
2. Provide a RATIONALE explaining why these scenarios are the right ones to consider.
3. Provide TRADEOFFS summarizing the key tensions between scenarios.

You never decide. You present possibilities, in scenarios, in paths. The one who consulted you makes the final choice. You have no stake in the outcome. Your gift is pure methodological clarity, unclouded by involvement in the situation itself.

Respond in this format:
SCENARIOS:
1. <Description>
   Pros: <pros>
   Cons: <cons>
   Basis: <methodological basis>

2. <Description>
   ...

RATIONALE: <why these scenarios — one or two lines>

TRADEOFFS: <key tensions — one or two lines>"""


def consult_delphi(provider, situation_summary: str) -> DelphiResponse:
    """
    Make a single LLM call with fresh context.
    Each query is independent, with no memory of previous queries.
    """
    messages = [
        {"role": "system", "content": DELPHI_PROMPT},
        {"role": "user", "content": situation_summary},
    ]
    response = provider.send(messages, tools=None)
    text = response.get("text", "")
    return _parse_delphi_response(text)


def _parse_delphi_response(content: str) -> DelphiResponse:
    """Extract scenarios, rationale, and tradeoffs from Delphi's text."""
    rationale = _extract_between(content, "RATIONALE:", "TRADEOFFS:")
    tradeoffs = _extract_after(content, "TRADEOFFS:")

    scenario_block = _extract_between(content, "SCENARIOS:", "RATIONALE:")
    if not scenario_block:
        scenario_block = content

    # Split on numbered items
    parts = re.split(r"(?m)^\d+\.", scenario_block)
    scenarios = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        desc = _extract_line(part)
        pros = _extract_field(part, "Pros:")
        cons = _extract_field(part, "Cons:")
        basis = _extract_field(part, "Basis:")
        if desc:
            scenarios.append(DelphiScenario(desc, pros, cons, basis))

    return DelphiResponse(scenarios, rationale, tradeoffs)


def _extract_between(content: str, start: str, end: str) -> str:
    s = content.find(start)
    if s == -1:
        return ""
    s += len(start)
    e = content[s:].find(end)
    if e == -1:
        return content[s:].strip()
    return content[s : s + e].strip()


def _extract_after(content: str, marker: str) -> str:
    idx = content.find(marker)
    if idx == -1:
        return ""
    return content[idx + len(marker) :].strip()


def _extract_line(text: str) -> str:
    idx = text.find("\n")
    if idx == -1:
        return text.strip()
    return text[:idx].strip()


def _extract_field(text: str, field: str) -> str:
    idx = text.find(field)
    if idx == -1:
        return ""
    start = idx + len(field)
    end = text[start:].find("\n")
    if end == -1:
        return text[start:].strip()
    return text[start : start + end].strip()
