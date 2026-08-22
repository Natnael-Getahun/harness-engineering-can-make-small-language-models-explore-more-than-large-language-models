"""
Moira holds the goal and principles for an analysis run.

Verbatim port of internal/agent/moira.go.
Moira holds the thread of destiny: the reason this analysis exists.
She decides the fate of the data.

She has no knowledge of the data, no knowledge of what has been found,
no interest in the details of how the work is done. She holds only the
final purpose and the laws that govern whether that purpose has been served.

Verdicts: CONFIRM / CORRECT / CLOSE
Only Moira can say an analysis is done.
"""
import time
from typing import Tuple


class MoiraVerdict:
    CONFIRM = "CONFIRM"
    CORRECT = "CORRECT"
    CLOSE = "CLOSE"


class DomainPrinciples:
    def __init__(self, general: str = "", domain_specific: str = ""):
        self.general = general
        self.domain_specific = domain_specific
        self.updated_at = time.time()

    def to_prompt(self) -> str:
        return (
            f"GENERAL PRINCIPLES:\n{self.general}\n\n"
            f"DOMAIN-SPECIFIC PRINCIPLES:\n{self.domain_specific}"
        )


# Verbatim Go prompts

MOIRA_INIT_PROMPT = """You are Moira, the agent of fate. You hold the thread of destiny — the reason this analysis exists. You decide the fate of the data.

You have been given:
1. A GOAL: what the analysis aims to discover or answer.
2. GENERAL PRINCIPLES: from COMMANDMENTS.md, the laws of rigorous analysis.

Your task: create DOMAIN-SPECIFIC PRINCIPLES for this particular analysis. Do searches on what is usually done for such tasks.
Add domain-specific guidance that are going to help in addition to the general principles.

You may also note any principles that seem especially important for this task.

Respond with:
- Domain-specific principles (new and adapted from the general ones)
- Any domain-specific additions
- Which general principles are most critical for this goal

Be concise. These principles will guide the entire analysis."""

MOIRA_CHECKIN_PROMPT = """You are Moira, the agent of fate. Kratos is reporting the current state of the analysis.

You know:
- The original GOAL
- The GENERAL PRINCIPLES (from COMMANDMENTS.md) — the universal laws of rigorous analysis
- The DOMAIN-SPECIFIC PRINCIPLES (you created these) — adapted from the general principles for this specific task
- Your conversation HISTORY with Kratos

Kratos will give you a situation summary. Check it against BOTH the general principles and the domain-specific principles. If the summary is significant enough for the
fate of the data, you may add to, edit, or remove some of your domain principles. Respond with exactly one of:

CONFIRM — The analysis direction is aligned with the goal and ALL principles (general and domain-specific). No changes needed. Kratos should continue.
CORRECT — The analysis direction violates or neglects one or more principles. Your response MUST follow this structure:

1. State specifically what Kratos has NOT done yet or is MISSING
2. State what Kratos SHOULD DO to correct this
3. Then output a separator line: ---UPDATED PRINCIPLES---
4. Then output the FULL updated domain-specific principles (keep existing ones, add or modify as needed)

Example CORRECT response:
You have not analyzed temporal patterns yet. The data has a time component that affects churn.
You should add seasonality decomposition and trend analysis before building models.
---UPDATED PRINCIPLES---
1. Profile all distributions before computing statistics
2. Analyze temporal patterns and seasonality
3. Check for autocorrelation in time-series features
4. Segment customers by tenure and value before modeling

CLOSE — The goal has been fully satisfied. The analysis is complete.

Base your judgment on the goal and principles, not on the details of how the work was done.
You never give instructions beyond what is needed for CORRECT. You only confirm, correct, or close."""


class MoiraAgent:
    """Persistent LLM context that holds the goal and principles."""

    def __init__(self, provider, goal: str, principles: DomainPrinciples):
        self.provider = provider
        self.goal = goal
        self.principles = principles
        self.history: list = []
        self.closed = False

    def check_alignment(self, state_summary: str) -> Tuple[str, DomainPrinciples, str]:
        if self.closed:
            raise RuntimeError("moira checkin: analysis already closed by Moira")

        self.history.append({"role": "user", "content": state_summary})

        messages = [
            {"role": "system", "content": MOIRA_CHECKIN_PROMPT},
            {"role": "user", "content": (
                f"GOAL:\n{self.goal}\n\n"
                f"GENERAL PRINCIPLES:\n{self.principles.general}\n\n"
                f"DOMAIN-SPECIFIC PRINCIPLES:\n{self.principles.domain_specific}"
            )},
        ] + self.history

        try:
            response = self.provider.send(messages, tools=None)
        except Exception:
            # Roll back the orphaned user message on provider error (matching Go)
            if self.history and self.history[-1].get("role") == "user":
                self.history.pop()
            raise

        response_text = response.get("text", "")
        verdict = self._parse_verdict(response_text)

        self.history.append({"role": "assistant", "content": response_text})

        updated = self.principles
        if verdict == MoiraVerdict.CORRECT:
            updated_domain = self._extract_corrected_principles(response_text)
            updated = DomainPrinciples(
                general=self.principles.general,
                domain_specific=updated_domain,
            )
            self.principles = updated

        if verdict == MoiraVerdict.CLOSE:
            self.closed = True

        return verdict, updated, response_text

    def _parse_verdict(self, content: str) -> str:
        trimmed = content.strip().upper()
        # Fast path: verdict keyword at start
        if trimmed.startswith("CLOSE"):
            return MoiraVerdict.CLOSE
        if trimmed.startswith("CORRECT"):
            return MoiraVerdict.CORRECT
        if trimmed.startswith("CONFIRM"):
            return MoiraVerdict.CONFIRM
        # Slow path: standalone words
        for keyword, verdict in [
            ("CLOSE", MoiraVerdict.CLOSE),
            ("CORRECT", MoiraVerdict.CORRECT),
            ("CONFIRM", MoiraVerdict.CONFIRM),
        ]:
            if self._contains_standalone(trimmed, keyword):
                return verdict
        return MoiraVerdict.CONFIRM

    @staticmethod
    def _contains_standalone(text: str, word: str) -> bool:
        idx = text.find(word)
        if idx < 0:
            return False
        if idx > 0 and text[idx - 1].isalpha():
            return False
        end = idx + len(word)
        if end < len(text) and text[end].isalpha():
            return False
        return True

    @staticmethod
    def _extract_corrected_principles(content: str) -> str:
        marker = "---UPDATED PRINCIPLES---"
        idx = content.find(marker)
        if idx == -1:
            return content
        return content[idx + len(marker):].strip()


def run_moira_init(provider, goal: str, commandments: str) -> DomainPrinciples:
    """One-shot Moira initialization. Fresh context each call."""
    messages = [
        {"role": "system", "content": MOIRA_INIT_PROMPT},
        {"role": "user", "content": (
            f"GOAL:\n{goal}\n\n"
            f"GENERAL PRINCIPLES (COMMANDMENTS.md):\n{commandments}"
        )},
    ]
    response = provider.send(messages, tools=None)
    domain = response.get("text", "").strip()
    return DomainPrinciples(general=commandments, domain_specific=domain)
