"""
Per-token pricing for the two models used in the study.

Sources, verified August 2026:
  - Gemma 4 31B: Novita AI serverless API, the only hosted per-token API
    for this exact model (Google does not offer 31B dense as a hosted API).
    https://novita.ai/models/model-detail/google-gemma-4-31b-it
  - MiniMax M3: MiniMax pay-as-you-go pricing.
    https://platform.minimax.io/docs/guides/pricing-paygo.md

Both models actually ran through an Ollama Cloud subscription, which
publishes no per-token rate. These figures estimate what the same token
volume would cost at provider API rates, for cross-model comparison.
They are not what was billed. Used to compute total_cost_usd per run.
"""

# Per 1M tokens
MODEL_PRICING = {
    "gemma4:31b-cloud": {
        "input_per_m": 0.14,
        "output_per_m": 0.40,
    },
    "minimax-m3:cloud": {
        "input_per_m": 0.30,
        "output_per_m": 1.20,
    },
}


def compute_cost(model_tag: str, input_tokens: int, output_tokens: int) -> float:
    """Compute the USD cost for a given model and token counts."""
    pricing = MODEL_PRICING.get(model_tag)
    if not pricing:
        # Try partial match (e.g., model_tag might have a suffix)
        for key, val in MODEL_PRICING.items():
            if key in model_tag or model_tag in key:
                pricing = val
                break
    if not pricing:
        return 0.0
    cost = (input_tokens / 1_000_000 * pricing["input_per_m"]) + \
           (output_tokens / 1_000_000 * pricing["output_per_m"])
    return round(cost, 6)