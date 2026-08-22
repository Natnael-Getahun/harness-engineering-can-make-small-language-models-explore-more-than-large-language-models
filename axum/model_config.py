"""
Per-model settings applied consistently across every harness.

This is the single source of truth for model-specific parameters:
  - thinking_level: "high" | "medium" | "low" | "none"
  - num_ctx: context window size
  - timeout: request timeout in seconds

Every harness must use the same thinking level and context settings for
the same model. Without this, a comparison measures harness+config against
harness+different-config instead of harness against harness.

USAGE:
  from axum.model_config import get_model_config
  cfg = get_model_config("gemma4:31b-cloud")
  # cfg.thinking_level == "high"
  # cfg.num_ctx == 262144
"""
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class ModelConfig:
    """Configuration for a single model, used across all harnesses."""
    model_tag: str
    thinking_level: str = "none"       # "high" | "medium" | "low" | "none"
    num_ctx: int = 8192                # context window passed to Ollama
    timeout: int = 120                 # request timeout in seconds
    provider: str = "ollama_cloud"     # "ollama_cloud" | "ollama_local" | "openai" | "zhipu"
    extraction_model: str = ""         # model used for LLM move extraction (empty = use this model)


# Canonical model configurations
# Add new models here. Every harness reads from this dict, so adding a
# model here automatically configures it for Axum and all CLI harnesses.

MODEL_CONFIGS: Dict[str, ModelConfig] = {
    # Research models (the two in the run matrix)
    "gemma4:31b-cloud": ModelConfig(
        model_tag="gemma4:31b-cloud",
        thinking_level="high",     # Gemma 4 supports extended thinking
        num_ctx=262144,             # Gemma 4 31B has a 256K context window
        timeout=300,
        provider="ollama_cloud",
        extraction_model="gemma4:31b-cloud",  # LLM fallback uses the same held-constant model
    ),
    "minimax-m3:cloud": ModelConfig(
        model_tag="minimax-m3:cloud",
        thinking_level="high",     # MiniMax M3 supports extended thinking
        num_ctx=131072,             # MiniMax M3 context window
        timeout=300,
        provider="ollama_cloud",
        extraction_model="minimax-m3:cloud",  # LLM fallback uses the same model as the run
    ),

    # Local models (for testing)
    "gemma4:31b": ModelConfig(
        model_tag="gemma4:31b",
        thinking_level="high",
        num_ctx=262144,
        timeout=300,
        provider="ollama_local",
        extraction_model="gemma4:31b",      # LLM fallback uses the same local model
    ),
}

# Default config for unknown models
_DEFAULT_CONFIG = ModelConfig(
    model_tag="unknown",
    thinking_level="low",
    num_ctx=8192,
    timeout=120,
    provider="ollama_cloud",
)


def get_model_config(model_tag: str) -> ModelConfig:
    """Get the configuration for a model tag.

    Falls back to a default config if the model is not in MODEL_CONFIGS.
    Also tries partial matches (e.g., "gemma4:31b" matches "gemma4:31b-cloud").
    """
    if model_tag in MODEL_CONFIGS:
        return MODEL_CONFIGS[model_tag]

    # Try partial match
    for key, cfg in MODEL_CONFIGS.items():
        if key in model_tag or model_tag in key:
            return cfg

    # Return default with the model tag filled in
    return ModelConfig(
        model_tag=model_tag,
        thinking_level=_DEFAULT_CONFIG.thinking_level,
        num_ctx=_DEFAULT_CONFIG.num_ctx,
        timeout=_DEFAULT_CONFIG.timeout,
        provider=_DEFAULT_CONFIG.provider,
    )




def get_extraction_model(model_tag: str) -> str:
    """Get the model to use for LLM move extraction.

    If the research model has a dedicated extraction_model configured, use it.
    Otherwise fall back to the research model itself.
    """
    cfg = get_model_config(model_tag)
    return cfg.extraction_model or model_tag


