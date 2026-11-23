"""Model pricing and token cost calculation.

Provides centralized model pricing configuration and non-double-counting
cost estimation for LLM completions, embeddings, and cached inputs.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class ModelPricing:
    """Pricing rates per 1,000,000 tokens in USD."""
    input_per_million: float
    output_per_million: float
    cached_input_per_million: float

    @property
    def input_per_token(self) -> float:
        return self.input_per_million / 1_000_000.0

    @property
    def output_per_token(self) -> float:
        return self.output_per_million / 1_000_000.0

    @property
    def cached_input_per_token(self) -> float:
        return self.cached_input_per_million / 1_000_000.0


# Standard published rates per 1M tokens (USD)
MODEL_PRICING_CATALOG: Dict[str, ModelPricing] = {
    # Default chat completion model
    "openai/gpt-4o-mini": ModelPricing(
        input_per_million=0.150,
        output_per_million=0.600,
        cached_input_per_million=0.075
    ),
    "gpt-4o-mini": ModelPricing(
        input_per_million=0.150,
        output_per_million=0.600,
        cached_input_per_million=0.075
    ),
    # Capable fallback / complex response model
    "openai/gpt-4o": ModelPricing(
        input_per_million=2.500,
        output_per_million=10.000,
        cached_input_per_million=1.250
    ),
    "gpt-4o": ModelPricing(
        input_per_million=2.500,
        output_per_million=10.000,
        cached_input_per_million=1.250
    ),
    # Lightweight Anthropic models
    "anthropic/claude-3-haiku": ModelPricing(
        input_per_million=0.250,
        output_per_million=1.250,
        cached_input_per_million=0.025
    ),
    "claude-3-haiku": ModelPricing(
        input_per_million=0.250,
        output_per_million=1.250,
        cached_input_per_million=0.025
    ),
    "anthropic/claude-3.5-sonnet": ModelPricing(
        input_per_million=3.000,
        output_per_million=15.000,
        cached_input_per_million=0.300
    ),
    # Embedding models
    "text-embedding-3-small": ModelPricing(
        input_per_million=0.020,
        output_per_million=0.0,
        cached_input_per_million=0.020
    ),
    "text-embedding-3-large": ModelPricing(
        input_per_million=0.130,
        output_per_million=0.0,
        cached_input_per_million=0.130
    ),
}

# Fallback default pricing matches openai/gpt-4o-mini
DEFAULT_PRICING = MODEL_PRICING_CATALOG["openai/gpt-4o-mini"]
DEFAULT_EMBEDDING_PRICING = MODEL_PRICING_CATALOG["text-embedding-3-small"]


def get_model_pricing(model_name: Optional[str]) -> ModelPricing:
    """Resolve pricing for a model identifier, supporting provider-prefixed names."""
    if not model_name:
        return DEFAULT_PRICING
    
    clean_name = model_name.strip().lower()
    if clean_name in MODEL_PRICING_CATALOG:
        return MODEL_PRICING_CATALOG[clean_name]

    # Try matching without provider prefix (e.g., 'gpt-4o-mini' from 'openai/gpt-4o-mini')
    if "/" in clean_name:
        suffix = clean_name.split("/", 1)[1]
        if suffix in MODEL_PRICING_CATALOG:
            return MODEL_PRICING_CATALOG[suffix]

    # Fallback to default
    return DEFAULT_PRICING


def calculate_llm_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: Optional[int] = None,
    reasoning_tokens: Optional[int] = None
) -> float:
    """
    Calculate estimated LLM API cost in USD.

    Safety:
    - Provider-reported `prompt_tokens` includes `cached_tokens`.
      Uncached prompt tokens = max(0, prompt_tokens - cached_tokens).
    - Provider-reported `completion_tokens` already includes `reasoning_tokens`.
      Reasoning tokens are NOT added again to prevent double-counting.
    """
    pricing = get_model_pricing(model)
    cached = max(0, cached_tokens or 0)
    # Ensure cached tokens do not exceed reported prompt tokens
    cached = min(cached, prompt_tokens)
    uncached_prompt = max(0, prompt_tokens - cached)

    input_cost = (uncached_prompt * pricing.input_per_token) + (cached * pricing.cached_input_per_token)
    output_cost = completion_tokens * pricing.output_per_token

    return round(input_cost + output_cost, 8)


def calculate_embedding_cost(model: str, token_count: int) -> float:
    """Calculate estimated embedding API cost in USD."""
    pricing = get_model_pricing(model)
    return round(token_count * pricing.input_per_token, 8)


def get_cost_breakdown(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: Optional[int] = None,
    reasoning_tokens: Optional[int] = None
) -> Dict[str, Any]:
    """Return a detailed breakdown of token counts, rates, and costs."""
    pricing = get_model_pricing(model)
    cached = max(0, cached_tokens or 0)
    cached = min(cached, prompt_tokens)
    uncached_prompt = max(0, prompt_tokens - cached)

    input_cost = (uncached_prompt * pricing.input_per_token) + (cached * pricing.cached_input_per_token)
    output_cost = completion_tokens * pricing.output_per_token
    total_cost = input_cost + output_cost

    return {
        "model": model,
        "prompt_tokens": prompt_tokens,
        "uncached_prompt_tokens": uncached_prompt,
        "cached_tokens": cached,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "visible_tokens": max(0, completion_tokens - (reasoning_tokens or 0)) if reasoning_tokens is not None else completion_tokens,
        "input_cost_usd": round(input_cost, 8),
        "output_cost_usd": round(output_cost, 8),
        "total_cost_usd": round(total_cost, 8),
    }
