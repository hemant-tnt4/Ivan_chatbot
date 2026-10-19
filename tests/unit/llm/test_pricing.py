"""Unit tests for model pricing and cost estimation."""

import pytest
from app.llm.pricing import (
    calculate_llm_cost,
    calculate_embedding_cost,
    get_cost_breakdown,
    get_model_pricing,
    MODEL_PRICING_CATALOG
)


def test_get_model_pricing_exact_and_prefixed():
    p1 = get_model_pricing("openai/gpt-4o-mini")
    p2 = get_model_pricing("gpt-4o-mini")
    assert p1 == p2
    assert p1.input_per_million == 0.150
    assert p1.output_per_million == 0.600
    assert p1.cached_input_per_million == 0.075


def test_calculate_llm_cost_without_cached_tokens():
    # 1,000,000 prompt tokens = $0.150, 1,000,000 completion tokens = $0.600
    cost = calculate_llm_cost(
        model="openai/gpt-4o-mini",
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000
    )
    assert pytest.approx(cost, 1e-6) == 0.750


def test_calculate_llm_cost_with_cached_tokens_and_discount():
    # 1,000 prompt tokens (of which 500 are cached), 200 completion tokens
    # uncached = 500 * (0.15 / 1M) = 0.000075
    # cached = 500 * (0.075 / 1M) = 0.0000375
    # output = 200 * (0.60 / 1M) = 0.00012
    # total = 0.0002325
    cost = calculate_llm_cost(
        model="openai/gpt-4o-mini",
        prompt_tokens=1000,
        completion_tokens=200,
        cached_tokens=500
    )
    expected = (500 * 0.150 + 500 * 0.075 + 200 * 0.600) / 1_000_000.0
    assert pytest.approx(cost, 1e-8) == expected


def test_calculate_llm_cost_does_not_double_count_reasoning_tokens():
    # Provider reports completion_tokens = 500, reasoning_tokens = 300.
    # Completion tokens already includes reasoning tokens in billing.
    cost1 = calculate_llm_cost(
        model="openai/gpt-4o-mini",
        prompt_tokens=1000,
        completion_tokens=500,
        reasoning_tokens=300
    )
    cost2 = calculate_llm_cost(
        model="openai/gpt-4o-mini",
        prompt_tokens=1000,
        completion_tokens=500,
        reasoning_tokens=None
    )
    assert cost1 == cost2


def test_calculate_embedding_cost():
    # text-embedding-3-small: $0.02 per 1M tokens
    cost = calculate_embedding_cost(
        model="text-embedding-3-small",
        token_count=50_000
    )
    assert pytest.approx(cost, 1e-8) == (50_000 * 0.020 / 1_000_000.0)


def test_cost_breakdown_structure():
    breakdown = get_cost_breakdown(
        model="openai/gpt-4o-mini",
        prompt_tokens=1000,
        completion_tokens=200,
        cached_tokens=400,
        reasoning_tokens=50
    )
    assert breakdown["model"] == "openai/gpt-4o-mini"
    assert breakdown["prompt_tokens"] == 1000
    assert breakdown["uncached_prompt_tokens"] == 600
    assert breakdown["cached_tokens"] == 400
    assert breakdown["completion_tokens"] == 200
    assert breakdown["reasoning_tokens"] == 50
    assert breakdown["visible_tokens"] == 150
    assert breakdown["total_cost_usd"] > 0
