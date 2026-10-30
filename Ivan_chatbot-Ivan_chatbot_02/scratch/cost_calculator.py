"""
Cost Comparison Calculator: Gemini 2.5 Flash-Lite vs. Poolside/Laguna-S-2.1
Configurable script to compute API usage costs for Ivan chatbot.
"""

from typing import Dict, Any

# Verified Pricing as of October 28, 2026 (OpenRouter & Direct Google)
# Rates expressed per 1,000,000 tokens (USD)
PRICING_CATALOG = {
    "poolside/laguna-s-2.1": {
        "provider": "OpenRouter (openrouter.ai)",
        "input_per_million": 0.09,          # $0.09 / 1M tokens ($0.00000009/tok)
        "output_per_million": 0.18,         # $0.18 / 1M tokens ($0.00000018/tok)
        "cached_input_per_million": 0.009,  # $0.009 / 1M tokens ($0.000000009/tok)
        "currency": "USD",
        "source": "OpenRouter API (/api/v1/models) verified on 2026-10-28"
    },
    "gemini-2.5-flash-lite": {
        "provider": "OpenRouter & Google AI Studio / Vertex AI",
        "input_per_million": 0.10,          # $0.10 / 1M tokens ($0.00000010/tok)
        "output_per_million": 0.40,         # $0.40 / 1M tokens ($0.00000040/tok)
        "cached_input_per_million": 0.010,  # $0.010 / 1M tokens ($0.00000001/tok)
        "currency": "USD",
        "source": "OpenRouter API (/api/v1/models) & Google AI Pricing verified on 2026-10-28"
    }
}


def calculate_cost(
    model_key: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0
) -> float:
    """
    Formulas:
      uncached_tokens = max(0, input_tokens - cached_tokens)
      input_cost  = (uncached_tokens * input_price + cached_tokens * cached_price) / 1,000,000
      output_cost = (output_tokens * output_price) / 1,000,000
      total_cost  = input_cost + output_cost
    """
    rates = PRICING_CATALOG[model_key]
    cached = min(max(0, cached_tokens), input_tokens)
    uncached = input_tokens - cached

    in_cost = (uncached * rates["input_per_million"] + cached * rates["cached_input_per_million"]) / 1_000_000.0
    out_cost = (output_tokens * rates["output_per_million"]) / 1_000_000.0
    return in_cost + out_cost


def generate_comparison(
    input_tokens: int = 24500,
    output_tokens: int = 100,
    cached_tokens: int = 0,
    label: str = "Ivan Measured Benchmark (Uncached)"
) -> None:
    print(f"\n==================================================================")
    print(f" WORKLOAD: {label}")
    print(f" Config: Input={input_tokens:,} tok, Cached={cached_tokens:,} tok, Output={output_tokens:,} tok")
    print(f"==================================================================")

    current_model = "poolside/laguna-s-2.1"
    target_model = "gemini-2.5-flash-lite"

    c_curr_req = calculate_cost(current_model, input_tokens, output_tokens, cached_tokens)
    c_targ_req = calculate_cost(target_model, input_tokens, output_tokens, cached_tokens)

    diff_req = c_curr_req - c_targ_req
    pct_diff = (diff_req / c_curr_req) * 100.0 if c_curr_req > 0 else 0.0

    volumes = [1_000, 10_000, 100_000]

    header = f"{'Metric / Volume':<30} | {'Poolside Laguna-S-2.1':<22} | {'Gemini 2.5 Flash-Lite':<22} | {'Savings (Difference)':<20}"
    print(header)
    print("-" * len(header))

    # Per Request
    print(f"{'Cost per 1 Request':<30} | ${c_curr_req:<21.7f} | ${c_targ_req:<21.7f} | ${diff_req:<19.7f}")

    # Per 1,000
    c1k_curr = c_curr_req * 1_000
    c1k_targ = c_targ_req * 1_000
    diff_1k = c1k_curr - c1k_targ
    print(f"{'Cost per 1,000 Requests':<30} | ${c1k_curr:<21.4f} | ${c1k_targ:<21.4f} | ${diff_1k:<19.4f}")

    # Per 10,000
    c10k_curr = c_curr_req * 10_000
    c10k_targ = c_targ_req * 10_000
    diff_10k = c10k_curr - c10k_targ
    print(f"{'Cost per 10,000 Requests':<30} | ${c10k_curr:<21.4f} | ${c10k_targ:<21.4f} | ${diff_10k:<19.4f}")

    # Monthly at 1k, 10k, 100k
    print("-" * len(header))
    for vol in volumes:
        curr_vol = c_curr_req * vol
        targ_vol = c_targ_req * vol
        diff_vol = curr_vol - targ_vol
        status = "Savings" if diff_vol >= 0 else "Additional Cost"
        print(f"{f'Monthly ({vol:,} requests)':<30} | ${curr_vol:<21.4f} | ${targ_vol:<21.4f} | ${diff_vol:<19.4f} ({status})")

    print("-" * len(header))
    pct_status = f"{pct_diff:.2f}% (Gemini is {-pct_diff:.2f}% higher cost)" if pct_diff < 0 else f"{pct_diff:.2f}% savings"
    print(f"Percentage Cost Difference (Savings %): {pct_status}")


if __name__ == "__main__":
    # 1. Ivan Actual Workload (Uncached - Prompt 23.8k + chunks + query)
    generate_comparison(
        input_tokens=24500,
        output_tokens=100,
        cached_tokens=0,
        label="Ivan Actual Workload (Full Uncached)"
    )

    # 2. Ivan Actual Workload (With Context Caching for 23,816 token System Prompt)
    generate_comparison(
        input_tokens=24500,
        output_tokens=100,
        cached_tokens=23800,
        label="Ivan Actual Workload (Prompt Caching Enabled - 23,800 Cached Tokens)"
    )

    # 3. Standard / Light Conversational Workload (Editable Baseline)
    generate_comparison(
        input_tokens=1000,
        output_tokens=200,
        cached_tokens=0,
        label="Standard Conversational Baseline (1,000 Input / 200 Output Tokens)"
    )
