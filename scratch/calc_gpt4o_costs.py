"""Exact Token & Cost Calculation for GPT-4o + text-embedding-3-small."""

import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.llm.pricing import calculate_llm_cost, calculate_embedding_cost, get_model_pricing

def main():
    chat_model = "openai/gpt-4o"
    emb_model = "openai/text-embedding-3-small"
    usd_to_inr = 87.0

    chat_pricing = get_model_pricing(chat_model)
    emb_pricing = get_model_pricing(emb_model)

    print("=" * 80)
    print("IVAN CHATBOT AGENT - FINAL COST ANALYSIS FOR OPENAI GPT-4o")
    print("=" * 80)
    print(f"Chat Model:      {chat_model}")
    print(f"  Uncached Input:    ${chat_pricing.input_per_million:.3f} / 1M tokens ($0.00250 per 1k)")
    print(f"  Cached Input:      ${chat_pricing.cached_input_per_million:.3f} / 1M tokens ($0.00125 per 1k — 50% discount)")
    print(f"  Completion Output: ${chat_pricing.output_per_million:.3f} / 1M tokens ($0.01000 per 1k)")
    print(f"Embedding Model: {emb_model}")
    print(f"  Input Tokens:      ${emb_pricing.input_per_million:.3f} / 1M tokens ($0.00002 per 1k)")

    # 1. Ingestion Cost
    total_chunk_tokens = 380_478
    ingestion_cost = calculate_embedding_cost(emb_model, total_chunk_tokens)
    print("\n--- 1. ONE-TIME KNOWLEDGE BASE INGESTION (1,149 chunks across 12 files) ---")
    print(f"Total Embedded Tokens: {total_chunk_tokens:,} tokens")
    print(f"Total One-Time Cost:   ${ingestion_cost:.6f} USD (~INR {ingestion_cost * usd_to_inr:.2f})")

    # 2. Per Query Cost Breakdown
    canonical_system_tokens = 13_877
    user_and_context_tokens = 350
    gen_input_tokens = canonical_system_tokens + user_and_context_tokens # 14,227
    output_tokens = 70
    query_embed_tokens = 15

    query_embed_cost = calculate_embedding_cost(emb_model, query_embed_tokens)

    # Cached Query
    # Input: 13,877 cached @ $1.25/1M + 350 uncached @ $2.50/1M
    # Output: 70 @ $10.00/1M
    gen_cached_cost = calculate_llm_cost(chat_model, gen_input_tokens, output_tokens, cached_tokens=canonical_system_tokens)
    total_cached_cost = gen_cached_cost + query_embed_cost

    # Cold Query (Uncached)
    # Input: 14,227 uncached @ $2.50/1M
    # Output: 70 @ $10.00/1M
    gen_uncached_cost = calculate_llm_cost(chat_model, gen_input_tokens, output_tokens, cached_tokens=0)
    total_uncached_cost = gen_uncached_cost + query_embed_cost

    # Intent LLM call (if query doesn't match regex fast-path)
    # Input: ~350 uncached @ $2.50/1M = $0.000875
    # Output: ~50 @ $10.00/1M = $0.000500
    intent_llm_cost = calculate_llm_cost(chat_model, 350, 50)
    total_cached_with_intent = total_cached_cost + intent_llm_cost
    total_uncached_with_intent = total_uncached_cost + intent_llm_cost

    print("\n--- 2. PER-QUERY COST BREAKDOWN ---")
    print(f"* Standard Query (Cached System Prompt + Deterministic Intent):")
    print(f"  Input Tokens:   {gen_input_tokens:,} ({canonical_system_tokens:,} cached)")
    print(f"  Output Tokens:  {output_tokens}")
    print(f"  System Prompt Cost:  ${canonical_system_tokens * chat_pricing.cached_input_per_token:.6f}")
    print(f"  Context & User Cost: ${user_and_context_tokens * chat_pricing.input_per_token:.6f}")
    print(f"  Output Answer Cost:  ${output_tokens * chat_pricing.output_per_token:.6f}")
    print(f"  Embedding Cost:      ${query_embed_cost:.7f}")
    print(f"  -> Total Query Cost: ${total_cached_cost:.5f} USD (~INR {total_cached_cost * usd_to_inr:.2f})")

    print(f"\n* Complex Query (Cached System Prompt + LLM Intent Analysis):")
    print(f"  Intent LLM Call Cost: ${intent_llm_cost:.6f}")
    print(f"  Generation Cost:      ${gen_cached_cost:.6f}")
    print(f"  -> Total Query Cost:  ${total_cached_with_intent:.5f} USD (~INR {total_cached_with_intent * usd_to_inr:.2f})")

    print(f"\n* Cold Start / Uncached Query (0% Prompt Caching):")
    print(f"  -> Total Query Cost: ${total_uncached_cost:.5f} USD (~INR {total_uncached_cost * usd_to_inr:.2f})")

    # Weighted Average across real production mix (~65% deterministic intent, ~35% LLM intent fallback):
    avg_cached_cost = (0.65 * total_cached_cost) + (0.35 * total_cached_with_intent)
    avg_uncached_cost = (0.65 * total_uncached_cost) + (0.35 * total_uncached_with_intent)

    print(f"\n--- 3. WEIGHTED PRODUCTION AVERAGE PER QUERY ---")
    print(f"Average Cost per Query (Cached Prefix):  ${avg_cached_cost:.5f} USD (~INR {avg_cached_cost * usd_to_inr:.2f})")
    print(f"Average Cost per Query (Cold/Uncached):  ${avg_uncached_cost:.5f} USD (~INR {avg_uncached_cost * usd_to_inr:.2f})")

    # 3. Monthly Volume Scaling Table
    print("\n--- 4. MONTHLY VOLUME SCALING TABLE (GPT-4o) ---")
    print(f"{'Monthly Queries':<18} | {'Total Tokens':<18} | {'Cost (USD) Cached':<20} | {'Cost (INR) Cached':<20} | {'Cost (USD) Uncached'}")
    print("-" * 95)
    for vol in [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000]:
        total_tok = vol * (gen_input_tokens + output_tokens)
        cost_c = vol * avg_cached_cost
        cost_u = vol * avg_uncached_cost
        print(f"{vol:<18,}| {total_tok:<18,} | ${cost_c:<19.2f} | INR {cost_c * usd_to_inr:<15.2f} | ${cost_u:<19.2f}")

if __name__ == "__main__":
    main()
