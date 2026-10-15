"""Comprehensive token and cost calculation for the entire Ivan Chatbot Agent."""

import asyncio
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.core.token_counter import TiktokenCounter
from app.response.prompt_loader import PromptLoader
from app.intelligence.prompts import (
    INTENT_ANALYSIS_SYSTEM_PROMPT,
    INTENT_ANALYSIS_USER_PROMPT_TEMPLATE,
)
from app.llm.pricing import (
    MODEL_PRICING_CATALOG,
    calculate_llm_cost,
    calculate_embedding_cost,
    get_model_pricing,
)

DATABASE_URL = str(settings.DATABASE_URL)


async def analyze_everything():
    tc = TiktokenCounter()

    print("=" * 80)
    print("IVAN CHATBOT AGENT - COMPREHENSIVE TOKEN & COST ANALYSIS")
    print("=" * 80)

    # 1. System Prompts Analysis
    prompt_loader = PromptLoader()
    canonical_prompt = prompt_loader.load()
    canonical_prompt_tokens = tc.count_tokens(canonical_prompt)
    canonical_prompt_chars = len(canonical_prompt)

    intent_sys_tokens = tc.count_tokens(INTENT_ANALYSIS_SYSTEM_PROMPT)
    intent_template_tokens = tc.count_tokens(INTENT_ANALYSIS_USER_PROMPT_TEMPLATE)

    print("\n--- 1. CORE AGENT PROMPTS ---")
    print(f"Canonical System Prompt (ivan_response_generation.txt):")
    print(f"  Characters: {canonical_prompt_chars:,}")
    print(f"  Tokens:     {canonical_prompt_tokens:,} tokens")
    print(f"Intent Analysis System Prompt:")
    print(f"  Tokens:     {intent_sys_tokens:,} tokens")
    print(f"Intent Analysis User Template:")
    print(f"  Tokens:     {intent_template_tokens:,} tokens")

    # 2. Knowledge Base Documents Analysis (Files on disk)
    kb_dir = Path(__file__).parent.parent / "knowledge_base"
    kb_files = list(kb_dir.glob("*.md"))
    
    total_kb_chars = 0
    total_kb_raw_tokens = 0
    kb_stats = []

    for f in sorted(kb_files, key=lambda x: x.name):
        content = f.read_text(encoding="utf-8")
        chars = len(content)
        tokens = tc.count_tokens(content)
        total_kb_chars += chars
        total_kb_raw_tokens += tokens
        kb_stats.append((f.name, chars, tokens))

    print("\n--- 2. KNOWLEDGE BASE DOCUMENTS (RAW SOURCE FILES) ---")
    print(f"{'Document Name':<42} | {'Chars':<10} | {'Tokens':<10}")
    print("-" * 68)
    for name, chars, tokens in kb_stats:
        print(f"{name:<42} | {chars:<10,} | {tokens:<10,}")
    print("-" * 68)
    print(f"{'TOTAL RAW KB (12 files)':<42} | {total_kb_chars:<10,} | {total_kb_raw_tokens:<10,}")

    # 3. Database Chunks & Vector Store Embeddings Analysis
    engine = create_async_engine(DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    total_db_chunks = 0
    total_db_chunk_tokens = 0
    db_doc_stats = []
    total_conversations = 0
    total_messages = 0

    try:
        async with async_session() as session:
            # Chunk tokens per document in DB
            q = text("""
                SELECT d.name, d.knowledge_base, COUNT(c.id) as chunk_count, SUM(c.token_count) as total_tokens
                FROM documents d
                LEFT JOIN document_chunks c ON d.id = c.document_id
                GROUP BY d.name, d.knowledge_base
                ORDER BY d.name
            """)
            res = await session.execute(q)
            rows = res.fetchall()
            for r in rows:
                doc_name, kb, c_count, c_tokens = r[0], r[1], r[2], r[3] or 0
                total_db_chunks += c_count
                total_db_chunk_tokens += c_tokens
                db_doc_stats.append((doc_name, kb, c_count, c_tokens))

            # Check conversations & messages
            res = await session.execute(text("SELECT COUNT(*) FROM conversations"))
            total_conversations = res.scalar() or 0

            res = await session.execute(text("SELECT COUNT(*) FROM messages"))
            total_messages = res.scalar() or 0

            # Check any token usage in messages metadata
            res = await session.execute(text("""
                SELECT metadata FROM messages WHERE metadata IS NOT NULL AND metadata::text != '{}' LIMIT 5
            """))
            sample_msg_meta = res.fetchall()

    except Exception as e:
        print(f"DB Query Warning: {e}")

    print("\n--- 3. DATABASE CHUNKS & VECTOR EMBEDDINGS (POSTGRES / PGVECTOR) ---")
    print(f"{'Document Name':<40} | {'KB':<22} | {'Chunks':<8} | {'Chunk Tokens':<12}")
    print("-" * 88)
    for name, kb, count, toks in db_doc_stats:
        print(f"{name:<40} | {kb:<22} | {count:<8} | {toks:<12,}")
    print("-" * 88)
    print(f"{'TOTAL INDEXED CHUNKS':<40} | {'':<22} | {total_db_chunks:<8} | {total_db_chunk_tokens:<12,}")

    # Ingestion embedding cost
    emb_model = settings.EMBEDDING_MODEL  # text-embedding-3-small
    emb_pricing = get_model_pricing(emb_model)
    ingestion_cost = calculate_embedding_cost(emb_model, total_db_chunk_tokens)
    print(f"\nEmbedding Model: {emb_model}")
    print(f"Embedding Rate:  ${emb_pricing.input_per_million:.4f} per 1M tokens ($0.02/1M for text-embedding-3-small)")
    print(f"Total One-Time Ingestion Embedding Cost: ${ingestion_cost:.6f} USD (~${ingestion_cost * 100:.4f} cents)")

    # 4. Live Runtime Agent Pipeline Token Breakdown per Turn
    print("\n--- 4. PER-QUERY OPERATIONAL RUNTIME BREAKDOWN ---")
    print("When a user sends a query to Ivan Chatbot, the following steps occur:")
    print("1. Intent Classification (LLM or Regex Deterministic):")
    print("   - Deterministic Regex Fast-Path: 0 tokens, $0.000000")
    print("   - LLM Intent Fallback (gpt-4o-mini): ~350 prompt tokens, ~50 completion tokens = ~$0.000083 USD")
    print("2. Knowledge Retrieval Query Embedding (text-embedding-3-small):")
    print("   - Average user query ~10-20 tokens = ~$0.0000003 USD")
    print("3. Response Generation Prompt Composition:")
    print("   - System Prompt (Canonical Ivan Instructions): 13,877 tokens")
    print("   - Context: Retrieved Chunks (top 5 deduplicated): ~300 - 600 tokens")
    print("   - Conversation History (bounded window): ~100 - 300 tokens")
    print("   - External / Contact / Assessment State: ~50 - 150 tokens")
    print("   - User Question: ~15 tokens")
    print("   Total Input Tokens: ~14,150 - 14,800 tokens")
    print("   Typical Completion Tokens (concise, direct executive style): ~60 tokens (max budget 400)")
    
    # 5. Pricing Models & Rates
    chat_model = settings.DEFAULT_LLM_MODEL  # openai/gpt-4o-mini
    chat_pricing = get_model_pricing(chat_model)
    
    print("\n--- 5. PRICING RATES (OpenAI / OpenRouter) ---")
    print(f"Chat Model: {chat_model}")
    print(f"  Input Tokens (Uncached):        ${chat_pricing.input_per_million:.3f} per 1M tokens ($0.000150 per 1k)")
    print(f"  Input Tokens (Cached Prefix):   ${chat_pricing.cached_input_per_million:.3f} per 1M tokens ($0.000075 per 1k) [50% DISCOUNT]")
    print(f"  Output Tokens:                  ${chat_pricing.output_per_million:.3f} per 1M tokens ($0.000600 per 1k)")
    print(f"Embedding Model: {emb_model}")
    print(f"  Input Tokens:                   ${emb_pricing.input_per_million:.3f} per 1M tokens ($0.000020 per 1k)")

    # 6. Scenarios Calculation
    print("\n--- 6. COST PER QUERY SCENARIOS ---")
    
    scenarios = [
        {
            "name": "Scenario A: Cached Prompt + Deterministic Intent (Typical FAQ / Framework Query)",
            "intent_llm": False,
            "system_tokens": 13877,
            "user_and_context_tokens": 350,
            "cached_tokens": 13877,
            "completion_tokens": 60,
            "embed_tokens": 15,
        },
        {
            "name": "Scenario B: Cached Prompt + LLM Intent Analysis (Complex / Novel Query)",
            "intent_llm": True,
            "system_tokens": 13877,
            "user_and_context_tokens": 400,
            "cached_tokens": 13877,
            "completion_tokens": 70,
            "embed_tokens": 20,
        },
        {
            "name": "Scenario C: Cold / Uncached Query + Deterministic Intent (First query after cache expiry)",
            "intent_llm": False,
            "system_tokens": 13877,
            "user_and_context_tokens": 350,
            "cached_tokens": 0,
            "completion_tokens": 60,
            "embed_tokens": 15,
        },
        {
            "name": "Scenario D: Cold / Uncached Query + LLM Intent Analysis (Cold start complex query)",
            "intent_llm": True,
            "system_tokens": 13877,
            "user_and_context_tokens": 400,
            "cached_tokens": 0,
            "completion_tokens": 70,
            "embed_tokens": 20,
        },
        {
            "name": "Scenario E: Appointment Booking / Action Slot Selection (Pure tool/direct response)",
            "intent_llm": False,
            "system_tokens": 0,
            "user_and_context_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "embed_tokens": 0,
        },
        {
            "name": "Scenario F: Guardrail / Formula Retry (Validation triggered 1 regeneration)",
            "intent_llm": True,
            "system_tokens": 13877 * 2,
            "user_and_context_tokens": 400 * 2,
            "cached_tokens": 13877 * 2,
            "completion_tokens": 140,
            "embed_tokens": 20,
        }
    ]

    for sc in scenarios:
        name = sc["name"]
        embed_cost = calculate_embedding_cost(emb_model, sc["embed_tokens"]) if sc["embed_tokens"] else 0.0
        intent_cost = calculate_llm_cost(chat_model, 350, 50) if sc["intent_llm"] else 0.0
        
        gen_input_tokens = sc["system_tokens"] + sc["user_and_context_tokens"]
        gen_cost = calculate_llm_cost(
            chat_model,
            gen_input_tokens,
            sc["completion_tokens"],
            cached_tokens=sc["cached_tokens"]
        ) if gen_input_tokens > 0 else 0.0
        
        total_cost = embed_cost + intent_cost + gen_cost
        total_input_toks = (350 if sc["intent_llm"] else 0) + gen_input_tokens
        total_output_toks = (50 if sc["intent_llm"] else 0) + sc["completion_tokens"]
        
        print(f"\n* {name}")
        print(f"  Total Input Tokens:  {total_input_toks:,} (Cached: {sc['cached_tokens']:,})")
        print(f"  Total Output Tokens: {total_output_toks:,}")
        print(f"  Embedding Tokens:    {sc['embed_tokens']}")
        print(f"  Cost Breakdown:      Gen: ${gen_cost:.6f} | Intent: ${intent_cost:.6f} | Embed: ${embed_cost:.7f}")
        print(f"  -> Total Query Cost: ${total_cost:.6f} USD (~{total_cost * 100:.3f} cents)")

    # 7. Projected Volume Scaling Table
    print("\n--- 7. PROJECTED VOLUME SCALE COSTS (Typical Cached Production Profile @ $0.0011/query) ---")
    print(f"{'Monthly Query Volume':<22} | {'Input Tokens':<18} | {'Output Tokens':<16} | {'Monthly Cost (USD)':<20} | {'Monthly Cost (INR)':<18}")
    print("-" * 100)
    
    avg_cached_cost_per_query = 0.001119  # from optimized benchmark median
    avg_uncached_cost_per_query = 0.002158 # from baseline median
    usd_to_inr = 87.0  # current approx exchange rate

    for vol in [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000]:
        total_in_tok = vol * 14_250
        total_out_tok = vol * 80
        cost_cached = vol * avg_cached_cost_per_query
        cost_inr = cost_cached * usd_to_inr
        print(f"{vol:<22,}| {total_in_tok:<18,} | {total_out_tok:<16,} | ${cost_cached:<19.2f} | INR {cost_inr:<13.2f}")

    print("\nIf 0% Prompt Caching occurs (worst case cold cache on every request @ $0.0021/query):")
    for vol in [1_000, 10_000, 100_000]:
        cost_uncached = vol * avg_uncached_cost_per_query
        cost_inr = cost_uncached * usd_to_inr
        print(f"  {vol:,} queries: ${cost_uncached:,.2f} USD (INR {cost_inr:,.2f})")


if __name__ == "__main__":
    asyncio.run(analyze_everything())
