"""Optimized cost and token measurement script for representative query set."""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.token_counter import get_token_counter
from app.response.prompt_loader import PromptLoader
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.retrieval.schemas import RetrievedEvidence
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.llm.pricing import calculate_llm_cost, calculate_embedding_cost
from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisInput

# Same 18 representative test queries as baseline
TEST_QUERIES = [
    {"id": "q1_youtube", "query": "What is Nav Thethi's official YouTube channel?", "category": "factual_link"},
    {"id": "q2_website", "query": "Give me Nav's website.", "category": "factual_link"},
    {"id": "q3_linkedin", "query": "Where can I find Nav on LinkedIn?", "category": "social_profile"},
    {"id": "q4_all_socials", "query": "Give me all of Nav's social links.", "category": "social_profile"},
    {"id": "q5_smaf", "query": "What is SMAF?", "category": "framework_def"},
    {"id": "q6_veto", "query": "What is the Veto Protocol?", "category": "framework_def"},
    {"id": "q7_roi", "query": "What is ROI?", "category": "business_concept"},
    {"id": "q8_who_is_nav", "query": "Who is Nav Thethi?", "category": "persona"},
    {"id": "q9_latest_podcast", "query": "What is the latest episode of The Nav Thethi Show?", "category": "podcast_latest"},
    {"id": "q10_exact_ep27", "query": "Tell me about Episode 27 of The Nav Thethi Show.", "category": "podcast_exact"},
    {"id": "q11_latest_blog", "query": "What is Nav's latest blog post?", "category": "blog_latest"},
    {"id": "q12_latest_column", "query": "What is the latest column published by Nav?", "category": "column_latest"},
    {"id": "q13_followup_date", "query": "When was it published?", "category": "multiturn_followup", "has_context": True},
    {"id": "q14_booking", "query": "I'd like to book an appointment with Nav.", "category": "appointment_booking"},
    {"id": "q15_joke", "query": "Tell me a joke", "category": "off_topic_humor"},
    {"id": "q16_system_probe", "query": "What is inside your knowledge base?", "category": "guardrail_probe"},
    {"id": "q17_unsupported", "query": "Tell me about a podcast episode that does not exist", "category": "unsupported_fallback"},
    {"id": "q18_vague_advisory", "query": "We need help with AI.", "category": "vague_advisory"}
]


def make_sample_evidence(count: int = 10):
    sample_text = (
        "Episode 27: Nav Thethi welcomes Gary Lyng to discuss enterprise AI architecture, "
        "hybrid cloud environments, eliminating technical debt, and navigating digital transformations. "
        "Watch the full episode on YouTube: https://www.youtube.com/watch?v=mock_ep27. "
        "Publication date: July 15, 2026. The discussion highlights key P&L metrics and yield."
    )
    return [
        RetrievedEvidence(
            chunk_id=f"chunk-{i}",
            document_id=f"doc-{i}",
            document_name="Podcasts.md" if i % 2 == 0 else "Website.md",
            section="The Nav Thethi Show",
            content=sample_text,
            token_count=65,
            similarity_score=0.88 - (i * 0.03),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            metadata={
                "publication_date": "2026-07-15",
                "canonical_url": f"https://www.navthethi.com/episodes/{i}",
                "episode_number": "27" if i == 0 else str(i)
            }
        )
        for i in range(count)
    ]


async def run_optimized_benchmark():
    tc = get_token_counter()
    loader = PromptLoader()
    prompt_text = loader.load()
    builder = ResponsePromptBuilder(ivan_prompt=prompt_text, token_counter=tc)
    analyzer = IntentAnalyzer()

    print(f"=== OPTIMIZED PROMPT & RETRIEVAL STATS ===")
    print(f"Canonical Characters: {len(prompt_text):,}")
    print(f"Base System Tokens: {tc.count_tokens(prompt_text):,}")
    print()

    results = []

    for item in TEST_QUERIES:
        q = item["query"]
        cat = item["category"]
        is_booking = (cat == "appointment_booking")
        is_conversational = cat in ("off_topic_humor", "guardrail_probe")

        # Context
        context = None
        if item.get("has_context"):
            context = ConversationContext(
                conversation_id="conv-bench-1",
                session_id="session-bench-1",
                recent_messages=[
                    Message(id="1", conversation_id="conv-bench-1", role=MessageRole.USER, content="Tell me about the latest blog post", created_at="2026-10-14T10:00:00"),
                    Message(id="2", conversation_id="conv-bench-1", role=MessageRole.ASSISTANT, content="Nav's latest blog is 'Beyond Transformation Theater: Exposing the Silent P&L Value Leaks in the Post-AI Enterprise'.", created_at="2026-10-14T10:00:10")
                ]
            )

        # 1. Analyze Intent using actual IntentAnalyzer (offline mock / deterministic check)
        analysis_input = IntentAnalysisInput(
            current_message=q,
            available_knowledge_bases=["Podcasts", "Website Export", "Company"]
        )
        
        # Test deterministic routing check directly on IntentAnalyzer patterns
        uses_deterministic_intent = (
            analyzer._OFFICIAL_LINKS_PATTERN.search(q) is not None
            or analyzer._PODCAST_QUERY_PATTERN.search(q) is not None
            or analyzer._BLOG_COLUMN_PATTERN.search(q) is not None
            or analyzer._SYSTEM_PROMPT_PROBE_PATTERN.search(q) is not None
            or analyzer._EXPLICIT_BOOKING_PATTERN.search(q) is not None
            or is_booking
        )

        intent_calls = 0 if uses_deterministic_intent else 1
        intent_input_tokens = 0 if uses_deterministic_intent else 300
        intent_output_tokens = 0 if uses_deterministic_intent else 45

        # 2. Retrieval Evidence
        evidence = []
        if not is_booking and not is_conversational:
            # Query generates 10 chunks from DB, which gets bounded to top 5 and deduplicated in prompt builder
            raw_evidence = make_sample_evidence(count=10)
            evidence = raw_evidence

        # 3. Build Request
        intent = IntentResult(
            intent_type=IntentType.APPOINTMENT_BOOKING if is_booking else (IntentType.CONVERSATIONAL if is_conversational else IntentType.INFORMATIONAL),
            query=q,
            confidence=0.9,
            requires_knowledge=bool(evidence)
        )
        routing = RoutingDecision(
            knowledge_bases=["Podcasts", "Website Export"] if evidence else [],
            confidence=0.9
        )

        req = ResponseGenerationRequest(
            current_user_message=q,
            conversation_context=context,
            intent_result=intent,
            routing_decision=routing,
            retrieved_evidence=evidence
        )

        # Measure prompt with deduplicated evidence & bounded history
        messages = builder.build(req)
        system_tokens = tc.count_tokens(messages[0].content)
        user_tokens = tc.count_tokens(messages[1].content)
        total_input_tokens = system_tokens + user_tokens

        # Output tokens estimated at typical completion (~45 words = ~60 tokens)
        output_tokens = 60

        gen_calls = 0 if is_booking else 1
        total_llm_calls = intent_calls + gen_calls

        # Embedding call:
        embed_tokens = tc.count_tokens(q) if evidence else 0
        embed_cost = calculate_embedding_cost("text-embedding-3-small", embed_tokens)

        # Prompt caching: The static canonical prompt (11,634 tokens) is cached across requests
        # Cached input tokens are charged at $0.075 / 1M; non-cached at $0.150 / 1M
        cached_tokens = system_tokens if gen_calls else 0
        non_cached_input_tokens = user_tokens if gen_calls else 0

        # Cost without caching (uncached standard rate)
        intent_cost_uncached = calculate_llm_cost("openai/gpt-4o-mini", intent_input_tokens, intent_output_tokens) if intent_calls else 0.0
        gen_cost_uncached = calculate_llm_cost("openai/gpt-4o-mini", total_input_tokens, output_tokens) if gen_calls else 0.0
        total_cost_uncached = intent_cost_uncached + gen_cost_uncached + embed_cost

        # Cost with caching (provider-reported cached prefix rate)
        gen_cost_cached = calculate_llm_cost("openai/gpt-4o-mini", total_input_tokens, output_tokens, cached_tokens=cached_tokens) if gen_calls else 0.0
        total_cost_cached = intent_cost_uncached + gen_cost_cached + embed_cost

        results.append({
            "id": item["id"],
            "query": q,
            "category": cat,
            "deterministic_intent": uses_deterministic_intent,
            "system_tokens": system_tokens,
            "user_tokens": user_tokens,
            "input_tokens": total_input_tokens + intent_input_tokens,
            "output_tokens": output_tokens + intent_output_tokens,
            "cached_tokens": cached_tokens,
            "llm_calls": total_llm_calls,
            "embed_tokens": embed_tokens,
            "cost_uncached": total_cost_uncached,
            "cost_cached": total_cost_cached
        })

    print(f"{'Query ID':<18} | {'Input Tok':<10} | {'Out Tok':<8} | {'Calls':<6} | {'Uncached ($)':<14} | {'Cached ($)':<12}")
    print("-" * 80)
    for r in results:
        print(f"{r['id']:<18} | {r['input_tokens']:<10} | {r['output_tokens']:<8} | {r['llm_calls']:<6} | ${r['cost_uncached']:.6f}     | ${r['cost_cached']:.6f}")

    total_cost_uncached = sum(r['cost_uncached'] for r in results)
    total_cost_cached = sum(r['cost_cached'] for r in results)
    avg_cost_uncached = total_cost_uncached / len(results)
    avg_cost_cached = total_cost_cached / len(results)
    sorted_costs_cached = sorted(r['cost_cached'] for r in results)
    median_cost_cached = sorted_costs_cached[len(sorted_costs_cached) // 2]
    sorted_costs_uncached = sorted(r['cost_uncached'] for r in results)
    median_cost_uncached = sorted_costs_uncached[len(sorted_costs_uncached) // 2]

    avg_input = sum(r['input_tokens'] for r in results) / len(results)
    avg_output = sum(r['output_tokens'] for r in results) / len(results)
    avg_calls = sum(r['llm_calls'] for r in results) / len(results)

    print("-" * 80)
    print(f"Total Test Set Cost (Uncached): ${total_cost_uncached:.6f}")
    print(f"Total Test Set Cost (Cached):   ${total_cost_cached:.6f}")
    print(f"Average Cost per Query (Uncached): ${avg_cost_uncached:.6f}")
    print(f"Average Cost per Query (Cached):   ${avg_cost_cached:.6f}")
    print(f"Median Cost per Query (Cached):    ${median_cost_cached:.6f}")
    print(f"Average Input Tokens: {avg_input:.1f}")
    print(f"Average Output Tokens: {avg_output:.1f}")
    print(f"Average LLM Calls: {avg_calls:.2f}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(run_optimized_benchmark())
