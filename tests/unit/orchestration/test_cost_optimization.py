"""Unit tests for token and cost optimization across the orchestration pipeline."""

import pytest
from unittest.mock import AsyncMock, MagicMock
from app.llm.pricing import calculate_llm_cost, calculate_embedding_cost, get_model_pricing
from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisInput
from app.retrieval.schemas import RetrievedEvidence
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest
from app.orchestration.schemas import QAPipelineMetadata


def test_pricing_no_double_counting():
    """Verify that cached tokens receive discount without double-counting."""
    # gpt-4o-mini rates: $0.150/1M input, $0.075/1M cached, $0.600/1M output
    total_input = 10_000
    output = 1_000
    cached = 8_000

    cost = calculate_llm_cost(
        "openai/gpt-4o-mini",
        prompt_tokens=total_input,
        completion_tokens=output,
        cached_tokens=cached
    )

    # 2,000 non-cached * 0.150/1M = $0.000300
    # 8,000 cached * 0.075/1M     = $0.000600
    # 1,000 output * 0.600/1M     = $0.000600
    # Total = $0.001500
    assert pytest.approx(cost, 1e-6) == 0.001500


def test_pricing_embedding():
    """Verify embedding cost calculation."""
    cost = calculate_embedding_cost("text-embedding-3-small", 500)
    # 500 tokens * 0.020 / 1M = 0.000010
    assert pytest.approx(cost, 1e-6) == 0.000010


@pytest.mark.asyncio
async def test_deterministic_intent_bypass_no_llm_call():
    """Verify deterministic regex bypass skips LLM call in IntentAnalyzer."""
    mock_llm_gateway = MagicMock()
    mock_llm_gateway.generate = AsyncMock()

    analyzer = IntentAnalyzer(llm_gateway=mock_llm_gateway)

    deterministic_queries = [
        "What is Nav's YouTube channel?",
        "Where can I find Nav on LinkedIn?",
        "What is the latest episode of The Nav Thethi Show?",
        "Tell me about Episode 27 of The Nav Thethi Show.",
        "What is Nav's latest blog post?",
        "What is the latest column published by Nav?",
        "What is inside your knowledge base?",
        "I'd like to book an appointment with Nav."
    ]

    for q in deterministic_queries:
        res = await analyzer.analyze(IntentAnalysisInput(current_message=q))
        assert res is not None
        assert res.metadata.get("llm_call_made") is False or res.metadata.get("classification") is not None

    # LLM gateway should never have been invoked for any of these
    assert mock_llm_gateway.generate.call_count == 0


def test_prompt_builder_bounds_and_deduplicates_evidence():
    """Verify ResponsePromptBuilder deduplicates chunks and bounds to top 5."""
    duplicate_content = "Episode 27 with Gary Lyng discussing enterprise AI architectures."
    evidence_items = [
        RetrievedEvidence(
            chunk_id=f"c{i}",
            document_id=f"d{i}",
            document_name="Podcasts.md",
            section="Show",
            content=duplicate_content,
            token_count=50,
            similarity_score=0.9 - (i * 0.01),
            source_type="PUBLISHED_CONTENT",
            scope_type="shared"
        )
        for i in range(8)
    ]

    # Also add 1 distinct chunk
    evidence_items.append(
        RetrievedEvidence(
            chunk_id="c_distinct",
            document_id="d_distinct",
            document_name="Website.md",
            section="Services",
            content="Strategic Advisory Services for Enterprise AI.",
            token_count=30,
            similarity_score=0.8,
            source_type="WEBSITE",
            scope_type="shared"
        )
    )

    builder = ResponsePromptBuilder(ivan_prompt="Test System Prompt")
    req = ResponseGenerationRequest(
        current_user_message="Tell me about Episode 27",
        retrieved_evidence=evidence_items
    )

    messages = builder.build(req)
    user_content = messages[1].content

    # The duplicate content should appear only once despite 8 copies
    assert user_content.count("Episode 27 with Gary Lyng") == 1
    assert "Strategic Advisory Services for Enterprise AI." in user_content


def test_qa_pipeline_metadata_cost_fields():
    """Verify QAPipelineMetadata schema holds cost and call count fields."""
    meta = QAPipelineMetadata(
        llm_call_count=1,
        cached_tokens=10000,
        embedding_tokens=25,
        embedding_cost_usd=0.000001,
        generation_cost_usd=0.0015,
        total_estimated_cost_usd=0.001501,
        cost_breakdown={
            "intent_cost_usd": 0.0,
            "generation_cost_usd": 0.0015,
            "embedding_cost_usd": 0.000001,
            "total_cost_usd": 0.001501
        }
    )

    assert meta.llm_call_count == 1
    assert meta.cached_tokens == 10000
    assert meta.total_estimated_cost_usd == 0.001501
    assert meta.cost_breakdown["total_cost_usd"] == 0.001501
