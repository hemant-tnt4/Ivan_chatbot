"""Integration tests for RAG routing/scope integration.

Tests verify that:
1. KB routing decisions and retrieval filters use the same canonical identifiers
2. Persona-scoped retrieval respects persona_id boundaries
3. Shared/global knowledge access works correctly
4. Evaluation harness maps expected_knowledge_base to correct retrieval filters
5. No unintended cross-persona retrieval occurs
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from sqlalchemy.ext.asyncio import AsyncSession

from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentResult, IntentType, KnownTopic
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope, ScopeType
from app.retrieval.evaluator import RetrievalEvaluator
from app.retrieval.evaluation_dataset import EVALUATION_DATASET


@pytest.mark.asyncio
async def test_nav_persona_routing_maps_to_correct_scope():
    """Test that Nav Persona routing decisions map to persona scope with nav persona_id."""
    router = KBRouter()

    intent = IntentResult(
        query="Who is Nav?",
        intent_type=IntentType.PERSONA,
        topics=["nav_persona"],
        selected_knowledge_bases=["Nav Persona"],
        confidence=0.9,
        requires_knowledge=True
    )

    routing = router.route(intent, available_knowledge_bases=["Nav Persona"])

    # Verify routing decision
    assert routing.persona_id == "nav"
    assert routing.knowledge_base_filters == ["Nav Persona"]
    assert routing.metadata["scopes"] == ["persona"]

    # Verify retrieval query uses correct scope
    retrieval_query = router.to_retrieval_query(routing, "Who is Nav?")
    assert retrieval_query.scope.include_persona is True
    assert retrieval_query.scope.include_shared is False
    assert retrieval_query.scope.include_global is False
    assert retrieval_query.scope.persona_id == "nav"
    assert retrieval_query.knowledge_base_filters == ["Nav Persona"]


@pytest.mark.asyncio
async def test_maturity_code_routing_maps_to_shared_scope():
    """Test that Governance Framework routing decisions map to shared scope."""
    router = KBRouter()

    intent = IntentResult(
        query="What is the MATURITY Code?",
        intent_type=IntentType.FRAMEWORK,
        topics=["maturity_code"],
        selected_knowledge_bases=["Governance Framework"],
        confidence=0.9,
        requires_knowledge=True
    )

    routing = router.route(intent, available_knowledge_bases=["Governance Framework"])

    # Verify routing decision
    assert routing.persona_id is None
    assert routing.knowledge_base_filters == ["Governance Framework"]
    assert "shared" in routing.metadata["scopes"]

    # Verify retrieval query uses correct scope
    retrieval_query = router.to_retrieval_query(routing, "What is the MATURITY Code?")
    assert retrieval_query.scope.include_shared is True
    assert retrieval_query.scope.include_persona is False
    assert retrieval_query.scope.persona_id is None
    assert retrieval_query.knowledge_base_filters == ["Governance Framework"]


@pytest.mark.asyncio
async def test_global_rules_routing_maps_to_global_scope():
    """Test that Global Rules routing decisions map to global scope (and shared as per STRATEGIC intent)."""
    router = KBRouter()

    intent = IntentResult(
        query="What are the global rules?",
        intent_type=IntentType.STRATEGIC,
        topics=["global_rules"],
        selected_knowledge_bases=["Global Rules"],
        confidence=0.9,
        requires_knowledge=True
    )

    routing = router.route(intent, available_knowledge_bases=["Global Rules"])

    # Verify routing decision
    assert routing.persona_id is None
    assert routing.knowledge_base_filters == ["Global Rules"]
    assert "global" in routing.metadata["scopes"]
    # STRATEGIC intent includes both global and shared scopes
    assert "shared" in routing.metadata["scopes"]

    # Verify retrieval query uses correct scope
    retrieval_query = router.to_retrieval_query(routing, "What are the global rules?")
    assert retrieval_query.scope.include_global is True
    # STRATEGIC intent includes shared scope
    assert retrieval_query.scope.include_shared is True
    assert retrieval_query.scope.include_persona is False
    assert retrieval_query.scope.persona_id is None
    assert retrieval_query.knowledge_base_filters == ["Global Rules"]


@pytest.mark.asyncio
async def test_evaluation_uses_correct_kb_filter_for_nav_persona():
    """Test that evaluation harness maps Nav Persona to persona scope with nav persona_id."""
    session = AsyncMock(spec=AsyncSession)
    embedding_service = MagicMock()
    embedding_service.embed_text = AsyncMock(return_value=[0.1] * 1536)

    evaluator = RetrievalEvaluator(session, embedding_service)

    # Find a Nav Persona query from the dataset
    nav_queries = [q for q in EVALUATION_DATASET if q.expected_knowledge_base == "Nav Persona"]
    if not nav_queries:
        pytest.skip("No Nav Persona queries in evaluation dataset")

    query = nav_queries[0]

    # Mock the retriever to capture the query used
    original_retrieve = evaluator.retriever.retrieve
    captured_queries = []

    async def mock_retrieve(retrieval_query):
        captured_queries.append(retrieval_query)
        # Return empty result for this test
        from app.retrieval.schemas import RetrievalResult
        return RetrievalResult(
            query=retrieval_query.query_text,
            evidence=[],
            total_found=0,
            retrieval_metadata={}
        )

    evaluator.retriever.retrieve = mock_retrieve

    await evaluator._evaluate_single_query(query, top_k=10)

    # Verify the retrieval query used correct KB filter and scope
    assert len(captured_queries) == 1
    retrieval_query = captured_queries[0]
    assert retrieval_query.knowledge_base_filters == ["Nav Persona"]
    assert retrieval_query.scope.include_persona is True
    assert retrieval_query.scope.include_shared is False
    assert retrieval_query.scope.include_global is False
    assert retrieval_query.scope.persona_id == "nav"


@pytest.mark.asyncio
async def test_evaluation_uses_correct_kb_filter_for_governance_framework():
    """Test that evaluation harness maps Governance Framework to shared scope."""
    session = AsyncMock(spec=AsyncSession)
    embedding_service = MagicMock()
    embedding_service.embed_text = AsyncMock(return_value=[0.1] * 1536)

    evaluator = RetrievalEvaluator(session, embedding_service)

    # Find a Governance Framework query from the dataset
    gov_queries = [q for q in EVALUATION_DATASET if q.expected_knowledge_base == "Governance Framework"]
    if not gov_queries:
        pytest.skip("No Governance Framework queries in evaluation dataset")

    query = gov_queries[0]

    # Mock the retriever to capture the query used
    captured_queries = []

    async def mock_retrieve(retrieval_query):
        captured_queries.append(retrieval_query)
        from app.retrieval.schemas import RetrievalResult
        return RetrievalResult(
            query=retrieval_query.query_text,
            evidence=[],
            total_found=0,
            retrieval_metadata={}
        )

    evaluator.retriever.retrieve = mock_retrieve

    await evaluator._evaluate_single_query(query, top_k=10)

    # Verify the retrieval query used correct KB filter and scope
    assert len(captured_queries) == 1
    retrieval_query = captured_queries[0]
    assert retrieval_query.knowledge_base_filters == ["Governance Framework"]
    assert retrieval_query.scope.include_shared is True
    assert retrieval_query.scope.include_persona is False
    # Governance Framework is shared scope, so global is False
    assert retrieval_query.scope.include_global is False
    assert retrieval_query.scope.persona_id is None


@pytest.mark.asyncio
async def test_cross_persona_retrieval_isolated():
    """Test that persona-scoped retrieval does not return shared/global chunks."""
    # This test would require actual database with data to verify
    # For now, we verify the query construction prevents cross-persona retrieval
    router = KBRouter()

    intent = IntentResult(
        query="Who is Nav?",
        intent_type=IntentType.PERSONA,
        topics=["nav_persona"],
        selected_knowledge_bases=["Nav Persona"],
        confidence=0.9,
        requires_knowledge=True
    )

    routing = router.route(intent, available_knowledge_bases=["Nav Persona"])
    retrieval_query = router.to_retrieval_query(routing, "Who is Nav?")

    # Verify scope is persona-only (no shared/global)
    assert retrieval_query.scope.include_persona is True
    assert retrieval_query.scope.include_shared is False
    assert retrieval_query.scope.include_global is False
    assert retrieval_query.scope.persona_id == "nav"

    # The retriever's _build_search_query uses these scope conditions:
    # include_persona + persona_id="nav" will only match chunks with:
    # scope_type="persona" AND persona_id="nav"
    # This excludes shared/global chunks which have persona_id=null


@pytest.mark.asyncio
async def test_informational_intent_includes_multiple_scopes():
    """Test that informational intent can search across persona, shared, and global."""
    router = KBRouter()

    intent = IntentResult(
        query="Tell me about AI strategy",
        intent_type=IntentType.INFORMATIONAL,
        topics=["ai_strategy"],
        selected_knowledge_bases=["Governance Framework"],
        confidence=0.9,
        requires_knowledge=True
    )

    routing = router.route(intent, available_knowledge_bases=["Governance Framework"])

    # Informational intent should include shared and global scopes
    assert "shared" in routing.metadata["scopes"]
    assert "global" in routing.metadata["scopes"]

    retrieval_query = router.to_retrieval_query(routing, "Tell me about AI strategy")
    assert retrieval_query.scope.include_shared is True
    assert retrieval_query.scope.include_global is True


@pytest.mark.asyncio
async def test_conversational_intent_has_no_retrieval():
    """Test that conversational intent returns empty routing with no retrieval needed."""
    router = KBRouter()

    intent = IntentResult(
        query="Hello",
        intent_type=IntentType.CONVERSATIONAL,
        topics=[],
        selected_knowledge_bases=[],
        confidence=0.9,
        requires_knowledge=False
    )

    routing = router.route(intent, available_knowledge_bases=[])

    # Verify no knowledge bases selected
    assert routing.knowledge_bases == []
    assert routing.knowledge_base_filters is None
    assert routing.persona_id is None

    # Verify retrieval query would have no scopes selected
    retrieval_query = router.to_retrieval_query(routing, "Hello")
    assert retrieval_query.scope.include_persona is False
    assert retrieval_query.scope.include_shared is False
    assert retrieval_query.scope.include_global is False


def test_kb_router_canonical_kb_mappings():
    """Test that KB router has correct canonical KB name mappings."""
    router = KBRouter()

    # Verify canonical KB names match ingestion/loader.py KB_CLASSIFICATION_MAP
    assert KnownTopic.NAV_PERSONA in router.TOPIC_TO_KNOWLEDGE_BASES
    assert router.TOPIC_TO_KNOWLEDGE_BASES[KnownTopic.NAV_PERSONA] == ["Nav Persona"]

    assert KnownTopic.MATURITY_CODE in router.TOPIC_TO_KNOWLEDGE_BASES
    # Governance Framework for core Code, Company for Veto Protocol governance
    assert router.TOPIC_TO_KNOWLEDGE_BASES[KnownTopic.MATURITY_CODE] == ["Governance Framework", "Company"]

    assert KnownTopic.SMAF in router.TOPIC_TO_KNOWLEDGE_BASES
    # SMAF Framework for pillars/stages, Company for scoring methodology
    assert router.TOPIC_TO_KNOWLEDGE_BASES[KnownTopic.SMAF] == ["SMAF Framework", "Company"]

    assert KnownTopic.GLOBAL_RULES in router.TOPIC_TO_KNOWLEDGE_BASES
    assert router.TOPIC_TO_KNOWLEDGE_BASES[KnownTopic.GLOBAL_RULES] == ["Global Rules"]


def test_evaluation_dataset_uses_canonical_kb_names():
    """Test that evaluation dataset uses canonical KB names matching ingestion."""
    # Sample a few queries to verify KB names are canonical
    nav_queries = [q for q in EVALUATION_DATASET if "Nav" in q.expected_document]
    for query in nav_queries:
        if query.expected_knowledge_base:
            assert query.expected_knowledge_base in [
                "Nav Persona",
                "Governance Framework",
                "SMAF Framework",
                "Company",
                "Digital Transformation",
                "Media",
                "Podcasts",
                "Website Export",
                "Global Rules"
            ], f"Query '{query.query_text}' has non-canonical KB: {query.expected_knowledge_base}"

    maturity_queries = [q for q in EVALUATION_DATASET if "Maturity Code" in q.expected_document]
    for query in maturity_queries:
        if query.expected_knowledge_base:
            assert query.expected_knowledge_base == "Governance Framework"
