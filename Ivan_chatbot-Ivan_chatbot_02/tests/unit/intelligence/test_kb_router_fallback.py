"""Test KB router fallback behavior and KB filter construction."""

import pytest
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentResult, IntentType


def test_fallback_with_low_confidence_should_set_kb_filter():
    """Test that low confidence fallback still sets knowledge_base_filters."""
    router = KBRouter()

    intent = IntentResult(
        query="What services does Nav Thethi provide?",
        intent_type=IntentType.UNKNOWN,
        topics=[],
        selected_knowledge_bases=[],
        confidence=0.4,  # Below DYNAMIC_ROUTING_MIN_CONFIDENCE
        requires_knowledge=True
    )

    available_knowledge_bases = ["Nav Persona", "Governance Framework", "Company"]

    routing = router.route(intent, available_knowledge_bases=available_knowledge_bases)

    # When in fallback with persona scope, knowledge_base_filters should include the persona's KB
    # Currently it's None, which is the bug
    assert routing.knowledge_base_filters is not None, (
        "knowledge_base_filters should not be None in fallback mode"
    )
    assert "Nav Persona" in routing.knowledge_base_filters, (
        "knowledge_base_filters should include Nav Persona when persona scope is enabled"
    )


def test_fallback_without_topics_should_use_canonical_kb_name():
    """Test that fallback uses canonical KB name, not persona_id."""
    router = KBRouter()

    intent = IntentResult(
        query="What services does Nav Thethi provide?",
        intent_type=IntentType.UNKNOWN,
        topics=[],
        selected_knowledge_bases=[],
        confidence=0.4,
        requires_knowledge=True
    )

    available_knowledge_bases = ["Nav Persona", "Governance Framework"]

    routing = router.route(intent, available_knowledge_bases=available_knowledge_bases)

    # knowledge_bases should contain canonical KB name, not just persona_id
    assert routing.knowledge_base_filters is not None
    assert routing.knowledge_base_filters == ["Nav Persona"], (
        "knowledge_base_filters should be canonical KB name 'Nav Persona', not persona_id 'nav'"
    )


def test_high_confidence_sets_kb_filter_correctly():
    """Test that high confidence routing sets KB filter correctly."""
    router = KBRouter()

    intent = IntentResult(
        query="What services does Nav Thethi provide?",
        intent_type=IntentType.PERSONA,
        topics=["nav_persona"],
        selected_knowledge_bases=["Nav Persona"],
        confidence=0.8,  # Above threshold
        requires_knowledge=True
    )

    available_knowledge_bases = ["Nav Persona", "Governance Framework"]

    routing = router.route(intent, available_knowledge_bases=available_knowledge_bases)

    assert routing.knowledge_base_filters == ["Nav Persona"]
    assert routing.persona_id == "nav"


def test_to_retrieval_query_preserves_kb_filter():
    """Test that to_retrieval_query preserves knowledge_base_filters."""
    router = KBRouter()

    intent = IntentResult(
        query="What services does Nav Thethi provide?",
        intent_type=IntentType.PERSONA,
        topics=["nav_persona"],
        selected_knowledge_bases=["Nav Persona"],
        confidence=0.8,
        requires_knowledge=True
    )

    available_knowledge_bases = ["Nav Persona"]
    routing = router.route(intent, available_knowledge_bases=available_knowledge_bases)

    retrieval_query = router.to_retrieval_query(routing, "What services does Nav Thethi provide?")

    assert retrieval_query.knowledge_base_filters == ["Nav Persona"]
    assert retrieval_query.scope.include_persona is True
    assert retrieval_query.scope.persona_id == "nav"


def test_fallback_with_persona_scope_should_not_search_all_kbs():
    """Test that fallback with persona scope doesn't search across all KBs."""
    router = KBRouter()

    intent = IntentResult(
        query="Who is Nav?",
        intent_type=IntentType.UNKNOWN,
        topics=[],
        selected_knowledge_bases=[],
        confidence=0.4,
        requires_knowledge=True
    )

    available_knowledge_bases = ["Nav Persona", "Company", "Governance Framework"]
    routing = router.route(intent, available_knowledge_bases=available_knowledge_bases)

    # Should filter to Nav Persona KB, not search all KBs
    assert routing.knowledge_base_filters is not None
    assert routing.knowledge_base_filters == ["Nav Persona"]
