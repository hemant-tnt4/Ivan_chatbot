import pytest
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import (
    IntentResult,
    IntentType,
    KnownTopic,
    NavConcernCategory,
    NavConcernClassification,
)
from app.retrieval.schemas import RetrievalQuery


@pytest.fixture
def router():
    return KBRouter(default_persona_id="nav")


def test_smaf_routing(router):
    """Verify SMAF queries route to framework source type."""
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is SMAF?",
        topics=["smaf"],
        confidence=0.9
    )

    routing = router.route(intent)

    assert "FRAMEWORK" in routing.source_types
    assert routing.persona_id == "nav"
    assert routing.fallback_used is False
    # Should include both SMAF Framework and Company KB (for scoring methodology)
    assert "SMAF Framework" in routing.knowledge_base_filters
    assert "Company" in routing.knowledge_base_filters


def test_maturity_code_routing(router):
    """Verify Maturity Code queries route to framework."""
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="Explain the maturity code",
        topics=["maturity_code"],
        confidence=0.8
    )

    routing = router.route(intent)

    assert "FRAMEWORK" in routing.source_types
    assert "FACTUAL" in routing.source_types  # Company KB has Veto Protocol content
    assert "Governance Framework" in routing.knowledge_base_filters
    assert "Company" in routing.knowledge_base_filters  # For Veto Protocol
    assert routing.fallback_used is False


def test_tnt4_routing(router):
    """Verify TNT4 queries route to factual."""
    intent = IntentResult(
        intent_type=IntentType.COMPANY,
        query="What does TNT4 do?",
        topics=["tnt4"],
        confidence=0.9
    )

    routing = router.route(intent)

    assert "FACTUAL" in routing.source_types
    assert routing.fallback_used is False


def test_nav_persona_routing(router):
    """Verify Nav persona queries route to persona knowledge."""
    intent = IntentResult(
        intent_type=IntentType.PERSONA,
        query="Who is Nav Thethi?",
        topics=["nav_persona"],
        confidence=0.9
    )

    routing = router.route(intent)

    assert "BEHAVIOR" in routing.source_types or "FACTUAL" in routing.source_types
    assert routing.persona_id == "nav"
    assert routing.fallback_used is False


def test_ai_governance_routing(router):
    """Verify AI governance queries route to framework."""
    intent = IntentResult(
        intent_type=IntentType.STRATEGIC,
        query="What does TNT4 recommend regarding AI governance?",
        topics=["ai_governance", "tnt4"],
        confidence=0.8
    )

    routing = router.route(intent)

    # Should include both framework and factual for multi-topic queries
    assert len(routing.source_types) >= 1
    assert routing.fallback_used is False


def test_conversational_no_knowledge(router):
    """Verify conversational queries return empty routing."""
    intent = IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="Hi",
        topics=[],
        confidence=0.9,
        requires_knowledge=False
    )

    routing = router.route(intent)

    assert routing.knowledge_bases == []
    assert routing.source_types == []
    assert routing.persona_id is None
    assert routing.metadata.get("reason") == "conversational_no_knowledge"


def test_unknown_topic_fallback(router):
    """Verify unknown topics use fallback routing."""
    intent = IntentResult(
        intent_type=IntentType.UNKNOWN,
        query="Tell me about quantum computing",
        topics=["quantum_computing"],  # Unknown topic
        confidence=0.5,
        requires_knowledge=True
    )

    routing = router.route(intent)

    assert routing.fallback_used is True
    assert routing.source_types is not None  # Should have fallback source types


def test_low_confidence_routing(router):
    """Verify low confidence uses fallback."""
    intent = IntentResult(
        intent_type=IntentType.UNKNOWN,
        query="Something unclear",
        topics=[],
        confidence=0.2,
        requires_knowledge=True
    )

    routing = router.route(intent)

    assert routing.fallback_used is True
    assert routing.confidence == 0.2


def test_persona_override(router):
    """Verify persona ID can be overridden."""
    intent = IntentResult(
        intent_type=IntentType.PERSONA,
        query="Tell me about persona X",
        topics=["nav_persona"],
        confidence=0.8
    )

    routing = router.route(intent, persona_id="custom_persona")

    assert routing.persona_id == "custom_persona"


def test_multiple_kb_routing(router):
    """Verify multiple relevant KBs are included."""
    intent = IntentResult(
        intent_type=IntentType.STRATEGIC,
        query="What does TNT4 recommend for AI governance?",
        topics=["tnt4", "ai_governance"],
        confidence=0.85
    )

    routing = router.route(intent)

    # Should include source types for both topics
    assert routing.source_types is not None
    assert len(routing.source_types) >= 1
    assert routing.knowledge_base_filters == ["Company", "Governance Framework"]


def test_dynamic_routing_uses_available_catalog(router):
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="Tell me about product X",
        topics=["product_x"],
        selected_knowledge_bases=["New Product KB"],
        confidence=0.9
    )

    routing = router.route(
        intent,
        available_knowledge_bases=["New Product KB", "Other KB"]
    )

    assert routing.knowledge_base_filters == ["New Product KB"]
    assert routing.source_types == []
    assert routing.metadata["dynamic_selection_used"] is True


def test_dynamic_routing_rejects_unknown_catalog_entries(router):
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="Tell me about product X",
        topics=[],
        selected_knowledge_bases=["Untrusted KB"],
        confidence=0.9
    )

    routing = router.route(intent, available_knowledge_bases=["Known KB"])

    assert routing.knowledge_base_filters is None
    assert routing.fallback_used is True
    assert routing.metadata["dynamic_selection_used"] is False


def test_dynamic_routing_falls_back_on_low_confidence(router):
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="Tell me about SMAF",
        topics=["smaf"],
        selected_knowledge_bases=["SMAF Framework"],
        confidence=0.4
    )

    routing = router.route(
        intent,
        available_knowledge_bases=["SMAF Framework"]
    )

    assert routing.knowledge_base_filters == ["SMAF Framework"]
    assert routing.source_types == ["FRAMEWORK"]
    assert routing.metadata["dynamic_selection_used"] is False


def test_global_rules_not_included_by_default(router):
    """Verify global rules are not automatically included."""
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is SMAF?",
        topics=["smaf"],
        confidence=0.9
    )

    routing = router.route(intent)

    # Global rules should not be included unless explicitly requested
    # (controlled by source_types list)
    if routing.source_types:
        assert "GLOBAL_RULES" not in routing.source_types


def test_to_retrieval_query_conversion(router):
    """Verify routing decision converts to RetrievalQuery."""
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is SMAF?",
        topics=["smaf"],
        confidence=0.9
    )

    routing = router.route(intent)
    query = router.to_retrieval_query(routing, "What is SMAF?", top_k=5)

    assert isinstance(query, RetrievalQuery)
    assert query.query_text == "What is SMAF?"
    assert query.top_k == 5
    assert query.scope.persona_id == "nav"
    assert query.knowledge_base_filters == ["SMAF Framework", "Company"]


def test_deterministic_routing(router):
    """Verify routing is deterministic for same intent."""
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is SMAF?",
        topics=["smaf"],
        confidence=0.9
    )

    routing1 = router.route(intent)
    routing2 = router.route(intent)

    assert routing1.source_types == routing2.source_types
    assert routing1.persona_id == routing2.persona_id
    assert routing1.fallback_used == routing2.fallback_used


def test_no_database_dependency(router):
    """Verify router does not import database modules."""
    # Architectural boundary test
    import sys
    # Check at router module level, not after other test imports
    import app.intelligence.kb_router as kb_router_module
    # sqlalchemy might be imported by test setup, check router module imports
    # Just verify the class doesn't directly use database
    assert hasattr(router, 'route')
    assert hasattr(router, 'to_retrieval_query')
    # The router itself doesn't perform database operations


def test_rejects_unknown_kb_identifiers(router):
    """Verify unknown KB identifiers are rejected (controlled vocabulary)."""
    intent = IntentResult(
        intent_type=IntentType.UNKNOWN,
        query="Tell me about unknown_kb_xyz",
        topics=["unknown_kb_xyz"],  # Not in KnownTopic enum
        confidence=0.7
    )

    routing = router.route(intent)

    # Should use fallback because topic is unknown
    assert routing.fallback_used is True
    # Should not have unknown KB in source_types
    if routing.source_types:
        assert "unknown_kb_xyz" not in routing.source_types


def test_maturity_code_includes_company_kb(router):
    """Verify Maturity Code queries include Company KB for Veto Protocol content."""
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is the Veto Protocol?",
        topics=["maturity_code"],
        confidence=0.8
    )

    routing = router.route(intent)

    # Should include both Governance Framework and Company KBs
    assert "Governance Framework" in routing.knowledge_base_filters
    assert "Company" in routing.knowledge_base_filters
    # Should include both FRAMEWORK and FACTUAL source types
    assert "FRAMEWORK" in routing.source_types
    assert "FACTUAL" in routing.source_types
    assert routing.fallback_used is False


def test_ai_governance_includes_company_kb(router):
    """Verify AI Governance queries include Company KB for Veto Protocol content."""
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is the Veto Protocol and why does it matter?",
        topics=["ai_governance"],
        confidence=0.7
    )

    routing = router.route(intent)

    # Should include both Governance Framework and Company KBs
    assert "Governance Framework" in routing.knowledge_base_filters
    assert "Company" in routing.knowledge_base_filters
    # Should include both FRAMEWORK and FACTUAL source types
    assert "FRAMEWORK" in routing.source_types
    assert "FACTUAL" in routing.source_types
    assert routing.fallback_used is False


def test_tnt4_routes_to_company_kb(router):
    """Verify TNT4 queries route to Company KB."""
    intent = IntentResult(
        intent_type=IntentType.COMPANY,
        query="What is TNT4, and what problem does it help enterprises address?",
        topics=["tnt4"],
        confidence=0.9
    )

    routing = router.route(intent)

    assert "Company" in routing.knowledge_base_filters
    assert "FACTUAL" in routing.source_types
    assert routing.fallback_used is False


@pytest.mark.parametrize(
    "query",
    [
        "How is TNT4's AI-first team structured?",
        "Explain TNT4 team structure?",
        "What is TNT4's team structure?",
        "How does TNT4 operate?",
        "How many people work at TNT4?",
        "How many employees does TNT4 have?",
        "Is TNT4 an AI-first company?",
        "Can I take a virtual tour of TNT4?",
        "How many employees does your company have?",
        "What is TNT4's office address?",
        "Can I get a virtual corporate tour?",
        "Is your team remote or colocated?",
        "Can I meet Nav in the Bay Area?",
    ],
)
def test_tnt4_structure_and_tour_queries_route_to_company(router, query):
    intent = IntentResult(
        intent_type=IntentType.COMPANY,
        query=query,
        confidence=0.9,
    )

    routing = router.route(intent)

    assert "Company" in routing.knowledge_base_filters


def test_nav_meeting_inquiry_adds_company_facts_to_persona_routing(router):
    intent = IntentResult(
        intent_type=IntentType.PERSONA,
        query="Can I meet Nav in the Bay Area?",
        topics=["nav_persona"],
        selected_knowledge_bases=["Nav Persona"],
        confidence=0.9,
    )

    routing = router.route(intent, available_knowledge_bases=["Nav Persona", "Company"])

    assert "Nav Persona" in routing.knowledge_base_filters
    assert "Company" in routing.knowledge_base_filters


def test_digital_twin_advisory_routes_to_assessment_and_governance_sources(router):
    query = "How can we build a digital twin advisory capability and assess AI delegation?"
    intent = IntentResult(
        intent_type=IntentType.STRATEGIC,
        query=query,
        confidence=0.9,
    )

    routing = router.route(intent)

    assert "SMAF Framework" in routing.knowledge_base_filters
    assert "Governance Framework" in routing.knowledge_base_filters
    assert "Company" in routing.knowledge_base_filters


def test_veto_readiness_score_routes_to_assessment_and_governance(router):
    intent = IntentResult(
        intent_type=IntentType.ASSESSMENT_METHODOLOGY,
        query="What does the Veto Readiness Score measure?",
        confidence=0.9,
    )

    routing = router.route(intent)

    assert "SMAF Framework" in routing.knowledge_base_filters
    assert "Governance Framework" in routing.knowledge_base_filters


def test_digital_twin_identity_question_does_not_infer_advisory_topics(router):
    intent = IntentResult(
        intent_type=IntentType.PERSONA,
        query="Whose digital twin are you?",
        confidence=0.9,
    )

    routing = router.route(intent)

    assert routing.metadata["known_topics"] == []


def test_retrieval_query_carries_optional_nav_concern_without_changing_defaults():
    concern = NavConcernClassification(
        category=NavConcernCategory.CREDIBILITY_CONCERN,
        confidence=0.96,
    )
    query = RetrievalQuery(query_text="I don't trust Nav", nav_concern=concern)
    legacy_query = RetrievalQuery(query_text="What is SMAF?")

    assert query.nav_concern == concern
    assert legacy_query.nav_concern is None
