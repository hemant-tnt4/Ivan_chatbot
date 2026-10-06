import pytest
from app.intelligence.schemas import (
    IntentType,
    IntentResult,
    IntentAnalysisInput,
    RoutingDecision,
    KnownTopic
)


def test_intent_type_enum():
    """Verify intent type enum values."""
    assert IntentType.INFORMATIONAL.value == "informational"
    assert IntentType.EXPLANATORY.value == "explanatory"
    assert IntentType.CONVERSATIONAL.value == "conversational"
    assert IntentType.UNKNOWN.value == "unknown"


def test_intent_result_defaults():
    """Verify IntentResult defaults."""
    result = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="test query"
    )

    assert result.intent_type == IntentType.INFORMATIONAL
    assert result.query == "test query"
    assert result.topics == []
    assert result.entities == {}
    assert result.confidence == 0.5
    assert result.requires_knowledge is True
    assert result.requires_conversation_context is False
    assert result.normalized_query is None


def test_intent_result_with_values():
    """Verify IntentResult with values."""
    result = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is SMAF?",
        topics=["smaf", "framework"],
        entities={"framework": "SMAF"},
        confidence=0.9,
        requires_knowledge=True,
        requires_conversation_context=False,
        normalized_query="SMAF strategic maturity framework"
    )

    assert result.topics == ["smaf", "framework"]
    assert result.entities == {"framework": "SMAF"}
    assert result.confidence == 0.9


def test_intent_result_confidence_validation():
    """Verify confidence validation."""
    # Valid range
    result = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="test",
        confidence=0.7
    )
    assert result.confidence == 0.7

    # Invalid - below range
    with pytest.raises(Exception):
        IntentResult(
            intent_type=IntentType.INFORMATIONAL,
            query="test",
            confidence=-0.1
        )

    # Invalid - above range
    with pytest.raises(Exception):
        IntentResult(
            intent_type=IntentType.INFORMATIONAL,
            query="test",
            confidence=1.1
        )


def test_intent_analysis_input_defaults():
    """Verify IntentAnalysisInput defaults."""
    input_data = IntentAnalysisInput(current_message="Hello")

    assert input_data.current_message == "Hello"
    assert input_data.recent_context is None
    assert input_data.conversation_summary is None
    assert input_data.persona_id == "nav"


def test_intent_analysis_input_with_context():
    """Verify IntentAnalysisInput with context."""
    context = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"}
    ]

    input_data = IntentAnalysisInput(
        current_message="What about stage 3?",
        recent_context=context,
        conversation_summary="User asked about SMAF",
        persona_id="nav"
    )

    assert input_data.recent_context == context
    assert input_data.conversation_summary == "User asked about SMAF"
    assert input_data.persona_id == "nav"


def test_routing_decision_defaults():
    """Verify RoutingDecision defaults."""
    decision = RoutingDecision()

    assert decision.knowledge_bases == []
    assert decision.source_types == []
    assert decision.persona_id is None
    assert decision.confidence == 0.5
    assert decision.fallback_used is False


def test_routing_decision_with_values():
    """Verify RoutingDecision with values."""
    decision = RoutingDecision(
        knowledge_bases=["nav"],
        source_types=["FRAMEWORK", "FACTUAL"],
        persona_id="nav",
        confidence=0.8,
        fallback_used=False,
        metadata={"reason": "topic_based"}
    )

    assert decision.knowledge_bases == ["nav"]
    assert decision.source_types == ["FRAMEWORK", "FACTUAL"]
    assert decision.persona_id == "nav"
    assert decision.confidence == 0.8
    assert decision.fallback_used is False


def test_known_topic_enum():
    """Verify known topic enum values."""
    assert KnownTopic.SMAF.value == "smaf"
    assert KnownTopic.MATURITY_CODE.value == "maturity_code"
    assert KnownTopic.AI_GOVERNANCE.value == "ai_governance"
    assert KnownTopic.TNT4.value == "tnt4"
    assert KnownTopic.NAV_PERSONA.value == "nav_persona"

def test_intent_result_normalizes_uppercase_intent_type():
    """Verify intent_type normalizes uppercase strings."""
    data = {
        "intent_type": "PERSONAL_ASSESSMENT",
        "query": "test query"
    }
    result = IntentResult(**data)
    assert result.intent_type == IntentType.PERSONAL_ASSESSMENT
