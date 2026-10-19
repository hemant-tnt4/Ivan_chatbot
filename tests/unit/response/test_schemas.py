"""Tests for Phase 8 response generation schemas."""

import pytest
from app.response.schemas import (
    ActionState,
    BookingState,
    AssessmentState,
    ContactState,
    ExternalState,
    ResponseGenerationRequest,
    ResponseGenerationResult
)
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.retrieval.schemas import RetrievedEvidence


def test_action_state_enum():
    """Test ActionState enum values."""
    assert ActionState.NOT_REQUESTED.value == "not_requested"
    assert ActionState.REQUESTED.value == "requested"
    assert ActionState.PENDING.value == "pending"
    assert ActionState.CONFIRMED.value == "confirmed"
    assert ActionState.FAILED.value == "failed"
    assert ActionState.NOT_AVAILABLE.value == "not_available"
    assert ActionState.NOT_ATTEMPTED.value == "not_attempted"


def test_booking_state_defaults():
    """Test BookingState default values."""
    booking = BookingState()
    assert booking.status == ActionState.NOT_REQUESTED
    assert booking.problem_reason_captured is False
    assert booking.name_captured is False
    assert booking.email_captured is False
    assert booking.company_captured is False
    assert booking.phone_captured is False
    assert booking.phone_verified is False
    assert booking.business_name_saved is False
    assert booking.booking_state_reached is False
    assert booking.preferred_date_provided is False
    assert booking.slot_selected is False
    assert booking.booking_confirmed is False


def test_booking_state_with_values():
    """Test BookingState with values."""
    booking = BookingState(
        status=ActionState.CONFIRMED,
        phone_verified=True,
        booking_confirmed=True
    )
    assert booking.status == ActionState.CONFIRMED
    assert booking.phone_verified is True
    assert booking.booking_confirmed is True


def test_assessment_state_defaults():
    """Test AssessmentState default values."""
    assessment = AssessmentState()
    assert assessment.status == ActionState.NOT_REQUESTED
    assert assessment.assessment_started is False
    assert assessment.assessment_completed is False
    assert assessment.report_available is False
    assert assessment.maturity_score is None
    assert assessment.maturity_stage is None
    assert assessment.pillar_scores is None
    assert assessment.veto_protocol_score is None


def test_assessment_state_with_values():
    """Test AssessmentState with values."""
    assessment = AssessmentState(
        status=ActionState.CONFIRMED,
        assessment_completed=True,
        report_available=True,
        maturity_score=72,
        maturity_stage="Transformation",
        pillar_scores={"data": 4, "people": 3, "process": 4, "technology": 3, "strategy": 4},
        veto_protocol_score=85,
        lowest_pillar="people"
    )
    assert assessment.status == ActionState.CONFIRMED
    assert assessment.maturity_score == 72
    assert assessment.maturity_stage == "Transformation"
    assert assessment.pillar_scores["data"] == 4
    assert assessment.veto_protocol_score == 85
    assert assessment.lowest_pillar == "people"


def test_contact_state_defaults():
    """Test ContactState default values."""
    contact = ContactState()
    assert contact.name is None
    assert contact.email is None
    assert contact.company is None
    assert contact.mobile is None
    assert contact.phone_verified is False
    assert contact.business_name_saved is False


def test_contact_state_with_values():
    """Test ContactState with values."""
    contact = ContactState(
        name="John Doe",
        email="john@example.com",
        company="Acme Corp",
        mobile="+14155551234",
        phone_verified=True
    )
    assert contact.name == "John Doe"
    assert contact.email == "john@example.com"
    assert contact.company == "Acme Corp"
    assert contact.mobile == "+14155551234"
    assert contact.phone_verified is True


def test_external_state_defaults():
    """Test ExternalState default values."""
    external = ExternalState()
    assert external.booking is None
    assert external.assessment is None
    assert external.contact is None
    assert external.phone_verified is False


def test_external_state_with_substates():
    """Test ExternalState with all substates."""
    external = ExternalState(
        booking=BookingState(status=ActionState.PENDING),
        assessment=AssessmentState(status=ActionState.REQUESTED),
        contact=ContactState(name="Test User"),
        phone_verified=True
    )
    assert external.booking.status == ActionState.PENDING
    assert external.assessment.status == ActionState.REQUESTED
    assert external.contact.name == "Test User"
    assert external.phone_verified is True


def test_response_generation_request_minimal():
    """Test ResponseGenerationRequest with minimal fields."""
    request = ResponseGenerationRequest(
        current_user_message="Hello"
    )
    assert request.current_user_message == "Hello"
    assert request.conversation_context is None
    assert request.intent_result is None
    assert request.routing_decision is None
    assert request.retrieved_evidence == []
    assert request.external_state is None


def test_response_generation_request_full():
    """Test ResponseGenerationRequest with all fields."""
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is SMAF?",
        confidence=0.9
    )
    routing = RoutingDecision(
        knowledge_bases=["shared"],
        confidence=0.9
    )
    evidence = RetrievedEvidence(
        chunk_id="chunk1",
        document_id="doc1",
        document_name="SMAF 5x5",
        content="SMAF is a framework...",
        source_type="FRAMEWORK",
        scope_type="shared",
        token_count=100,
        similarity_score=0.95
    )
    external = ExternalState(phone_verified=True)

    request = ResponseGenerationRequest(
        current_user_message="What is SMAF?",
        intent_result=intent,
        routing_decision=routing,
        retrieved_evidence=[evidence],
        external_state=external,
        request_id="test-123"
    )

    assert request.current_user_message == "What is SMAF?"
    assert request.intent_result.intent_type == IntentType.INFORMATIONAL
    assert request.routing_decision.knowledge_bases == ["shared"]
    assert len(request.retrieved_evidence) == 1
    assert request.external_state.phone_verified is True
    assert request.request_id == "test-123"


def test_response_generation_result():
    """Test ResponseGenerationResult."""
    result = ResponseGenerationResult(
        response="SMAF is a framework for digital transformation.",
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=1000,
        completion_tokens=200,
        total_tokens=1200,
        request_id="test-123"
    )

    assert result.response == "SMAF is a framework for digital transformation."
    assert result.model == "gpt-4o-mini"
    assert result.finish_reason == "stop"
    assert result.prompt_tokens == 1000
    assert result.completion_tokens == 200
    assert result.total_tokens == 1200
    assert result.usage_summary == "1000 + 200 = 1200 tokens"


def test_response_generation_result_metadata():
    """Test ResponseGenerationResult with metadata."""
    result = ResponseGenerationResult(
        response="Test response",
        model="gpt-4o-mini",
        finish_reason="stop",
        metadata={
            "intent_type": "informational",
            "evidence_count": 3
        }
    )

    assert result.metadata["intent_type"] == "informational"
    assert result.metadata["evidence_count"] == 3
