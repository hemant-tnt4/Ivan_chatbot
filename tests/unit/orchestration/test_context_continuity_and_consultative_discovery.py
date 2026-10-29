"""
Comprehensive regression test suite for Ivan's Context Continuity, Consultative Discovery,
Proactive SMAF Recommendations, and User-Facing Response Quality.

Covers all 8 evaluation areas specified in Section 6:
A. Context retention (company, role, budget, objective, department).
B. Uncertainty handling & conversation progression safeguard (changing tactics on repeated uncertainty).
C. Proactive SMAF recommendation for readiness / maturity / governance gaps.
D. Recommendation suppression for follow-ups and unrelated technical questions.
E. Refusal and recovery (respects assessment refusal, allows later link retrieval without booking).
F. Booking privacy refusal natural variations (refusal vs clarification vs skip vs cancel).
G. Booking-state recovery (no unexpected restart, fresh booking permitted, assessment link isolation).
H. User-facing response quality (blocks internal workflow terminology, permits normal appointment terms).
"""

from datetime import datetime, timezone
import pytest
from unittest.mock import AsyncMock, MagicMock
import uuid

from app.booking.schemas import BookingResponseCategory, BookingState, BookingStatus
from app.booking.service import AppointmentBookingService
from app.conversation.fact_ledger import extract_facts_from_message as extract_ledger_facts
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.conversation.user_memory import extract_stable_user_facts, UserMemoryService
from app.db.models import AppointmentModel
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.guardrail_validator import GuardrailValidator
from app.response_validation.schemas import ValidationRequest, ValidationStatus


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture
def canonical_prompt():
    return PromptLoader().load()


@pytest.fixture
def prompt_builder(canonical_prompt):
    return ResponsePromptBuilder(ivan_prompt=canonical_prompt)


@pytest.fixture
def guardrail_validator():
    return GuardrailValidator()


# ==============================================================================
# A. Context Retention Tests
# ==============================================================================

def test_context_retention_fact_extraction():
    """Verify company, role, budget constraint, objective, and department are extracted accurately."""
    msg = (
        "Hi, I'm Hemant, CTO at Techwell Pvt Ltd. "
        "We have a limited budget and our original objective is to efficiently integrate AI into our CX department."
    )
    facts = extract_stable_user_facts(msg)
    assert facts.get("name") == "Hemant"
    assert facts.get("role") == "CTO"
    assert facts.get("company") == "Techwell Pvt Ltd"
    assert facts.get("budget_constraint") == "limited"
    assert "integrate AI" in facts.get("business_objective", "")
    assert "CX department" in facts.get("business_objective", "")
    assert facts.get("focus_department") == "Customer Experience (CX)"


def test_context_retention_fact_ledger():
    """Verify fact_ledger categorizes business facts into identity, financial, and operational buckets."""
    msg = (
        "I am the CTO of Techwell Pvt Ltd. "
        "We have a tight budget, and we want to integrate AI into our CX department."
    )
    facts = extract_ledger_facts(msg, conversation_id="conv-123")
    fact_dict = {f.key: f for f in facts}

    assert "role" in fact_dict
    assert fact_dict["role"].category == "identity"
    assert fact_dict["role"].normalized_value == "CTO"

    assert "company" in fact_dict
    assert fact_dict["company"].category == "identity"
    assert fact_dict["company"].normalized_value == "Techwell Pvt Ltd"

    assert "budget_constraint" in fact_dict
    assert fact_dict["budget_constraint"].category == "financial"
    assert fact_dict["budget_constraint"].normalized_value == "tight"

    assert "focus_department" in fact_dict
    assert fact_dict["focus_department"].category == "operational"
    assert fact_dict["focus_department"].normalized_value == "Customer Experience (CX)"


def test_context_retention_in_prompt_builder(prompt_builder):
    """Verify that PromptBuilder carries forward extracted business context to guide subsequent answers."""
    user_facts = {
        "name": "Hemant",
        "role": "CTO",
        "company": "Techwell Pvt Ltd",
        "budget_constraint": "limited",
        "business_objective": "integrate AI into CX department",
        "focus_department": "Customer Experience (CX)",
    }
    user_msg = "How should we go about adopting AI across the business?"
    context = ConversationContext(
        conversation_id="conv-123",
        session_id="sess-123",
        recent_messages=[
            Message(
                id="m1",
                conversation_id="conv-123",
                role=MessageRole.USER,
                content="I'm the CTO at Techwell Pvt Ltd. Our budget is limited and we want to integrate AI in CX.",
                created_at=datetime.now(timezone.utc),
            ),
            Message(
                id="m2",
                conversation_id="conv-123",
                role=MessageRole.ASSISTANT,
                content="Got it, Hemant. Starting with CX is a high-leverage way to begin.",
                created_at=datetime.now(timezone.utc),
            ),
        ],
        metadata={"user_memory": user_facts},
    )

    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=context,
        user_memory=user_facts,
        intent_result=IntentResult(intent_type=IntentType.STRATEGIC, requires_knowledge=True, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=["Shared"]),
        retrieved_evidence=[],
    )
    messages = prompt_builder.build(request)
    user_prompt_text = messages[-1].content

    # Facts must appear in user background facts
    assert "Techwell Pvt Ltd" in user_prompt_text
    assert "CTO" in user_prompt_text
    assert "limited" in user_prompt_text
    assert "Customer Experience (CX)" in user_prompt_text
    # Topic guideline must remind Ivan not to discard CX priority
    assert "rather than discarding it" in user_prompt_text or "build on their established context" in user_prompt_text


# ==============================================================================
# B. Uncertainty Handling & Conversation Progression Safeguard
# ==============================================================================

def test_uncertainty_handling_first_turn_guided_discovery(prompt_builder):
    """
    When user says: 'I want to integrate AI into my business, but I don't know where to start.'
    Ivan must be instructed to run structured discovery, recalling CX and limited budget,
    rather than treating it as 'user hasn't identified an operational business problem'.
    """
    user_facts = {
        "company": "Techwell Pvt Ltd",
        "role": "CTO",
        "budget_constraint": "limited",
        "business_objective": "integrate AI into CX department",
        "focus_department": "Customer Experience (CX)",
    }
    context = ConversationContext(
        conversation_id="conv-123",
        session_id="sess-123",
        recent_messages=[
            Message(
                id="m1",
                conversation_id="conv-123",
                role=MessageRole.USER,
                content="I'm the CTO at Techwell Pvt Ltd with a limited budget aiming for CX AI integration.",
                created_at=datetime.now(timezone.utc),
            )
        ],
        metadata={"user_memory": user_facts},
    )
    user_msg = "I want to integrate AI into my business, but I don't know where to start."
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=context,
        user_memory=user_facts,
        intent_result=IntentResult(intent_type=IntentType.STRATEGIC, requires_knowledge=False, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=[]),
        retrieved_evidence=[],
    )
    messages = prompt_builder.build(request)
    system_prompt = messages[0].content
    user_prompt = messages[-1].content

    # System prompt must instruct consultative discovery
    assert "CONSULTATIVE DISCOVERY & UNCERTAINTY HANDLING" in system_prompt
    assert "Acknowledge the uncertainty warmly without judgment" in system_prompt
    assert "previously stated business context" in system_prompt
    assert "Suggest a sensible, focused starting area" in system_prompt
    assert "Ask exactly ONE concrete, easy-to-answer question" in system_prompt

    # User prompt guideline must explicitly instruct structured discovery for this turn
    assert "CONSULTATIVE GUIDED DISCOVERY REQUIRED" in user_prompt
    assert "Customer Experience (CX)" in user_prompt
    assert "limited" in user_prompt


def test_uncertainty_progression_safeguard_changes_tactics(prompt_builder):
    """
    Safeguard: If Ivan already asked a diagnostic question and the user expresses further uncertainty
    ('I don't know what to look for'), Ivan must change tactics to ask a simpler, concrete question
    about current workflow rather than repeating the broad question.
    """
    context = ConversationContext(
        conversation_id="conv-123",
        session_id="sess-123",
        recent_messages=[
            Message(
                id="m1",
                conversation_id="conv-123",
                role=MessageRole.USER,
                content="I want to integrate AI into my business, but I don't know where to start.",
                created_at=datetime.now(timezone.utc),
            ),
            Message(
                id="m2",
                conversation_id="conv-123",
                role=MessageRole.ASSISTANT,
                content=(
                    "That's completely fine. We can work through it together. "
                    "Since you mentioned a limited budget and wanting to improve CX, "
                    "what is the biggest operational bottleneck or problem in your customer service workflow today?"
                ),
                created_at=datetime.now(timezone.utc),
            ),
        ],
        metadata={},
    )
    user_msg = "I don't know what to look for."
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=context,
        intent_result=IntentResult(intent_type=IntentType.STRATEGIC, requires_knowledge=False, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=[]),
        retrieved_evidence=[],
    )
    messages = prompt_builder.build(request)
    user_prompt = messages[-1].content

    # Must detect repeated uncertainty and trigger the change-tactics directive
    assert "REPEAT UNCERTAINTY SAFEGUARD (CHANGE TACTICS)" in user_prompt
    assert "Do NOT repeat the previous broad question" in user_prompt or "change tactics" in user_prompt.lower()
    assert "simpler, highly concrete question" in user_prompt


# ==============================================================================
# C. Proactive SMAF Recommendation
# ==============================================================================

def test_proactive_smaf_recommendation_for_readiness_and_gaps(prompt_builder):
    """
    Ivan should proactively recommend SMAF when readiness, maturity, capability gaps, or roadmaps are relevant,
    even without the user asking for an assessment link.
    """
    user_msg = "How do we evaluate our organization's AI readiness and identify capability gaps before investing?"
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.STRATEGIC, requires_knowledge=True, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[],
    )
    messages = prompt_builder.build(request)
    user_prompt = messages[1].content

    assert "https://nav.ac/dma7t" in user_prompt
    assert "Strategic Maturity Assessment Framework (SMAF)" in user_prompt
    assert "VERIFIED GENERAL ASSESSMENT KNOWLEDGE" in user_prompt


# ==============================================================================
# D. Recommendation Suppression
# ==============================================================================

def test_smaf_suppression_on_follow_up_after_link_shared(prompt_builder):
    """Once SMAF link has been shared, Ivan should not repeatedly inject the link into every follow-up."""
    context = ConversationContext(
        conversation_id="conv-123",
        session_id="sess-123",
        recent_messages=[
            Message(
                id="m1",
                conversation_id="conv-123",
                role=MessageRole.USER,
                content="How do we measure our AI readiness?",
                created_at=datetime.now(timezone.utc),
            ),
            Message(
                id="m2",
                conversation_id="conv-123",
                role=MessageRole.ASSISTANT,
                content="You can evaluate your maturity with the Strategic Maturity Assessment Framework: https://nav.ac/dma7t",
                created_at=datetime.now(timezone.utc),
            ),
        ],
        metadata={},
    )
    user_msg = "What metrics should we track for agent response time in CX?"
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=context,
        intent_result=IntentResult(intent_type=IntentType.INFORMATIONAL, requires_knowledge=False, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=[]),
        retrieved_evidence=[],
    )
    messages = prompt_builder.build(request)
    user_prompt = messages[1].content

    # Should not re-inject verified general assessment knowledge or link
    assert "VERIFIED GENERAL ASSESSMENT KNOWLEDGE" not in user_prompt


def test_smaf_suppression_on_unrelated_technical_question(prompt_builder):
    """Unrelated technical queries must not have SMAF pushed into them."""
    user_msg = "Can you explain how backpropagation works in neural networks?"
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.INFORMATIONAL, requires_knowledge=False, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=[]),
        retrieved_evidence=[],
    )
    messages = prompt_builder.build(request)
    user_prompt = messages[-1].content

    assert "https://nav.ac/dma7t" not in user_prompt


# ==============================================================================
# E. Refusal and Recovery
# ==============================================================================

def test_smaf_refusal_is_respected(prompt_builder):
    """When a user declines an assessment, Ivan must respect the decision and not inject SMAF."""
    context = ConversationContext(
        conversation_id="conv-123",
        session_id="sess-123",
        recent_messages=[
            Message(
                id="m1",
                conversation_id="conv-123",
                role=MessageRole.USER,
                content="Tell me about business maturity.",
                created_at=datetime.now(timezone.utc),
            ),
            Message(
                id="m2",
                conversation_id="conv-123",
                role=MessageRole.ASSISTANT,
                content="You can explore the SMAF assessment here: https://nav.ac/dma7t",
                created_at=datetime.now(timezone.utc),
            ),
            Message(
                id="m3",
                conversation_id="conv-123",
                role=MessageRole.USER,
                content="I don't want to take an assessment. Just give me advice.",
                created_at=datetime.now(timezone.utc),
            ),
        ],
        metadata={"assessment_refused": True},
    )
    user_msg = "How do we improve our CX workflows?"
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=context,
        intent_result=IntentResult(intent_type=IntentType.STRATEGIC, requires_knowledge=True, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=["Customer Experience"]),
        retrieved_evidence=[],
    )
    messages = prompt_builder.build(request)
    user_prompt = messages[-1].content

    # Must respect refusal and NOT inject assessment knowledge
    assert "VERIFIED GENERAL ASSESSMENT KNOWLEDGE" not in user_prompt


def test_smaf_recovery_provides_link_without_booking():
    """When user changes mind and asks for assessment link, pattern matches correctly without booking trigger."""
    user_msg = "Actually, I've changed my mind. Send me the assessment link."
    # Service pattern check
    is_direct = AppointmentBookingService.is_assessment_access_request(user_msg)
    assert is_direct is True

    # Ensure CANCEL_PATTERN does not hijack the renewed request
    is_cancel = AppointmentBookingService.CANCEL_PATTERN.search(user_msg)
    assert is_cancel is None


# ==============================================================================
# F. Booking Privacy Refusal Natural Variations
# ==============================================================================

@pytest.mark.parametrize(
    "msg,expected_category",
    [
        ("I can't share my personal details.", BookingResponseCategory.PRIVACY_REFUSAL),
        ("Sorry, I'd rather not give you my email.", BookingResponseCategory.PRIVACY_REFUSAL),
        ("That's private.", BookingResponseCategory.PRIVACY_REFUSAL),
        ("I'm not comfortable providing that information.", BookingResponseCategory.PRIVACY_REFUSAL),
        ("Can I contact Nav directly instead?", BookingResponseCategory.PRIVACY_REFUSAL),
        ("Can we continue without my contact details?", BookingResponseCategory.SKIP_REQUEST),
        ("Why do you need my email?", BookingResponseCategory.CLARIFICATION_REQUEST),
        ("I don't want to book an appointment anymore.", BookingResponseCategory.BOOKING_CANCELLATION),
    ],
)
def test_booking_privacy_refusal_semantic_distinctions(msg, expected_category):
    """Booking response classifier distinguishes refusals, clarifications, skips, and cancellations."""
    b = AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=uuid.uuid4(),
        status=BookingStatus.PENDING.value,
        state=BookingState.COLLECTING_DETAILS.value,
        name="Hemant",
        issue="CX AI Integration",
        email=None,
    )
    cat = AppointmentBookingService.classify_booking_response(msg, current_field="email", booking=b)
    assert cat == expected_category


@pytest.mark.asyncio
async def test_first_privacy_refusal_provides_canonical_direct_email():
    """First privacy refusal provides direct contact with nav.thethi@navthethi.com and preserves issue."""
    b = AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=uuid.uuid4(),
        status=BookingStatus.PENDING.value,
        state=BookingState.COLLECTING_DETAILS.value,
        name="Hemant Kumar Sah",
        issue="efficient way to integrate AI in CX department",
        email=None,
    )
    session = AsyncMock()
    mock_res = MagicMock()
    mock_res.scalars.return_value.first.return_value = b
    mock_res.scalar_one_or_none.return_value = b
    session.execute.return_value = mock_res
    session.get.return_value = None

    service = AppointmentBookingService(session)
    reply, meta = await service.handle_chat_turn(b.conversation_id, None, "I can't share my personal details.")

    # Canonical email check
    assert "nav.thethi@navthethi.com" in reply
    # Must preserve issue context
    assert "efficient way to integrate AI in CX department" in reply
    # Must transition to cancelled_privacy_refusal
    assert meta["state"] == "cancelled_privacy_refusal"
    assert b.state == BookingState.CANCELLED.value


# ==============================================================================
# G. Booking-State Recovery
# ==============================================================================

@pytest.mark.asyncio
async def test_booking_state_recovery_no_unexpected_restart(db_session):
    """
    Verifies that:
    1. A privacy refusal cancels the booking.
    2. The next message does not resume collecting contact details.
    3. An explicit new booking request can initiate a fresh booking attempt.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. Start booking
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I want to book an appointment with Nav"))
    conv_id = r1.conversation_id
    if "Would you like me to help you book" in r1.answer:
        r1 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="yes"))

    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="AI integration in CX"))
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Hemant Kumar Sah"))

    # 2. Refusal -> cancellation
    r_refuse = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id, question="I'm not comfortable providing my email."
    ))
    assert "nav.thethi@navthethi.com" in r_refuse.answer
    assert r_refuse.metadata["appointment_booking"]["state"] == "cancelled_privacy_refusal"

    # 3. Follow-up informational question must NOT prompt for email again
    r_info = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id, question="What should our CX team focus on first?"
    ))
    assert "What email address" not in r_info.answer
    assert "May I have your" not in r_info.answer

    # 4. Fresh explicit booking request can restart booking
    r_restart = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id, question="I'd like to book an appointment with Nav now."
    ))
    assert r_restart.metadata.get("appointment_booking") is not None
    assert r_restart.metadata["appointment_booking"]["state"] in ("collecting_details", "booking_initiated", "booking_requested")


# ==============================================================================
# H. User-Facing Response Quality & Guardrail Terminology Checks
# ==============================================================================

@pytest.mark.parametrize(
    "leaked_phrase",
    [
        "booking workflow",
        "appointment workflow",
        "workflow closed",
        "state transitioned",
        "internal state",
        "orchestration decision",
        "booking state",
        "I've closed the appointment booking request for now",
    ],
)
def test_guardrail_validator_rejects_internal_terminology(guardrail_validator, leaked_phrase):
    """GuardrailValidator must detect and fail validation when internal workflow terminology leaks."""
    response_text = f"I understand your choice. The {leaked_phrase}. How else can I help?"
    gen_result = ResponseGenerationResult(
        response=response_text,
        model="gpt-4o-mini",
        finish_reason="stop"
    )
    req = ValidationRequest(
        generated_response=response_text,
        generation_result=gen_result,
        current_user_message="I don't want to share my email.",
        intent_result=IntentResult(intent_type=IntentType.APPOINTMENT_BOOKING, query="I don't want to share my email."),
    )
    result = guardrail_validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code == "INTERNAL_TERMINOLOGY_DISCLOSURE" for v in result.violations)


def test_guardrail_validator_allows_natural_business_phrasing(guardrail_validator):
    """GuardrailValidator must permit legitimate appointment and contact terminology."""
    legitimate_responses = [
        "I completely understand. If you'd prefer not to share your personal details here, you can contact Nav directly at nav.thethi@navthethi.com to discuss efficient ways to integrate AI into your CX department.",
        "Would you like me to help you book an appointment with Nav to discuss this?",
        "To arrange a meeting with Nav, I'll need a few details first: the reason for your meeting, your full name, email address, company name, and mobile number.",
        "I've cancelled this appointment request as you asked. Let me know if you would like to reschedule in the future.",
    ]
    for resp in legitimate_responses:
        gen_result = ResponseGenerationResult(
            response=resp,
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        req = ValidationRequest(
            generated_response=resp,
            generation_result=gen_result,
            current_user_message="I'd rather not share my email",
            intent_result=IntentResult(intent_type=IntentType.APPOINTMENT_BOOKING, query="I'd rather not share my email"),
        )
        result = guardrail_validator.validate(req)
        assert result.status == ValidationStatus.PASS, f"Failed on: {resp} with violations: {result.violations}"
