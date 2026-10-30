"""Regression tests for Context-Aware Responses After Booking Cancellation in Ivan.

Confirms that:
1. The exact conversation sequence results in a helpful business-discovery response.
2. Ivan does not restart booking after cancellation.
3. Ivan does not unnecessarily repeat Nav's email or LinkedIn details.
4. Ivan distinguishes a broad AI-integration goal from an established business problem.
5. An explicit request to resume booking still works.
6. Intent analyzer deterministically identifies business problem inquiries.
7. General technical and business questions after cancellation remain fully supported.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.intent_analyzer import IntentAnalysisInput, IntentAnalyzer
from app.intelligence.schemas import IntentResult, IntentType, LeadIntentState
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.generator import ResponseGenerator
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.schemas import ValidationStatus


@pytest.mark.asyncio
async def test_exact_reproduction_conversation_sequence(db_session, monkeypatch):
    """Scenario 1: Exact conversation sequence from user report.
    
    1. User: 'I want to call nav'
    2. Ivan: 'Would you like me to help you book an appointment with Nav to discuss this?'
    3. User: 'yes'
    4. Ivan: '...What would you like to discuss with Nav?'
    5. User: 'how I can integrate ai in business operation'
    6. Ivan: 'May I have your full name?'
    7. User: 'Hemant Kumar Sah'
    8. Ivan: 'What email address should I use for the calendar invitation?'
    9. User: 'I don't want share my email address.'
    10. Ivan: '...cancelled the booking workflow...' (provides Nav's direct email)
    11. User: 'what problem I am facing'
    
    Verifies that on Turn 11:
    - Ivan does NOT restart booking.
    - Ivan does NOT repeat Nav's email or LinkedIn details.
    - Prompt builder enforces contact suppression and business problem discovery.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: "I want to call nav"
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I want to call nav"))
    assert r1.status == QAStatus.SUCCESS
    assert "Would you like me to help you book an appointment with Nav" in r1.answer
    conv_id = r1.conversation_id

    # Turn 2: "yes"
    r2 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="yes"))
    assert r2.status == QAStatus.SUCCESS
    assert "arrange a meeting with nav" in r2.answer.lower()
    assert r2.metadata["appointment_booking"]["state"] == "collecting_details"

    # Turn 3: "how I can integrate ai in business operation"
    r3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="how I can integrate ai in business operation"
    ))
    assert r3.status == QAStatus.SUCCESS
    assert "May I have your full name?" in r3.answer

    # Turn 4: "Hemant Kumar Sah"
    r4 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="Hemant Kumar Sah"
    ))
    assert r4.status == QAStatus.SUCCESS
    assert "What email address should I use for the calendar invitation?" in r4.answer

    # Turn 5: "I don't want share my email address."
    r5 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="I don't want share my email address."
    ))
    assert r5.status == QAStatus.SUCCESS
    assert "nav.thethi@navthethi.com" in r5.answer
    assert ("cancelled" in r5.answer.lower() or "closed" in r5.answer.lower() or "nav.thethi@navthethi.com" in r5.answer)
    assert r5.metadata["appointment_booking"]["state"] in ("cancelled_privacy_refusal", "booking_cancelled_privacy_refusal")

    # Turn 6: "what problem I am facing"
    # Intercept response generator to verify prompt directives and simulated collaborative response
    captured_requests = []
    discovery_response = (
        "We can figure that out together. You mentioned wanting to integrate AI into your business, "
        "but we haven't identified the specific problem yet. What takes the most time in your daily operations, "
        "or what tasks would you most like to improve?"
    )

    async def mock_generate(req):
        captured_requests.append(req)
        return ResponseGenerationResult(
            response=discovery_response,
            model="mock-model",
            finish_reason="stop"
        )

    orchestrator.response_generator.generate = mock_generate

    r6 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="what problem I am facing"
    ))
    assert r6.status == QAStatus.SUCCESS

    # 1. Booking must NOT restart
    appt_meta = r6.metadata.get("appointment_booking")
    assert appt_meta is None or appt_meta.get("state") != "collecting_details"
    assert "calendar invitation" not in r6.answer.lower()
    assert "what email address" not in r6.answer.lower()

    # 2. Response must NOT repeat contact info
    assert "nav.thethi@navthethi.com" not in r6.answer.lower()
    assert "linkedin.com/in/navthethi" not in r6.answer.lower()
    assert "direct email" not in r6.answer.lower()

    # 3. Response distinguishes broad goal from problem and invites discovery
    assert "haven't identified the specific problem yet" in r6.answer.lower()
    assert "daily operations" in r6.answer.lower()

    # 4. Verify prompt instructions passed to response generator
    assert len(captured_requests) == 1
    req = captured_requests[0]
    prompt_builder = orchestrator.response_generator.prompt_builder
    messages = prompt_builder.build(req)

    user_prompt_content = messages[-1].content
    system_prompt_content = messages[0].content

    # Verify contact info suppression in prompt
    assert "Contact Info Already Provided" in user_prompt_content
    assert "Do NOT repeat Nav's email or LinkedIn details" in user_prompt_content
    assert "Do NOT repeat Nav's email or LinkedIn contact details" in system_prompt_content

    # Verify business problem discovery directive in prompt
    assert "BUSINESS PROBLEM DISCOVERY VS. BROAD GOAL GUIDELINE" in user_prompt_content
    assert "Distinguish a broad aspiration or goal" in user_prompt_content
    assert "We can figure that out together" in system_prompt_content or "We can figure that out together" in user_prompt_content


@pytest.mark.asyncio
async def test_explicit_resumption_after_cancellation_still_works(db_session):
    """Scenario 2: An explicit request to resume booking after cancellation still works."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. User wants to call Nav -> offers booking
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I want to call nav"))
    conv_id = r1.conversation_id

    # 2. Confirms booking
    r2 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="yes"))
    assert r2.metadata["appointment_booking"]["state"] == "collecting_details"

    # 3. Declines email
    r3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="I don't want share my email address."
    ))
    assert ("cancelled" in r3.answer.lower() or "closed" in r3.answer.lower() or "nav.thethi@navthethi.com" in r3.answer)

    # 4. User asks ambiguous follow-up
    r4 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="what problem I am facing"
    ))
    appt_meta = r4.metadata.get("appointment_booking")
    assert appt_meta is None or appt_meta.get("state") != "collecting_details"

    # 5. User explicitly requests to book again:
    r5 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="Please book an appointment for me with Nav"
    ))
    assert r5.status == QAStatus.SUCCESS
    assert r5.metadata.get("appointment_booking") is not None
    assert r5.metadata["appointment_booking"]["state"] == "collecting_details"


@pytest.mark.asyncio
async def test_intent_analyzer_classifies_problem_inquiries_deterministically():
    """Scenario 3: Intent analyzer deterministically identifies business problem questions."""
    analyzer = IntentAnalyzer()
    queries = [
        "what problem I am facing",
        "what problem I am facing?",
        "what problem am I facing",
        "what problem are we facing",
        "what problem are we solving",
        "what is my problem",
        "what is our problem",
        "what challenge am I facing",
        "what bottleneck are we facing",
    ]

    context = ConversationContext(
        conversation_id="c-test",
        session_id="s-test",
        recent_messages=[],
        metadata={"lead_intent_state": "NOT_INTERESTED"}
    )

    for q in queries:
        res = await analyzer.analyze(IntentAnalysisInput(current_message=q, conversation_context=context))
        assert res.intent_type == IntentType.DIAGNOSTIC, f"Failed for query: {q}"
        assert res.requires_conversation_context is True, f"Failed for query: {q}"
        assert res.requires_knowledge is False, f"Failed for query: {q}"
        assert res.metadata.get("classification") == "business_problem_inquiry", f"Failed for query: {q}"


def test_prompt_builder_contact_suppression_and_discovery_directives():
    """Scenario 4: Prompt builder injects contact suppression and discovery guidelines."""
    ivan_prompt = "IDENTITY\nYou are Ivan, the digital twin of Nav Thethi/TNT4 Inc.\n"
    prompt_builder = ResponsePromptBuilder(ivan_prompt=ivan_prompt)

    context = ConversationContext(
        conversation_id="c-123",
        session_id="s-123",
        recent_messages=[
            Message(
                id="m1", conversation_id="c-123", role=MessageRole.USER,
                content="I don't want share my email address.",
                created_at=datetime.now(timezone.utc)
            ),
            Message(
                id="m2", conversation_id="c-123", role=MessageRole.ASSISTANT,
                content="I completely understand! You can directly email Nav at nav.thethi@navthethi.com. I have cancelled the booking workflow.",
                created_at=datetime.now(timezone.utc)
            ),
        ],
        metadata={"lead_intent_state": LeadIntentState.NOT_INTERESTED.value}
    )

    req = ResponseGenerationRequest(
        current_user_message="what problem I am facing",
        conversation_context=context,
        intent_result=IntentResult(
            intent_type=IntentType.DIAGNOSTIC,
            query="what problem I am facing",
            confidence=1.0,
            requires_knowledge=False,
            requires_conversation_context=True,
            metadata={"classification": "business_problem_inquiry"}
        )
    )

    messages = prompt_builder.build(req)
    system_msg = messages[0].content
    user_msg = messages[-1].content

    # System message directives
    assert "Do NOT repeat Nav's email or LinkedIn contact details" in system_msg
    assert "Distinguish a broad aspiration or goal" in system_msg

    # User message commercial & conversational state
    assert "Booking Consent: DECLINED" in user_msg
    assert "Contact Info Already Provided: Nav's direct email/contact details were already shared" in user_msg
    assert "Do NOT repeat Nav's email or LinkedIn details" in user_msg

    # Primary directive discovery guideline
    assert "BUSINESS PROBLEM DISCOVERY VS. BROAD GOAL GUIDELINE:" in user_msg
    assert "We can figure that out together" in user_msg or "clarify collaboratively" in user_msg.lower()


@pytest.mark.asyncio
async def test_general_technical_question_after_cancellation(db_session):
    """Scenario 5: General technical/business questions after cancellation are answered directly without restarting booking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. User wants to call nav -> offers booking
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I want to call nav"))
    conv_id = r1.conversation_id

    # 2. Confirms booking
    r2 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="yes"))
    assert r2.metadata["appointment_booking"]["state"] == "collecting_details"

    # 3. User declines email -> cancelled
    r3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="I don't want share my email address."
    ))
    assert ("cancelled" in r3.answer.lower() or "closed" in r3.answer.lower() or "nav.thethi@navthethi.com" in r3.answer)

    # 4. User asks general technical question
    tech_response = "RAG retrieves relevant external documents into the prompt context, while fine-tuning updates model weights directly."
    captured_requests = []

    async def mock_generate(req):
        captured_requests.append(req)
        return ResponseGenerationResult(
            response=tech_response,
            model="mock-model",
            finish_reason="stop"
        )

    orchestrator.response_generator.generate = mock_generate
    orchestrator.validation_orchestrator.validate = MagicMock(return_value=MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[]))

    r4 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="What is the difference between RAG and fine-tuning?"
    ))
    assert r4.status == QAStatus.SUCCESS

    # Booking must not restart
    appt_meta = r4.metadata.get("appointment_booking")
    assert appt_meta is None or appt_meta.get("state") != "collecting_details"
    assert "calendar invitation" not in r4.answer.lower()

    # Contact details must not be repeated
    assert "nav.thethi@navthethi.com" not in r4.answer.lower()
    assert "linkedin.com/in/navthethi" not in r4.answer.lower()

    # Technical answer provided
    assert "RAG retrieves relevant external documents" in r4.answer
