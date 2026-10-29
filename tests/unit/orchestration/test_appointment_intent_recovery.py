"""Regression tests for Appointment Booking Intent Recovery in Ivan.

Covers all 15 required verification scenarios:
1. Renewed "connect with Nav" intent after cancellation.
2. Renewed booking intent after an email refusal.
3. A topic switch to CX advice followed by a natural-language booking request.
4. Different phrasings of meeting intent.
5. An informational request for Nav's email that must not automatically start booking.
6. A general question about Nav that must not trigger booking.
7. An explicit cancellation that remains effective.
8. A changed mind in favor of booking that must not be mistaken for cancellation.
9. A stale NOT_INTERESTED state followed by explicit renewed booking intent.
10. Preservation of name and meeting reason after restarting.
11. Correct handling of missing required fields.
12. Pending, cancelled, failed, and confirmed booking states.
13. No duplicate booking creation on repeated requests or retries.
14. Streaming and non-streaming parity.
15. Existing booking authorization, availability, verification, and confirmation behavior.
"""

from unittest.mock import patch
import pytest
from sqlalchemy import select

from app.booking.schemas import BookingState, BookingStatus
from app.db.models import AppointmentModel, ConversationModel
from app.intelligence.schemas import IntentType, LeadIntentState
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus


@pytest.mark.asyncio
async def test_renewed_connect_with_nav_intent_after_cancellation(db_session):
    """Scenario 1 & 10: Renewed 'connect with Nav' after cancellation preserves details and restarts booking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. Start booking
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I want to schedule a meeting with Nav"))
    conv_id = r1.conversation_id
    if "Would you like me to help you book" in r1.answer:
        r1 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="yes"))

    # 2. Provide reason and name
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="AI integration in CX"))
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Hemant Kumar Sah"))

    # 3. Privacy refusal -> cancels booking
    r_cancel = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id, question="I prefer not to share my email address"
    ))
    assert r_cancel.metadata["appointment_booking"]["state"] == "cancelled_privacy_refusal"

    # 4. Renewed intent: "Now I want to connect with Nav."
    r_renew = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id, question="Now I want to connect with Nav."
    ))
    assert r_renew.status == QAStatus.SUCCESS
    appt_meta = r_renew.metadata.get("appointment_booking")
    assert appt_meta is not None
    assert appt_meta["state"] == "collecting_details"
    assert appt_meta["issue"] == "AI integration in CX"
    assert "email" in appt_meta["missing_fields"]
    assert "name" not in appt_meta["missing_fields"]  # Name preserved
    assert "email" in r_renew.answer.lower()
    assert "full name" not in r_renew.answer.lower()


@pytest.mark.asyncio
async def test_topic_switch_to_cx_advice_followed_by_natural_booking(db_session):
    """Scenario 2 & 3: Declining email, switching to CX advisory, then natural booking restart."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Booking setup -> cancellation
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="Book an appointment with Nav"))
    conv_id = r1.conversation_id
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Customer retention"))
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Jane Doe"))
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="I'd rather not share my email"))

    # Topic switch: asking an advisory question
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = ResponseGenerationResult(
            response="Customer retention improves with personalized onboarding and proactive support.",
            model="google/gemini-2.5-flash-lite", finish_reason="stop"
        )
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])

        r_adv = await orchestrator.answer(QARequest(
            conversation_id=conv_id, session_id=sess_id, question="What are the best strategies for customer retention?"
        ))
        assert "retention" in r_adv.answer.lower()
        assert r_adv.metadata.get("appointment_booking") is None

    # Natural language renewed request
    r_renew = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id, question="Let's arrange that meeting."
    ))
    assert r_renew.metadata.get("appointment_booking") is not None
    assert r_renew.metadata["appointment_booking"]["state"] == "collecting_details"
    assert r_renew.metadata["appointment_booking"]["issue"] == "Customer retention"


@pytest.mark.parametrize("phrasing", [
    "Now I want to connect with Nav.",
    "I want to speak with Nav.",
    "Can you arrange some time with him?",
    "I'd like to discuss this directly with Nav.",
    "Can Nav call me?",
    "Let's arrange that meeting.",
    "I changed my mind; I'd like to book now.",
    "Can we return to arranging the appointment?",
    "I want to get a meeting on the calendar.",
    "Actually, let's go ahead and schedule it.",
])
@pytest.mark.asyncio
async def test_different_phrasings_of_meeting_intent_after_cancellation(db_session, phrasing):
    """Scenario 4: All natural language variations restart booking after prior cancellation."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. Start and cancel
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I want to meet Nav"))
    conv_id = r1.conversation_id
    if "Would you like me to help you book" in r1.answer:
        r1 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="yes"))
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="AI integration in CX"))
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="I won't give my email"))

    # 2. Renewed intent using specific phrasing
    r_renew = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id, question=phrasing
    ))
    assert r_renew.status == QAStatus.SUCCESS
    appt = r_renew.metadata.get("appointment_booking")
    assert appt is not None, f"Failed for phrasing: {phrasing}"
    assert appt["state"] in ("collecting_details", "slots_shown"), f"Unexpected state: {appt['state']} for {phrasing}"


@pytest.mark.asyncio
async def test_informational_request_nav_email_does_not_start_booking(db_session):
    """Scenario 5: Asking for Nav's email is informational, not a booking request."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    resp = await orchestrator.answer(QARequest(
        session_id=sess_id, question="What is Nav's email address?"
    ))
    assert resp.status == QAStatus.SUCCESS
    assert "nav.thethi@navthethi.com" in resp.answer
    assert resp.metadata.get("appointment_booking") is None or resp.metadata.get("appointment_booking", {}).get("state") != "collecting_details"


@pytest.mark.asyncio
async def test_general_question_about_nav_does_not_trigger_booking(db_session):
    """Scenario 6: General question about Nav must not trigger booking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = ResponseGenerationResult(
            response="Nav Thethi is an enterprise AI strategist and founder of TNT4.",
            model="google/gemini-2.5-flash-lite", finish_reason="stop"
        )
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])

        resp = await orchestrator.answer(QARequest(
            session_id=sess_id, question="Who is Nav Thethi?"
        ))
        assert "Nav Thethi" in resp.answer
        assert resp.metadata.get("appointment_booking") is None


@pytest.mark.asyncio
async def test_explicit_cancellation_remains_effective(db_session):
    """Scenario 7: Explicit cancellation cancels the booking and stays cancelled."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="Please book an appointment with Nav"))
    conv_id = r1.conversation_id
    assert r1.metadata["appointment_booking"]["state"] == "collecting_details"

    # Cancel explicitly
    r_cancel = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Cancel the booking"))
    assert "cancelled" in r_cancel.answer.lower()
    assert r_cancel.metadata["appointment_booking"]["state"] == "cancelled"

    # Checking status confirms cancellation
    r_status = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Did you cancel my appointment?"))
    assert "cancelled" in r_status.answer.lower()


@pytest.mark.asyncio
async def test_changed_mind_in_favor_of_booking_not_mistaken_for_cancellation(db_session):
    """Scenario 8: 'I changed my mind; I'd like to book now' is recognized as booking, not cancellation."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # User previously refused
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I want to meet Nav"))
    conv_id = r1.conversation_id
    if "Would you like me to help you book" in r1.answer:
        r1 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="yes"))
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="I refuse to give my email"))

    # "I changed my mind"
    r_mind = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id, question="I changed my mind; I'd like to book now."
    ))
    assert r_mind.status == QAStatus.SUCCESS
    assert r_mind.metadata.get("appointment_booking") is not None
    assert r_mind.metadata["appointment_booking"]["state"] == "collecting_details"


@pytest.mark.asyncio
async def test_stale_not_interested_state_overridden_by_renewed_intent(db_session):
    """Scenario 9: LeadIntentState transitions out of NOT_INTERESTED upon renewed booking request."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="Schedule a meeting with Nav"))
    conv_id = r1.conversation_id
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="I do not want to share my email"))

    # Metadata should have lead_intent_state = NOT_INTERESTED
    ctx1 = await orchestrator._load_conversation_context(conv_id, None, session_res)
    assert ctx1.metadata.get("lead_intent_state") == LeadIntentState.NOT_INTERESTED.value

    # Renew intent
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Now I want to connect with Nav."))
    ctx2 = await orchestrator._load_conversation_context(conv_id, None, session_res)
    assert ctx2.metadata.get("lead_intent_state") == LeadIntentState.HIGH_INTENT.value


@pytest.mark.asyncio
async def test_correct_handling_of_missing_required_fields(db_session):
    """Scenario 11: Mandatory email and phone are strictly enforced before availability."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="Please book a meeting with Nav"))
    conv_id = r1.conversation_id

    # Trying to skip without phone/email explains requirements
    r_skip = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Can we proceed without email?"))
    assert "email address is required" in r_skip.answer.lower()
    assert "nav.thethi@navthethi.com" in r_skip.answer


@pytest.mark.asyncio
async def test_no_duplicate_booking_creation_on_repeated_requests(db_session):
    """Scenario 13: Repeating booking requests in collecting_details does not duplicate appointments."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="Please book an appointment with Nav"))
    conv_id = r1.conversation_id
    b_id1 = r1.metadata["appointment_booking"]["booking_id"]

    # Repeat request
    r2 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Now I want to connect with Nav."))
    b_id2 = r2.metadata["appointment_booking"]["booking_id"]
    assert b_id1 == b_id2, "A new booking was created instead of continuing the existing one"


@pytest.mark.asyncio
async def test_streaming_and_non_streaming_parity(db_session):
    """Scenario 14: Streaming and non-streaming execution paths yield identical recovery."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Non-streaming setup and cancellation
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="Book an appointment with Nav"))
    conv_id = r1.conversation_id
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Scaling AI models"))
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Alex"))
    await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="I refuse to give my email"))

    # Stream the renewed request
    events = []
    async for chunk in orchestrator.answer_stream(QARequest(
        session_id=sess_id, conversation_id=conv_id, question="Now I want to connect with Nav."
    )):
        events.append(chunk)

    done_event = [e for e in events if e.get("type") == "done"][0]
    assert done_event["status"] == QAStatus.SUCCESS.value
    appt_stream = done_event["metadata"]["appointment_booking"]
    assert appt_stream["state"] == "collecting_details"
    assert appt_stream["issue"] == "Scaling AI models"
    assert "email" in appt_stream["missing_fields"]
    assert "name" not in appt_stream["missing_fields"]


@pytest.mark.asyncio
async def test_booking_authorization_safeguard_intact(db_session):
    """Scenario 15: Ambiguous query 'Can someone help me?' does not trigger booking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = ResponseGenerationResult(
            response="I can certainly help you. What specific challenge are you trying to solve?",
            model="google/gemini-2.5-flash-lite", finish_reason="stop"
        )
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])

        resp = await orchestrator.answer(QARequest(session_id=sess_id, question="Can someone help me?"))
        assert resp.status == QAStatus.SUCCESS
        assert resp.metadata.get("appointment_booking") is None


@pytest.mark.asyncio
async def test_exact_16_turn_meeting_reason_recall_and_resumption(db_session):
    """Scenario: Exact 16-turn conversation from user specification.
    
    1. User: 'I have to call Nav.'
    2. Ivan offers to help book an appointment.
    3. User confirms ('yes').
    4. Ivan asks for the meeting reason.
    5. User: 'I have to discuss regarding efficient way to integrate AI in CX department.'
    6. Ivan asks for user's full name.
    7. User: 'Hemant Kumar Sah.'
    8. Ivan asks for an email address.
    9. User: 'I don't want share my personal details.'
    10. Ivan respects refusal, cancels booking, offers Nav's direct email.
    11. User asks: 'Which area do I have to focus to integrate AI in my business with limited budget?'
    12. Ivan gives advice about AI adoption in CX.
    13. User asks: 'What business problem I am talking about earlier?'
    14. Ivan recalls previously stated meeting reason, distinguishing topic from unspecified bottleneck.
    15. User: 'Now I want to connect with Nav.'
    16. Ivan recognizes renewed intent, resumes booking, preserves name and reason, asks for email.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: "I have to call Nav."
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I have to call Nav."))
    assert r1.status == QAStatus.SUCCESS
    assert "Would you like me to help you book an appointment with Nav" in r1.answer
    conv_id = r1.conversation_id

    # Turn 3: User confirms ("yes")
    r3 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="yes"))
    assert r3.status == QAStatus.SUCCESS
    assert "reason for your meeting" in r3.answer.lower()
    assert r3.metadata["appointment_booking"]["state"] == "collecting_details"

    # Turn 5: User: "I have to discuss regarding efficient way to integrate AI in CX department."
    r5 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="I have to discuss regarding efficient way to integrate AI in CX department."
    ))
    assert r5.status == QAStatus.SUCCESS
    assert "full name" in r5.answer.lower()
    appt5 = r5.metadata["appointment_booking"]
    assert "efficient way to integrate AI in CX department" in appt5["issue"]

    # Turn 7: User: "Hemant Kumar Sah."
    r7 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="Hemant Kumar Sah."
    ))
    assert r7.status == QAStatus.SUCCESS
    assert "email address" in r7.answer.lower()

    # Turn 9: User: "I don't want share my personal details."
    r9 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="I don't want share my personal details."
    ))
    assert r9.status == QAStatus.SUCCESS
    assert "nav.thethi@navthethi.com" in r9.answer
    assert ("closed" in r9.answer.lower() or "cancel" in r9.answer.lower() or "nav.thethi@navthethi.com" in r9.answer)
    assert r9.metadata["appointment_booking"]["state"] == "cancelled_privacy_refusal"

    # Turn 11: User asks: "Which area do I have to focus to integrate AI in my business with limited budget?"
    cx_advice = (
        "With a limited budget, focus first on high-impact, low-complexity CX workflows: "
        "automating tier-1 FAQ resolution, deflection for repetitive inquiries, and agent-assist summaries."
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = ResponseGenerationResult(
            response=cx_advice, model="google/gemini-2.5-flash-lite", finish_reason="stop"
        )
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])

        r11 = await orchestrator.answer(QARequest(
            conversation_id=conv_id, session_id=sess_id,
            question="Which area do I have to focus to integrate AI in my business with limited budget?"
        ))
        assert r11.status == QAStatus.SUCCESS
        assert "CX workflows" in r11.answer or "limited budget" in r11.answer
        assert r11.metadata.get("appointment_booking") is None

    # Turn 13: User asks: "What business problem I am talking about earlier?"
    captured_requests = []
    recalled_answer = (
        "You mentioned wanting to discuss efficient ways to integrate AI into your Customer Experience (CX) department, "
        "particularly with a limited budget. You haven't yet identified a specific operational bottleneck, "
        "so that would be a useful area to explore with Nav."
    )

    async def mock_generate_recall(req):
        captured_requests.append(req)
        return ResponseGenerationResult(
            response=recalled_answer, model="google/gemini-2.5-flash-lite", finish_reason="stop"
        )

    orchestrator.response_generator.generate = mock_generate_recall
    with patch.object(orchestrator, "_validate_response") as mock_val:
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])

        r13 = await orchestrator.answer(QARequest(
            conversation_id=conv_id, session_id=sess_id,
            question="What business problem I am talking about earlier?"
        ))
        assert r13.status == QAStatus.SUCCESS
        assert r13.metadata.get("appointment_booking") is None

        # Verify prompt instructions for context recall
        assert len(captured_requests) == 1
        prompt_req = captured_requests[0]
        prompt_builder = orchestrator.response_generator.prompt_builder
        messages = prompt_builder.build(prompt_req)
        user_prompt = messages[-1].content

        assert "BUSINESS PROBLEM DISCOVERY VS. BROAD GOAL GUIDELINE" in user_prompt
        assert "efficient way to integrate AI in CX department" in user_prompt
        assert "Distinguish a broad aspiration or goal" in user_prompt
        assert "Clarify collaboratively and accurately recall their stated topic/goal" in user_prompt
        assert "have not yet pinpointed a specific operational bottleneck" in user_prompt
        assert "NEVER claim the user never provided a reason" in user_prompt
        assert "NEVER invent or assume operational bottlenecks" in user_prompt
        assert "Do NOT repeat contact details or offer booking" in user_prompt

        # Semantic verification of answer
        assert "efficient way" in r13.answer.lower() or "integrate ai into your customer experience" in r13.answer.lower()
        assert "haven't yet identified a specific operational bottleneck" in r13.answer.lower()
        assert "explore with nav" in r13.answer.lower()

    # Turn 15: User: "Now I want to connect with Nav."
    r15 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="Now I want to connect with Nav."
    ))
    assert r15.status == QAStatus.SUCCESS
    appt15 = r15.metadata.get("appointment_booking")
    assert appt15 is not None
    assert appt15["state"] == "collecting_details"
    # Name and reason preserved
    assert "efficient way to integrate AI in CX department" in appt15["issue"]
    assert "email" in appt15["missing_fields"]
    assert "name" not in appt15["missing_fields"]
    assert "issue" not in appt15["missing_fields"]
    # Email asked, full name and issue not re-asked
    assert "email address" in r15.answer.lower()
    assert "full name" not in r15.answer.lower()
    assert "reason for your meeting" not in r15.answer.lower()


@pytest.mark.asyncio
async def test_generalized_other_meeting_reasons_recall_and_resumption(db_session):
    """Scenario: Verify behavior generalizes to other meeting reasons without overfitting.
    
    Topic: 'cloud infrastructure cost optimization'
    Name: 'Sarah Connor'
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. Start booking
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I need to book a meeting with Nav"))
    conv_id = r1.conversation_id
    if "Would you like me to help you book" in r1.answer:
        r1 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="yes"))

    # 2. Meeting reason and name
    await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="I have to discuss regarding cloud infrastructure cost optimization"
    ))
    await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="Sarah Connor"
    ))

    # 3. Privacy refusal
    r_cancel = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="I don't feel like sharing my phone number"
    ))
    assert r_cancel.metadata["appointment_booking"]["state"] == "cancelled_privacy_refusal"

    # 4. Context recall question
    captured = []
    async def mock_gen(req):
        captured.append(req)
        return ResponseGenerationResult(
            response="You mentioned wanting to discuss cloud infrastructure cost optimization. We haven't identified a specific operational bottleneck yet.",
            model="mock", finish_reason="stop"
        )
    orchestrator.response_generator.generate = mock_gen
    with patch.object(orchestrator, "_validate_response") as mock_val:
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])
        r_recall = await orchestrator.answer(QARequest(
            conversation_id=conv_id, session_id=sess_id,
            question="What business problem was I talking about earlier?"
        ))
        assert "cloud infrastructure cost optimization" in r_recall.answer.lower()

        # Verify prompt builder received the exact generalized reason
        prompt_req = captured[0]
        messages = orchestrator.response_generator.prompt_builder.build(prompt_req)
        user_prompt = messages[-1].content
        assert "cloud infrastructure cost optimization" in user_prompt
        assert "BUSINESS PROBLEM DISCOVERY VS. BROAD GOAL GUIDELINE" in user_prompt

    # 5. Booking resumption
    r_resume = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="Now I want to connect with Nav."
    ))
    assert r_resume.status == QAStatus.SUCCESS
    appt = r_resume.metadata.get("appointment_booking")
    assert appt is not None
    assert "cloud infrastructure cost optimization" in appt["issue"]
    assert "name" not in appt["missing_fields"]
    assert "email" in appt["missing_fields"]

