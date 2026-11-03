"""Regression tests for Ivan Booking Reactivation After Cancellation.

Ensures that:
1. Exact reproduction sequence: After declining to provide an email and cancellation of the
   booking workflow, asking 'what problem I am facing in my business' answers as a normal
   conversation and does NOT restart booking or ask for email again.
2. Both non-streaming and streaming modes handle this consistently.
3. Ordinary business and technical questions after booking cancellation do not restart booking.
4. Privacy refusal at other stages (name, phone) also cancels cleanly and does not reactivate.
5. Explicit booking requests after cancellation can cleanly restart the booking workflow.
"""

import uuid
from unittest.mock import MagicMock, patch
import pytest

from app.booking.schemas import BookingState, BookingStatus
from app.db.models import ConversationModel
from app.intelligence.schemas import IntentType, LeadIntentState
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus


@pytest.mark.asyncio
async def test_exact_reproduction_sequence_non_streaming(db_session):
    """Scenario 1: Exact reproduction sequence from user report in non-streaming mode."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. User: "I want to call nav"
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I want to call nav"))
    assert r1.status == QAStatus.SUCCESS
    assert "Would you like me to help you book an appointment with Nav" in r1.answer
    conv_id = r1.conversation_id

    # 2. Ivan offers appointment booking. User confirms: "yes"
    r2 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="yes"))
    assert r2.status == QAStatus.SUCCESS
    assert "arrange a meeting with nav" in r2.answer.lower()
    assert r2.metadata["appointment_booking"]["state"] == "collecting_details"

    # 3. User provides reason: "after how I can integrate ai in business operation"
    r3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="after how I can integrate ai in business operation"
    ))
    assert r3.status == QAStatus.SUCCESS
    assert "May I have your full name?" in r3.answer

    # 4. User provides name: "Hemant Kumar Sah"
    r4 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="Hemant Kumar Sah"
    ))
    assert r4.status == QAStatus.SUCCESS
    assert "What email address should I use for the calendar invitation?" in r4.answer

    # 5. User declines to provide email: "I don't want to provide my email address"
    r5 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="I don't want to provide my email address"
    ))
    assert r5.status == QAStatus.SUCCESS
    assert "nav.thethi@navthethi.com" in r5.answer
    assert ("cancelled" in r5.answer.lower() or "closed" in r5.answer.lower() or "nav.thethi@navthethi.com" in r5.answer)
    assert r5.metadata["appointment_booking"]["state"] == "cancelled_privacy_refusal"

    # 6. User: "what problem I am facing in my business"
    # Ivan MUST respond as normal conversation. Must NOT restart appointment booking or ask for email again!
    r6 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="what problem I am facing in my business"
    ))
    assert r6.status == QAStatus.SUCCESS
    # Must NOT ask for email again
    assert "calendar invitation" not in r6.answer.lower()
    assert "what email address" not in r6.answer.lower()
    assert "to arrange a meeting with nav" not in r6.answer.lower()
    # Must NOT have active collecting_details appointment booking
    appt_meta = r6.metadata.get("appointment_booking")
    assert appt_meta is None or appt_meta.get("state") != "collecting_details"
    assert r6.metadata["pipeline_metadata"]["routing_decision"].get("workflow") != "appointment_booking"

    # 7. User: "Yes, please book me a meeting with Nav." (explicit resumption)
    # Explicit booking request can restart the booking workflow.
    r7 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="Yes, please book me a meeting with Nav."
    ))
    assert r7.status == QAStatus.SUCCESS
    assert r7.metadata.get("appointment_booking") is not None
    assert r7.metadata["appointment_booking"]["state"] == "collecting_details"


@pytest.mark.asyncio
async def test_exact_reproduction_sequence_streaming(db_session):
    """Scenario 2: Exact reproduction sequence from user report in streaming mode."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    async def _collect_stream(question: str, conv_id: str = None):
        events = []
        async for chunk in orchestrator.answer_stream(QARequest(
            session_id=sess_id, conversation_id=conv_id, question=question
        )):
            events.append(chunk)
        done_event = [e for e in events if e.get("type") == "done"][0]
        return done_event.get("answer", ""), done_event.get("metadata", {}), done_event.get("conversation_id")

    # 1. "I want to call nav"
    ans1, meta1, conv_id = await _collect_stream("I want to call nav")
    assert "Would you like me to help you book an appointment with Nav" in ans1

    # 2. "yes"
    ans2, meta2, _ = await _collect_stream("yes", conv_id)
    assert meta2["appointment_booking"]["state"] == "collecting_details"

    # 3. Topic
    ans3, meta3, _ = await _collect_stream("after how I can integrate ai in business operation", conv_id)
    assert "May I have your full name?" in ans3

    # 4. Name
    ans4, meta4, _ = await _collect_stream("Hemant Kumar Sah", conv_id)
    assert "What email address should I use for the calendar invitation?" in ans4

    # 5. Email refusal
    ans5, meta5, _ = await _collect_stream("I don't want to provide my email address", conv_id)
    assert "nav.thethi@navthethi.com" in ans5
    assert meta5["appointment_booking"]["state"] in ("cancelled", "cancelled_privacy_refusal", "booking_cancelled_privacy_refusal")

    # 6. "what problem I am facing in my business"
    ans6, meta6, _ = await _collect_stream("what problem I am facing in my business", conv_id)
    assert "calendar invitation" not in ans6.lower()
    assert "what email address" not in ans6.lower()
    assert "to arrange a meeting with nav" not in ans6.lower()
    appt_meta = meta6.get("appointment_booking")
    assert appt_meta is None or appt_meta.get("state") != "collecting_details"

    # 7. Explicit resumption
    ans7, meta7, _ = await _collect_stream("Yes, please book me a meeting with Nav.", conv_id)
    assert meta7.get("appointment_booking") is not None
    assert meta7["appointment_booking"]["state"] == "collecting_details"


@pytest.mark.asyncio
async def test_new_business_question_after_cancellation_does_not_restart_booking(db_session):
    """Scenario 3: A new business-related question after booking cancellation does not restart booking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: Start booking directly
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="Yes, please book an appointment with Nav to discuss AI strategy."
    ))
    assert r1.status == QAStatus.SUCCESS
    assert r1.metadata["appointment_booking"]["state"] == "collecting_details"
    conv_id = r1.conversation_id

    # Turn 2: User cancels booking
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I changed my mind, cancel the appointment."
    ))
    assert r2.status == QAStatus.SUCCESS
    assert "cancelled" in r2.answer.lower()
    assert r2.metadata["appointment_booking"]["state"] in ("cancelled", "booking_cancelled")

    # Turn 3: Business question: "How does Nav approach AI transformation in enterprise?"
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = ResponseGenerationResult(
            response="Nav focuses on pragmatic enterprise AI roadmaps, technical feasibility, and measurable ROI.",
            model="google/gemini-2.5-flash-lite",
            finish_reason="stop"
        )
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])

        r3 = await orchestrator.answer(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="How does Nav approach AI transformation in enterprise?"
        ))
        assert r3.status == QAStatus.SUCCESS
        assert "Nav focuses on pragmatic enterprise AI roadmaps" in r3.answer
        assert "calendar invitation" not in r3.answer.lower()
        assert "what email address" not in r3.answer.lower()
        appt_meta = r3.metadata.get("appointment_booking")
        assert appt_meta is None or appt_meta.get("state") not in ("collecting_details", "slots_shown")


@pytest.mark.asyncio
async def test_privacy_refusal_at_phone_stage_does_not_reactivate(db_session, mock_brevo_delivery):
    """Scenario 4: Privacy refusal at phone stage cancels and does not reactivate on business query."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. Start booking
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="Yes, please book me an appointment with Nav."
    ))
    conv_id = r1.conversation_id

    # 2. Topic
    r2 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Cloud AI migration"))
    # 3. Name
    r3 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Alice Smith"))
    # 4. Email
    r4 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="alice@example.com"))
    assert "sent a 6-digit code" in r4.answer
    r4_verified = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question=mock_brevo_delivery.code_for("alice@example.com"),
    ))
    assert "Email verified" in r4_verified.answer
    # 5. Company
    r5 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Acme Inc"))
    assert "phone" in r5.answer.lower()

    # 6. Refuse phone number
    r6 = await orchestrator.answer(QARequest(
        conversation_id=conv_id, session_id=sess_id,
        question="I don't feel comfortable sharing my phone number"
    ))
    assert r6.status == QAStatus.SUCCESS
    assert "nav.thethi@navthethi.com" in r6.answer

    # 7. User asks general technical question
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = ResponseGenerationResult(
            response="Fine-tuning is recommended when domain-specific style or vocabulary cannot be captured via prompting alone.",
            model="google/gemini-2.5-flash-lite",
            finish_reason="stop"
        )
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])

        r7 = await orchestrator.answer(QARequest(
            conversation_id=conv_id, session_id=sess_id,
            question="When should a team fine-tune vs prompt engineer?"
        ))
        assert r7.status == QAStatus.SUCCESS
        assert "Fine-tuning is recommended" in r7.answer
        assert "phone number" not in r7.answer.lower()
        assert "calendar invitation" not in r7.answer.lower()
        appt_meta = r7.metadata.get("appointment_booking")
        assert appt_meta is None or appt_meta.get("state") not in ("collecting_details", "slots_shown")
