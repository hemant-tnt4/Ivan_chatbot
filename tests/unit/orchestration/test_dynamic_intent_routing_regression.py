"""Regression tests for dynamic intent routing and booking-state management (Scenarios 1 - 10)."""

import uuid
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.booking.schemas import BookingStatus, BookingState
from app.booking.service import AppointmentBookingService
from app.db.models import AppointmentModel
from app.intelligence.schemas import IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from sqlalchemy import select


def _pass():
    return ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])


@pytest.mark.asyncio
async def test_scenario_1_booking_to_unrelated_question(db_session):
    """Scenario 1: Start booking, collect name, decline email, then ask unrelated AI question.
    Expected: Ivan answers the question via RAG, does not ask for email, preserves pending booking."""
    orch = ConversationQAOrchestrator(db_session)
    session_res = await orch.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: Initial booking request
    r1 = await orch.answer(QARequest(
        session_id=sess_id,
        question="I'd like to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    assert r1.status == QAStatus.SUCCESS
    conv_id = r1.conversation_id
    assert "full name" in r1.answer.lower() or "name" in r1.answer.lower()

    # Turn 2: Provide name
    r2 = await orch.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Alex Johnson"
    ))
    assert r2.status == QAStatus.SUCCESS
    assert "email" in r2.answer.lower()

    # Turn 3: Refuse email
    r3 = await orch.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I don't want to share my email address."
    ))
    assert r3.status == QAStatus.SUCCESS
    assert "contact@navthethi.com" in r3.answer

    # Turn 4: Renewed booking intent but still declines email
    r4 = await orch.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I've changed my mind. I'd like to book a meeting with Nav now, but I still don't want to share my email address. Can we proceed?"
    ))
    assert r4.status == QAStatus.SUCCESS
    assert "email address is required" in r4.answer.lower()

    # Turn 5: Primary bug scenario - Topic switch to AI automation
    ai_answer = (
        "AI automation helps reduce repetitive work by orchestrating routine processes, "
        "automating unstructured data ingestion, and establishing decision rules."
    )
    with patch.object(orch, "_generate_response") as mock_gen, \
         patch.object(orch, "_validate_response", return_value=_pass()):
        mock_gen.return_value = ResponseGenerationResult(
            response=ai_answer,
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        r5 = await orch.answer(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="Let's leave the meeting aside. How could AI automation help reduce repetitive work in my business?"
        ))

    assert r5.status == QAStatus.SUCCESS
    # Must answer the AI automation question
    assert "automation" in r5.answer.lower() or "repetitive" in r5.answer.lower()
    # Must NOT ask for email again or repeat booking prompt
    assert "what email address should i use" not in r5.answer.lower()
    assert "to arrange a meeting with nav" not in r5.answer.lower()

    # The pending booking must NOT be cancelled
    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(AppointmentModel.conversation_id == uuid.UUID(conv_id))
        .order_by(AppointmentModel.created_at.desc())
    )
    active_appt = appt_res.scalars().first()
    assert active_appt is not None
    assert active_appt.status == BookingStatus.PENDING.value
    assert active_appt.issue == "how to integrate AI into my business operations"


@pytest.mark.asyncio
async def test_scenario_2_booking_to_unrelated_question_paraphrases(db_session):
    """Scenario 2: Natural-language variation of topic switches from a booking flow."""
    orch = ConversationQAOrchestrator(db_session)
    session_res = await orch.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    paraphrases = [
        ("Forget the meeting for now. What is the VETO protocol?", "veto"),
        ("I have another question. Can you explain SMAF?", "smaf"),
        ("Let's talk about something else. What are Nav's consulting rates?", "rate"),
    ]

    for question_text, expected_keyword in paraphrases:
        r1 = await orch.answer(QARequest(
            session_id=sess_id,
            question="I want to book an appointment with Nav to discuss AI integration."
        ))
        conv_id = r1.conversation_id

        with patch.object(orch, "_generate_response") as mock_gen, \
             patch.object(orch, "_validate_response", return_value=_pass()):
            mock_gen.return_value = ResponseGenerationResult(
                response=f"Here is information regarding {expected_keyword} for your question.",
                model="gpt-4o-mini",
                finish_reason="stop"
            )
            r2 = await orch.answer(QARequest(
                conversation_id=conv_id,
                session_id=sess_id,
                question=question_text
            ))
        assert r2.status == QAStatus.SUCCESS
        assert expected_keyword in r2.answer.lower()
        assert "what email" not in r2.answer.lower()
        assert "may i have your full name" not in r2.answer.lower()


@pytest.mark.asyncio
async def test_scenario_3_resume_booking_after_topic_switch(db_session):
    """Scenario 3: Return to booking after discussing another topic.
    Expected: Resumes existing pending workflow, preserves collected details and purpose, asks for missing fields."""
    orch = ConversationQAOrchestrator(db_session)
    session_res = await orch.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: Start booking with issue
    r1 = await orch.answer(QARequest(
        session_id=sess_id,
        question="I'd like to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    conv_id = r1.conversation_id

    # Turn 2: Provide name
    r2 = await orch.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Alex Johnson"
    ))
    assert "email" in r2.answer.lower()

    # Turn 3: Topic switch
    with patch.object(orch, "_generate_response") as mock_gen, \
         patch.object(orch, "_validate_response", return_value=_pass()):
        mock_gen.return_value = ResponseGenerationResult(
            response="AI automation reduces repetitive manual workflows across operations.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        r3 = await orch.answer(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="Let's leave the meeting aside. How could AI automation help reduce repetitive work in my business?"
        ))
    assert "automation" in r3.answer.lower()
    assert "email" not in r3.answer.lower()

    # Turn 4: Resume booking
    r4 = await orch.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Can we return to booking?"
    ))
    assert r4.status == QAStatus.SUCCESS
    ans = r4.answer.lower()
    # Should welcome back or continue
    assert "continue" in ans or "finish" in ans or "welcome" in ans or "let's" in ans
    # Should ask for the next missing field (email)
    assert "email" in ans
    # Should NOT ask for name again since name is already collected
    assert "may i have your full name" not in ans
    # Should NOT claim confirmed
    assert "appointment has been confirmed" not in ans
    assert "booked for" not in ans


@pytest.mark.asyncio
async def test_scenario_4_changed_mind_and_email_refusal(db_session):
    """Scenario 4: 'I've changed my mind. I'd like to book a meeting with Nav now, but I still don't want to share my email address. Can we proceed?'
    Expected: recognizes booking intent, explains email requirement, offers direct email, doesn't falsely cancel or book."""
    orch = ConversationQAOrchestrator(db_session)
    session_res = await orch.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    r1 = await orch.answer(QARequest(
        session_id=sess_id,
        question="I'd like to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    conv_id = r1.conversation_id

    # Decline and close
    r2 = await orch.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I don't want to share my email address."
    ))
    assert "closed the appointment booking request" not in r2.answer.lower()
    assert "contact@navthethi.com" in r2.answer

    # Renewed booking intent with refusal
    r3 = await orch.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I've changed my mind. I'd like to book a meeting with Nav now, but I still don't want to share my email address. Can we proceed?"
    ))
    assert r3.status == QAStatus.SUCCESS
    assert "email address is required" in r3.answer.lower()
    assert "contact@navthethi.com" in r3.answer
    assert "appointment is confirmed" not in r3.answer.lower()


@pytest.mark.asyncio
async def test_scenario_5_explicit_cancellation(db_session):
    """Scenario 5: User explicitly asks to cancel or stop the pending booking workflow."""
    orch = ConversationQAOrchestrator(db_session)
    session_res = await orch.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    r1 = await orch.answer(QARequest(
        session_id=sess_id,
        question="I want to book an appointment with Nav to discuss AI."
    ))
    conv_id = r1.conversation_id

    r2 = await orch.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Please cancel the booking."
    ))
    assert r2.status == QAStatus.SUCCESS
    assert "cancelled the appointment workflow" in r2.answer.lower() or "cancelled" in r2.answer.lower()

    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(AppointmentModel.conversation_id == uuid.UUID(conv_id))
        .order_by(AppointmentModel.created_at.desc())
    )
    appt = appt_res.scalars().first()
    assert appt.status == BookingStatus.CANCELLED.value


@pytest.mark.asyncio
async def test_scenario_6_false_cancellation_prevention(db_session):
    """Scenario 6: User says they want to stop discussing a subject or change topic.
    Expected: do not cancel the pending booking."""
    orch = ConversationQAOrchestrator(db_session)
    session_res = await orch.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    r1 = await orch.answer(QARequest(
        session_id=sess_id,
        question="I'd like to book a meeting with Nav to discuss AI strategy."
    ))
    conv_id = r1.conversation_id

    with patch.object(orch, "_generate_response") as mock_gen, \
         patch.object(orch, "_validate_response", return_value=_pass()):
        mock_gen.return_value = ResponseGenerationResult(
            response="Nav focuses on strategic alignment and practical governance for AI agents.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        r2 = await orch.answer(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="I'd like to stop discussing that topic. What does Nav think about AI agents?"
        ))
    assert r2.status == QAStatus.SUCCESS
    assert "ai agents" in r2.answer.lower() or "governance" in r2.answer.lower()

    # The booking is still pending, not cancelled
    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(AppointmentModel.conversation_id == uuid.UUID(conv_id))
        .order_by(AppointmentModel.created_at.desc())
    )
    appt = appt_res.scalars().first()
    assert appt.status == BookingStatus.PENDING.value


@pytest.mark.asyncio
async def test_scenario_7_appointment_status_accuracy(db_session):
    """Scenario 7: Ask whether appointment is booked when it is still pending or not confirmed.
    Expected: reports authoritative status accurately."""
    orch = ConversationQAOrchestrator(db_session)
    session_res = await orch.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    r1 = await orch.answer(QARequest(
        session_id=sess_id,
        question="I want to book an appointment with Nav to discuss AI."
    ))
    conv_id = r1.conversation_id

    # Check status
    r2 = await orch.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Is my appointment booked?"
    ))
    assert r2.status == QAStatus.SUCCESS
    # Must report not yet confirmed
    assert "not yet confirmed" in r2.answer.lower() or "not confirmed" in r2.answer.lower()


@pytest.mark.asyncio
async def test_scenario_8_context_preservation(db_session):
    """Scenario 8: Resume booking after topic switch and verify meeting purpose is preserved."""
    orch = ConversationQAOrchestrator(db_session)
    session_res = await orch.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Start booking with specific purpose
    r1 = await orch.answer(QARequest(
        session_id=sess_id,
        question="I'd like to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    conv_id = r1.conversation_id

    # Give name
    r2 = await orch.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Alex Johnson"
    ))

    # Switch topic
    with patch.object(orch, "_generate_response") as mock_gen, \
         patch.object(orch, "_validate_response", return_value=_pass()):
        mock_gen.return_value = ResponseGenerationResult(
            response="Nav has over two decades of enterprise transformation experience.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        r3 = await orch.answer(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="Tell me about Nav's background first."
        ))
    assert "experience" in r3.answer.lower()

    # Resume booking
    r4 = await orch.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Let's resume booking."
    ))
    assert r4.status == QAStatus.SUCCESS
    ans = r4.answer.lower()
    # Purpose must be preserved in context
    assert "how to integrate ai into my business operations" in ans or "email" in ans

    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(AppointmentModel.conversation_id == uuid.UUID(conv_id))
        .order_by(AppointmentModel.created_at.desc())
    )
    appt = appt_res.scalars().first()
    assert appt.issue == "how to integrate AI into my business operations"
    assert appt.name == "Alex Johnson"


@pytest.mark.asyncio
async def test_scenario_9_ambiguous_and_mixed_intent(db_session):
    """Scenario 9: Test message containing a booking mention alongside a substantive inquiry.
    Expected: dominant inquiry intent is answered without prematurely resuming intake."""
    orch = ConversationQAOrchestrator(db_session)
    session_res = await orch.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    r1 = await orch.answer(QARequest(
        session_id=sess_id,
        question="I'd like to book an appointment with Nav to discuss AI operations."
    ))
    conv_id = r1.conversation_id

    with patch.object(orch, "_generate_response") as mock_gen, \
         patch.object(orch, "_validate_response", return_value=_pass()):
        mock_gen.return_value = ResponseGenerationResult(
            response="Setting up an AI center of excellence helps de-risk adoption and standardize tooling.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        r2 = await orch.answer(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="Before we finalize any meeting, what is the best way to structure an AI center of excellence?"
        ))
    assert r2.status == QAStatus.SUCCESS
    assert "center of excellence" in r2.answer.lower() or "excellence" in r2.answer.lower()
    assert "email" not in r2.answer.lower()


@pytest.mark.asyncio
async def test_scenario_10_streaming_consistency(db_session):
    """Scenario 10: Verify streaming path (answer_stream) behaves identically for topic switch and resumption."""
    orch = ConversationQAOrchestrator(db_session)
    session_res = await orch.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1 streaming
    events1 = []
    async for event in orch.answer_stream(QARequest(
        session_id=sess_id,
        question="I want to book a meeting with Nav to discuss enterprise AI strategy."
    )):
        events1.append(event)
    done1 = [e for e in events1 if e.get("type") == "done"][0]
    conv_id = done1["conversation_id"]
    assert "full name" in done1["answer"].lower() or "name" in done1["answer"].lower()

    # Turn 2: Provide name
    events2 = []
    async for event in orch.answer_stream(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Alex Johnson"
    )):
        events2.append(event)
    done2 = [e for e in events2 if e.get("type") == "done"][0]
    assert "email" in done2["answer"].lower()

    # Turn 3: Topic switch in streaming
    async def mock_stream(gen_req):
        yield "AI governance ensures regulatory compliance and reliability across enterprise teams."

    with patch.object(orch.response_generator, "stream", side_effect=mock_stream), \
         patch.object(orch, "_generate_response") as mock_gen, \
         patch.object(orch, "_validate_response", return_value=_pass()):
        mock_gen.return_value = ResponseGenerationResult(
            response="AI governance ensures regulatory compliance and reliability across enterprise teams.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        events3 = []
        async for event in orch.answer_stream(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="Let's leave the meeting aside. How does AI governance help enterprises?"
        )):
            events3.append(event)
    done3 = [e for e in events3 if e.get("type") == "done"][0]
    assert "governance" in done3["answer"].lower()
    assert "what email" not in done3["answer"].lower()


def test_strong_relevance_does_not_share_link_without_user_consent():
    intent = IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="organizational maturity concern",
        assessment_relevance="strong",
    )
    answer = ConversationQAOrchestrator._ensure_assessment_recommendation_link(
        "A cross-functional baseline can help clarify priorities.", intent
    )
    assert "https://nav.ac/dma7t" not in answer

    accepted = ConversationQAOrchestrator._ensure_assessment_recommendation_link(
        answer, intent, consent=True
    )
    assert accepted.count("https://nav.ac/dma7t") == 1

    unchanged = ConversationQAOrchestrator._ensure_assessment_recommendation_link(accepted, intent, consent=True)
    assert unchanged == accepted

    objected = ConversationQAOrchestrator._ensure_assessment_recommendation_link(
        "Understood; we can discuss another approach.", intent, suppressed=True
    )
    assert "https://nav.ac/dma7t" not in objected
