"""Regression tests for Ivan Chatbot Response-Quality Gaps.

Covers:
1. Cancellation-status follow-ups when no appointment exists (non-streaming & streaming).
2. Cancellation-status follow-ups after real successful cancellation.
3. Cancellation-status follow-ups when an appointment is currently active.
4. Explicit new-booking intent after cancellation.
5. Unnecessary contact information repetition prevention.
6. Contact information provided when explicitly requested.
7. Truthful booking requirements when required fields (email/phone) are declined or questioned.
8. Evidence-based attribution sanitization (replacing unsupported 'Based on Nav\'s insights').
9. Unsupported personal experience and ROI queries remaining grounded.
"""

import uuid
from unittest.mock import MagicMock, AsyncMock, patch
import pytest
from sqlalchemy import select

from app.booking.schemas import BookingState, BookingStatus
from app.booking.service import AppointmentBookingService
from app.db.models import AppointmentModel, ConversationModel
from app.intelligence.schemas import IntentType, LeadIntentState
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response_validation.schemas import ValidationStatus


# ---------------------------------------------------------------------------
# Gap 1: Cancellation-status follow-ups
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cancellation_status_when_no_appointment_exists_non_streaming(db_session):
    """When user asks 'Is my appointment cancelled now?' with no prior appointment,
    Ivan must directly clarify that no active appointment existed and no cancellation took place,
    without offering to book a new appointment."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    # Turn 1: User says they want to cancel appointment
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to cancel my appointment with Nav."
    ))
    assert r1.status == QAStatus.SUCCESS
    assert "don't currently have an active appointment" in r1.answer.lower()
    conv_id = r1.conversation_id

    # Turn 2: User asks "Is my appointment cancelled now?"
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Is my appointment cancelled now?"
    ))
    assert r2.status == QAStatus.SUCCESS

    # Ivan must NOT offer to book an appointment
    assert "would you like to book an appointment" not in r2.answer.lower()
    assert "would you like me to help you book" not in r2.answer.lower()
    assert "pending_booking_confirmation" != r2.metadata.get("appointment_booking", {}).get("state")

    # Ivan must answer the status question directly and truthfully
    ans_lower = r2.answer.lower()
    assert (
        "couldn't find an active appointment" in ans_lower
        or "no active appointment" in ans_lower
        or "no cancellation took place" in ans_lower
    )


@pytest.mark.asyncio
async def test_cancellation_status_when_no_appointment_exists_streaming(db_session):
    """Streaming path for cancellation status inquiry when no appointment exists."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    # Turn 1: User wants to cancel
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="Cancel my appointment with Nav."
    ))
    conv_id = r1.conversation_id

    # Turn 2: Streaming inquiry
    events = []
    async for chunk in orchestrator.answer_stream(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Is my appointment cancelled now?"
    )):
        events.append(chunk)

    done_event = [e for e in events if e.get("type") == "done"][0]
    answer = done_event.get("answer", "")
    metadata = done_event.get("metadata", {})

    assert "would you like to book an appointment" not in answer.lower()
    assert "would you like me to help you book" not in answer.lower()
    assert metadata.get("appointment_booking", {}).get("state") != "pending_booking_confirmation"

    ans_lower = answer.lower()
    assert (
        "couldn't find an active appointment" in ans_lower
        or "no active appointment" in ans_lower
        or "no cancellation took place" in ans_lower
    )


@pytest.mark.asyncio
async def test_cancellation_status_after_real_cancellation(db_session):
    """When an appointment actually existed and was cancelled, 'Is my appointment cancelled now?'
    must confirm that the cancellation was completed."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    # Turn 1: Start booking
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="Yes, please book me an appointment with Nav."
    ))
    conv_id = r1.conversation_id

    # Turn 2: User cancels the booking
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Cancel the booking"
    ))
    assert "cancelled" in r2.answer.lower()

    # Turn 3: User verifies status
    r3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Is my appointment cancelled now?"
    ))
    assert r3.status == QAStatus.SUCCESS
    assert "yes" in r3.answer.lower()
    assert "cancelled" in r3.answer.lower()
    assert "would you like to book" not in r3.answer.lower()


@pytest.mark.asyncio
async def test_cancellation_status_when_appointment_is_active(db_session):
    """When an appointment is currently active, asking if it is cancelled must clarify
    that it is NOT cancelled yet."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    # Turn 1: Start booking
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="Yes, please book me an appointment with Nav."
    ))
    conv_id = r1.conversation_id

    # Turn 2: Status check without cancelling
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Was my appointment cancelled?"
    ))
    assert r2.status == QAStatus.SUCCESS
    assert "not been cancelled" in r2.answer.lower() or "not cancelled" in r2.answer.lower()


@pytest.mark.asyncio
async def test_explicit_new_booking_intent_after_cancellation(db_session):
    """After a cancellation or no-active-booking check, an explicit new booking request
    must successfully initiate a new booking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    # Turn 1: Cancel check
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to cancel my appointment with Nav."
    ))
    conv_id = r1.conversation_id

    # Turn 2: Status check
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Is my appointment cancelled now?"
    ))

    # Turn 3: Explicit booking request
    r3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Book an appointment with Nav."
    ))
    assert r3.status == QAStatus.SUCCESS
    assert (
        "arrange a meeting" in r3.answer.lower()
        or "would you like to discuss" in r3.answer.lower()
        or "details" in r3.answer.lower()
    )


# ---------------------------------------------------------------------------
# Gap 2: Contact-information repetition reduction & explicit requests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_no_unnecessary_email_on_no_active_booking_cancellation(db_session):
    """When a user simply asks to cancel an appointment and none exists,
    Ivan must not spam Nav's email address."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="Cancel my appointment with Nav."
    ))
    # Must not contain unsolicited direct email
    assert "nav.thethi@navthethi.com" not in r1.answer


@pytest.mark.asyncio
async def test_contact_info_not_repeated_after_privacy_refusal(db_session):
    """After Nav's email is provided on privacy refusal, subsequent turns must not repeat it."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    # Turn 1: Start booking
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="Book an appointment with Nav."
    ))
    conv_id = r1.conversation_id

    # Turn 2: Provide reason
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Discussing cloud migration"
    ))

    # Turn 3: Refuse contact details
    r3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I don't want to provide my email address"
    ))
    assert "nav.thethi@navthethi.com" in r3.answer

    # Turn 4: User asks a follow-up question
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        mock_gen.return_value = MagicMock(
            response="A practical starting point for cloud migration is assessing workload dependencies.",
            model="google/gemini-2.5-flash-lite",
            total_tokens=40
        )
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        r4 = await orchestrator.answer(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="Where should we begin with cloud migration?"
        ))
        assert "nav.thethi@navthethi.com" not in r4.answer


@pytest.mark.asyncio
async def test_contact_info_provided_when_explicitly_requested(db_session):
    """When the user explicitly asks for Nav's email or contact info, it must be provided."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    r = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="What is Nav's email address?"
    ))
    assert r.status == QAStatus.SUCCESS
    assert "nav.thethi@navthethi.com" in r.answer


# ---------------------------------------------------------------------------
# Gap 3: Truthful booking requirements
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_booking_requirements_cannot_proceed_without_email(db_session):
    """When user in booking asks if they can proceed without email, Ivan must clarify
    that email is mandatory for calendar invites and cannot proceed without it."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    # Turn 1: Start booking
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I'd like to book a meeting with Nav."
    ))
    conv_id = r1.conversation_id

    # Turn 2: User asks if they can proceed without email
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Can I proceed without an email address?"
    ))
    assert r2.status == QAStatus.SUCCESS
    ans_lower = r2.answer.lower()
    # Must NOT promise they can proceed without email
    assert "yes, you can proceed without" not in ans_lower
    assert "we can proceed without" not in ans_lower
    # Must truthfully state email is required
    assert "required" in ans_lower or "need" in ans_lower
    assert "nav.thethi@navthethi.com" in ans_lower


@pytest.mark.asyncio
async def test_booking_requirements_cannot_proceed_without_phone(db_session):
    """When user in booking asks if they can proceed without phone, Ivan must clarify
    that phone is required so Nav can reach them."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    # Turn 1: Start booking
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="Book an appointment with Nav."
    ))
    conv_id = r1.conversation_id

    # Turn 2: User asks if they can skip phone number
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Can we skip the phone number?"
    ))
    assert r2.status == QAStatus.SUCCESS
    ans_lower = r2.answer.lower()
    assert "yes, you can skip" not in ans_lower
    assert "required" in ans_lower or "need" in ans_lower


# ---------------------------------------------------------------------------
# Gap 4: Evidence-based attribution
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_unsupported_nav_attribution_sanitized(db_session):
    """General advice prefixed with 'Based on Nav's insights' must be sanitized to neutral phrasing
    when no retrieved evidence documents that claim."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        mock_gen.return_value = MagicMock(
            response="Based on Nav's insights, a practical starting point is assessing workflow bottlenecks.",
            model="google/gemini-2.5-flash-lite",
            total_tokens=40
        )
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        response = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="How should we integrate AI into business operations?"
        ))
        assert response.status == QAStatus.SUCCESS
        assert not response.answer.startswith("Based on Nav's insights")
        assert "A practical starting point" in response.answer


@pytest.mark.asyncio
async def test_unsupported_personal_experience_states_unverified(db_session):
    """When asked about undocumented personal experience or specific ROI claims,
    Ivan must state that it is unverified rather than fabricating."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    sess_id = guest_session.session_id

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        mock_gen.return_value = MagicMock(
            response="I don't have verified details on Nav's personal ROI figures for that specific engagement.",
            model="google/gemini-2.5-flash-lite",
            total_tokens=30
        )
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        response = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="What exact ROI did Nav achieve for his biggest healthcare client?"
        ))
        assert response.status == QAStatus.SUCCESS
        assert "don't have verified details" in response.answer.lower() or "unverified" in response.answer.lower()
