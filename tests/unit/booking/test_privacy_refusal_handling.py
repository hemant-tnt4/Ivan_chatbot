"""Production-Grade Privacy Refusal Handling Tests.

Validates:
- Context-aware classification of booking responses into:
  PROVIDED_DETAIL, PRIVACY_REFUSAL, SKIP_REQUEST, CLARIFICATION_REQUEST,
  BOOKING_CANCELLATION, UNRELATED_OR_AMBIGUOUS.
- Natural-language variations of privacy refusals handled on first attempt.
- Service-level state transitions and verified fallback contact (nav.thethi@navthethi.com).
- Repeated refusals handled gracefully without looping or re-prompting.
- Distinction between refusals, clarifications, skip requests, and abandonments.
- Non-streaming and streaming orchestration parity with database consistency.
- Assessment link requests remain completely separate and unperturbed.
"""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from sqlalchemy import select

from app.booking.calendar import CalendarProvider
from app.booking.schemas import (
    BookingResponseCategory,
    BookingState,
    BookingStatus,
)
from app.booking.service import AppointmentBookingService
from app.db.models import AppointmentModel, ConversationModel
from app.intelligence.schemas import LeadIntentState
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response_validation.schemas import ValidationStatus


class FakeCalendar(CalendarProvider):
    async def get_freebusy(self, time_min, time_max):
        return []

    async def list_events(self, time_min, time_max):
        return []

    async def create_event(self, event_payload):
        return {"id": "event_123", "status": "confirmed"}

    async def update_event(self, event_id, event_payload):
        return {"id": event_id, "status": "confirmed"}

    async def delete_event(self, event_id):
        return None

    async def get_calendar_timezone(self):
        return "UTC"


def _make_booking(state=BookingState.COLLECTING_DETAILS.value, status=BookingStatus.PENDING.value):
    b = AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=uuid.uuid4(),
        contact_id=None,
        status=status,
        state=state,
    )
    b.name = "Hemant Kumar Sah"
    b.issue = "AI Integration"
    b.email = None
    b.phone = None
    b.company_name = "TNT4"
    return b


def _db_result(booking=None):
    mock = MagicMock()
    mock.scalars.return_value.first.return_value = booking
    mock.scalars.return_value.all.return_value = [booking] if booking else []
    mock.scalar_one_or_none.return_value = booking
    return mock


# =====================================================================
# 1. Classification Tests
# =====================================================================

@pytest.mark.parametrize(
    "message,field,expected",
    [
        ("I don't want to share my personal details.", "email", BookingResponseCategory.PRIVACY_REFUSAL),
        ("I don't want to share about my personal details.", "email", BookingResponseCategory.PRIVACY_REFUSAL),
        ("I'd rather not give you my email.", "email", BookingResponseCategory.PRIVACY_REFUSAL),
        ("That's private.", "phone", BookingResponseCategory.PRIVACY_REFUSAL),
        ("I'm not comfortable providing that.", "phone", BookingResponseCategory.PRIVACY_REFUSAL),
        ("I'd prefer not to disclose that information.", "company_name", BookingResponseCategory.PRIVACY_REFUSAL),
        ("I don't want to provide my company details.", "company_name", BookingResponseCategory.PRIVACY_REFUSAL),
        ("I don't want to give you that.", "phone", BookingResponseCategory.PRIVACY_REFUSAL),
        ("Let's not share personal information here.", "email", BookingResponseCategory.PRIVACY_REFUSAL),
        ("Can I contact Nav directly instead?", "email", BookingResponseCategory.PRIVACY_REFUSAL),
        ("I'd rather not.", "email", BookingResponseCategory.PRIVACY_REFUSAL),
        ("Prefer not to.", "phone", BookingResponseCategory.PRIVACY_REFUSAL),
        ("No email.", "email", BookingResponseCategory.PRIVACY_REFUSAL),
        ("That is confidential.", "company_name", BookingResponseCategory.PRIVACY_REFUSAL),
        # Clarifications
        ("Why do you need my phone number?", "phone", BookingResponseCategory.CLARIFICATION_REQUEST),
        ("Why do you need my email?", "email", BookingResponseCategory.CLARIFICATION_REQUEST),
        ("What do you need my company details for?", "company_name", BookingResponseCategory.CLARIFICATION_REQUEST),
        ("Why is this required?", "name", BookingResponseCategory.CLARIFICATION_REQUEST),
        # Skip requests
        ("Can we skip this?", "phone", BookingResponseCategory.SKIP_REQUEST),
        ("Can I skip providing my email?", "email", BookingResponseCategory.SKIP_REQUEST),
        ("Can we proceed without a phone number?", "phone", BookingResponseCategory.SKIP_REQUEST),
        # Booking cancellations
        ("I don't want to continue with the booking.", "email", BookingResponseCategory.BOOKING_CANCELLATION),
        ("Cancel the booking.", "phone", BookingResponseCategory.BOOKING_CANCELLATION),
        ("Stop the appointment workflow.", "name", BookingResponseCategory.BOOKING_CANCELLATION),
        # Provided details
        ("user@example.com", "email", BookingResponseCategory.PROVIDED_DETAIL),
        ("+1 555 123 4567", "phone", BookingResponseCategory.PROVIDED_DETAIL),
        ("Acme Technologies", "company_name", BookingResponseCategory.PROVIDED_DETAIL),
        # Unrelated / Ambiguous
        ("Actually, I've changed my mind. Send me the assessment link.", "email", BookingResponseCategory.UNRELATED_OR_AMBIGUOUS),
        ("What is SMAF?", "email", BookingResponseCategory.UNRELATED_OR_AMBIGUOUS),
    ],
)
def test_classify_booking_response_semantic_variations(message, field, expected):
    booking = _make_booking()
    actual = AppointmentBookingService.classify_booking_response(
        message, current_field=field, booking=booking
    )
    assert actual == expected


# =====================================================================
# 2. Service-Level Refusal & State Transition Tests
# =====================================================================

@pytest.mark.asyncio
async def test_privacy_refusal_at_email_prompt_handled_on_first_attempt():
    """When Ivan asks for email, natural refusal cancels on first attempt with fallback email."""
    booking = _make_booking()
    booking.name = "Hemant Kumar Sah"
    booking.email = None

    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session.get.return_value = None
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "I don't want to share about my personal details"
    )

    # Deterministic fallback contact
    assert AppointmentBookingService.NAV_DIRECT_EMAIL in reply
    assert "nav.thethi@navthethi.com" in reply
    # Must acknowledge user decision respectfully without pressure
    assert "comfortable providing" in reply or "understand" in reply
    # Correct state transitions
    assert metadata["state"] == "cancelled_privacy_refusal"
    assert booking.state == BookingState.CANCELLED.value
    assert booking.status == BookingStatus.CANCELLED.value


@pytest.mark.asyncio
async def test_privacy_refusal_at_phone_prompt():
    """Refusal when asked for phone number transitions to cancelled on first attempt."""
    booking = _make_booking()
    booking.email = "hemant@example.com"
    booking.phone = None

    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session.get.return_value = None
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "I'm not comfortable providing that."
    )

    assert AppointmentBookingService.NAV_DIRECT_EMAIL in reply
    assert metadata["state"] == "cancelled_privacy_refusal"
    assert booking.state == BookingState.CANCELLED.value
    assert booking.status == BookingStatus.CANCELLED.value


@pytest.mark.asyncio
async def test_repeated_privacy_refusal_does_not_loop():
    """Sending refusal twice in succession does not reopen booking or loop field collection."""
    session = AsyncMock()
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())
    cid = uuid.uuid4()

    # First turn: Active booking exists
    booking = _make_booking()
    booking.conversation_id = cid
    session.execute.return_value = _db_result(booking=booking)
    session.get.return_value = None

    reply1, meta1 = await service.handle_chat_turn(
        cid,
        None,
        "I don't want to share about my personal details"
    )
    assert meta1["state"] == "cancelled_privacy_refusal"
    assert booking.status == BookingStatus.CANCELLED.value

    # Second turn: Booking is now None (cancelled in prior turn)
    session.execute.return_value = _db_result(booking=None)

    reply2, meta2 = await service.handle_chat_turn(
        cid,
        None,
        "I don't want to share about my personal details"
    )

    # Must provide courteous refusal response with fallback email without reviving detail collection
    assert AppointmentBookingService.NAV_DIRECT_EMAIL in reply2
    assert meta2["state"] == "cancelled_privacy_refusal"
    assert "What email address" not in reply2
    assert "May I have your" not in reply2


@pytest.mark.asyncio
async def test_clarification_request_explains_and_prompts_gently():
    """Asking why a phone number is needed returns explanation without terminating booking."""
    booking = _make_booking()
    booking.email = "hemant@example.com"
    booking.phone = None

    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session.get.return_value = None
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "Why do you need my phone number?"
    )

    assert "reach you directly" in reply or "need" in reply
    assert metadata["state"] == "collecting_details"
    assert booking.state == BookingState.COLLECTING_DETAILS.value
    assert booking.status == BookingStatus.PENDING.value


@pytest.mark.asyncio
async def test_skip_request_explains_requirement_with_fallback_contact():
    """Asking to skip a required field explains policy and provides Nav's direct email."""
    booking = _make_booking()
    booking.email = None

    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session.get.return_value = None
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "Can we skip this?"
    )

    assert AppointmentBookingService.NAV_DIRECT_EMAIL in reply
    assert "required" in reply.lower()
    assert metadata["state"] == "booking_requirement_explained"
    assert booking.state == BookingState.COLLECTING_DETAILS.value


@pytest.mark.asyncio
async def test_explicit_abandon_booking_cancels_workflow():
    """User saying 'I don't want to continue with the booking' cancels the booking flow."""
    booking = _make_booking()

    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session.get.return_value = None
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "I don't want to continue with the booking."
    )

    assert "cancelled this appointment request" in reply.lower()
    assert metadata["state"] == "cancelled"
    assert booking.status == BookingStatus.CANCELLED.value
    assert booking.state == BookingState.CANCELLED.value


# =====================================================================
# 3. Orchestration-Level Tests (Non-Streaming & Streaming Parity)
# =====================================================================

@pytest.mark.asyncio
async def test_orchestrator_non_streaming_privacy_refusal_handled_first_attempt(db_session):
    """End-to-end non-streaming: user begins booking, then declines details at email turn."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: User requests booking
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book me an appointment with Nav to discuss AI automation.",
        session_id=guest_session.session_id
    ))
    cid = uuid.UUID(res1.conversation_id)

    # Verify active pending booking created
    b_res = await db_session.execute(
        select(AppointmentModel).where(AppointmentModel.conversation_id == cid)
    )
    booking = b_res.scalars().first()
    assert booking is not None
    assert booking.status == BookingStatus.PENDING.value

    # Turn 2: User provides name
    res2 = await orchestrator.answer(QARequest(
        question="My name is Hemant Kumar Sah",
        session_id=guest_session.session_id,
        conversation_id=str(cid)
    ))
    assert "email" in res2.answer.lower()

    # Turn 3: User refuses personal details using natural language variation
    res3 = await orchestrator.answer(QARequest(
        question="I don't want to share about my personal details",
        session_id=guest_session.session_id,
        conversation_id=str(cid)
    ))

    # Handled on the FIRST attempt!
    assert "What email address" not in res3.answer
    assert "nav.thethi@navthethi.com" in res3.answer
    # Must not be stuck in collecting_details
    booking_meta = res3.metadata.get("appointment_booking", {})
    assert booking_meta.get("state") == "cancelled_privacy_refusal"

    # Verify DB state is cancelled
    await db_session.refresh(booking)
    assert booking.status == BookingStatus.CANCELLED.value
    assert booking.state == BookingState.CANCELLED.value


@pytest.mark.asyncio
async def test_orchestrator_streaming_privacy_refusal_parity(db_session):
    """End-to-end streaming: parity with non-streaming refusal handling."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Start booking
    res1 = await orchestrator.answer(QARequest(
        question="Please book a call with Nav regarding AI strategy.",
        session_id=guest_session.session_id
    ))
    cid = uuid.UUID(res1.conversation_id)

    # Turn 2: Provide name
    res2 = await orchestrator.answer(QARequest(
        question="Hemant Kumar Sah",
        session_id=guest_session.session_id,
        conversation_id=str(cid)
    ))

    # Turn 3: Privacy refusal in streaming mode
    events = []
    async for chunk in orchestrator.answer_stream(QARequest(
        question="I'd rather not give you my email.",
        session_id=guest_session.session_id,
        conversation_id=str(cid)
    )):
        events.append(chunk)

    done_event = [e for e in events if e.get("type") == "done"][0]
    answer = done_event["answer"]
    meta = done_event["metadata"]["appointment_booking"]

    assert "nav.thethi@navthethi.com" in answer
    assert meta["state"] == "cancelled_privacy_refusal"

    b_res = await db_session.execute(
        select(AppointmentModel).where(AppointmentModel.conversation_id == cid)
    )
    booking = b_res.scalars().first()
    assert booking.status == BookingStatus.CANCELLED.value


@pytest.mark.asyncio
async def test_assessment_link_not_mistaken_for_booking_or_refusal(db_session):
    """Assessment link request ('Send me the assessment link') is never treated as booking refusal or cancellation."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        mock_gen.return_value = MagicMock(
            response="Here is the Strategic Maturity Assessment framework: https://nav.ac/dma7t",
            model="google/gemini-2.5-flash-lite",
            total_tokens=40
        )
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        res = await orchestrator.answer(QARequest(
            question="Actually, I've changed my mind. Send me the assessment link.",
            session_id=guest_session.session_id
        ))

        assert res.status == QAStatus.SUCCESS
        assert "nav.ac/dma7t" in res.answer
        # Must not claim booking cancellation
        assert "no active appointment" not in res.answer.lower()
        assert "cancelled the appointment" not in res.answer.lower()
