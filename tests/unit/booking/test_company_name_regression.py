"""Regression tests for company name extraction and independence in appointment booking.

Verifies:
1. Meeting reason provided, company name missing.
2. Company name provided separately.
3. User asks for company name before providing it.
4. User asks for company name after providing it.
5. User provides company name after OTP initiation.
6. Similar wording in meeting reason and company name.
7. Verify no field overwrites another during booking-state transitions.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4
import pytest

from app.booking.service import (
    AppointmentBookingService,
    InvalidBookingRequest,
)
from app.booking.schemas import BookingState, BookingStatus
from app.conversation.guest_sessions import hash_session_token
from app.db.models import (
    AppointmentModel,
    ConversationModel,
    EmailOTPVerificationModel,
    GuestSessionModel,
)


class FakeCalendar:
    def __init__(self, timezone_name="America/Los_Angeles", busy_periods=None):
        self.timezone_name = timezone_name
        self.busy_periods = busy_periods or []
        self.events = {}

    def get_timezone(self):
        return self.timezone_name

    def get_busy_periods(self, start, end):
        return self.busy_periods

    def create_event(self, event):
        self.events[event["id"]] = event
        return {"id": event["id"]}

    def get_event(self, event_id):
        return self.events.get(event_id, {})

    def list_events(self, start, end):
        return list(self.events.values())


def _new_booking(state=BookingState.BOOKING_REQUESTED.value):
    return AppointmentModel(
        id=uuid4(),
        conversation_id=uuid4(),
        status=BookingStatus.PENDING.value,
        state=state,
        name=None,
        email=None,
        phone=None,
        company_name=None,
        issue=None,
    )


def _configure_booking_session(
    session,
    booking,
    *,
    session_id="test-session",
    email_verified=True,
    conv_metadata=None,
):
    """Return model-appropriate rows, including a matching persisted email proof."""
    verification = EmailOTPVerificationModel(
        id=uuid4(),
        booking_id=booking.id,
        session_hash=hash_session_token(session_id),
        email=(booking.email or "").lower(),
        otp_hash="consumed",
        otp_salt="consumed",
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        attempts=1,
        verified_at=datetime.now(timezone.utc),
    )

    def execute(statement, *_args, **_kwargs):
        entity = statement.column_descriptions[0].get("entity") if statement.column_descriptions else None
        result = MagicMock()
        if entity is AppointmentModel:
            result.scalar_one_or_none.return_value = booking
            result.scalars.return_value.first.return_value = booking
            result.scalars.return_value.all.return_value = [booking]
        elif entity is EmailOTPVerificationModel:
            result.scalar_one_or_none.return_value = verification
        else:
            # Includes UserMemoryModel, ConversationModel; return empty/safe defaults
            result.scalar_one_or_none.return_value = None
            result.scalars.return_value.first.return_value = None
            result.scalars.return_value.all.return_value = []
        return result

    def get(model, _key):
        if model is ConversationModel:
            return SimpleNamespace(
                id=booking.conversation_id,
                session_id=session_id,
                owner_session_hash=hash_session_token(session_id),
                conv_metadata=conv_metadata or {},
                current_topic=None,
            )
        if model is GuestSessionModel:
            return SimpleNamespace(
                token_hash=hash_session_token(session_id),
                expires_at=datetime.now(timezone.utc) + timedelta(days=1),
            )
        if model is AppointmentModel:
            return booking
        return None

    session.execute.side_effect = execute
    session.get.side_effect = get
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    return verification


# ---------------------------------------------------------------------------
# Test 1: Meeting reason provided, company name missing
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_meeting_reason_provided_company_name_missing():
    """Verify that providing meeting reason does NOT populate company_name."""
    session = AsyncMock()
    booking = _new_booking(state=BookingState.COLLECTING_DETAILS.value)
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, meta = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "I am facing problem integrating AI in business operation.",
        force_booking_intent=True,
    )

    assert booking.issue is not None
    assert "integrating AI" in booking.issue or "problem integrating" in booking.issue
    # Company name must NOT be populated with the meeting reason
    assert booking.company_name is None
    assert "company_name" in meta.get("missing_fields", [])


# ---------------------------------------------------------------------------
# Test 2: Company name provided separately
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_company_name_provided_separately():
    """Verify explicit company name is extracted cleanly without polluting issue."""
    session = AsyncMock()
    booking = _new_booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.issue = "optimizing customer support operations"
    booking.name = "Hemant Sah"
    booking.email = "hemant@example.com"
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, meta = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "Acme Corp",
    )

    assert booking.company_name == "Acme Corp"
    assert booking.issue == "optimizing customer support operations"
    assert "phone" in meta.get("missing_fields", [])


# ---------------------------------------------------------------------------
# Test 3: User asks for company name before providing it
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_user_asks_company_name_before_providing_it():
    """When asked 'What is the name of my company?' before providing it, Ivan explains and asks for it."""
    session = AsyncMock()
    booking = _new_booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.issue = "problem integrating AI in business operation"
    booking.name = "Hemant Sah"
    booking.email = "hemant@example.com"
    booking.phone = "+916294031626"
    booking.company_name = None
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, meta = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "What is the name of my company?",
    )

    # Must NOT hallucinate or return the meeting reason
    assert "problem integrating" not in reply.lower()
    assert "haven't provided your company" in reply.lower() or "what is your company" in reply.lower()
    # Must NOT store the question as the company name
    assert booking.company_name is None


# ---------------------------------------------------------------------------
# Test 4: User asks for company name after providing it
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_user_asks_company_name_after_providing_it():
    """When asked 'What is the name of my company?' after providing it, Ivan answers from structured state."""
    session = AsyncMock()
    booking = _new_booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.issue = "problem integrating AI in business operation"
    booking.name = "Hemant Sah"
    booking.email = "hemant@example.com"
    booking.company_name = "TechFlow Solutions"
    booking.phone = "+916294031626"
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, meta = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "What is the name of my company?",
    )

    assert "TechFlow Solutions" in reply
    assert "problem integrating" not in reply.lower()


# ---------------------------------------------------------------------------
# Test 5: Similar wording in meeting reason and company name
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_similar_wording_in_meeting_reason_and_company_name():
    """Legitimate company name that shares words with meeting reason is accepted."""
    session = AsyncMock()
    booking = _new_booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.issue = "Enterprise AI strategy for Acme AI Solutions"
    booking.name = "Jane Doe"
    booking.email = "jane@acmeai.com"
    booking.company_name = None
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    assert AppointmentBookingService.is_valid_company_name(
        "Acme AI Solutions", issue=booking.issue
    )

    reply, meta = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "Acme AI Solutions",
    )

    assert booking.company_name == "Acme AI Solutions"


# ---------------------------------------------------------------------------
# Test 6: Verify no field overwrites another during booking transitions
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_no_field_overwrites_another_during_transitions():
    """Ensure name, email, phone, company, and issue stay strictly separated."""
    session = AsyncMock()
    booking = _new_booking(state=BookingState.COLLECTING_DETAILS.value)
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    # Turn 1: Reason
    await service.handle_chat_turn(
        booking.conversation_id, None,
        "I need help with operational automation in CX",
        force_booking_intent=True,
    )
    assert booking.issue == "operational automation in CX"
    assert booking.name is None
    assert booking.company_name is None

    # Turn 2: Name
    await service.handle_chat_turn(
        booking.conversation_id, None, "Hemant Sah"
    )
    assert booking.name == "Hemant Sah"
    assert booking.issue == "operational automation in CX"
    assert booking.company_name is None

    # Turn 3: Email
    await service.handle_chat_turn(
        booking.conversation_id, None, "hemant@example.com"
    )
    assert booking.email == "hemant@example.com"
    assert booking.name == "Hemant Sah"
    assert booking.issue == "operational automation in CX"
    assert booking.company_name is None

    # Turn 4: Company
    await service.handle_chat_turn(
        booking.conversation_id, None, "Acme Logistics"
    )
    assert booking.company_name == "Acme Logistics"
    assert booking.email == "hemant@example.com"
    assert booking.name == "Hemant Sah"
    assert booking.issue == "operational automation in CX"

    # Turn 5: Phone
    await service.handle_chat_turn(
        booking.conversation_id, None, "+916294031626"
    )
    assert booking.phone == "+916294031626"
    assert booking.company_name == "Acme Logistics"
    assert booking.email == "hemant@example.com"
    assert booking.name == "Hemant Sah"
    assert booking.issue == "operational automation in CX"


# ---------------------------------------------------------------------------
# Test 7: User provides company name after OTP initiation
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_user_provides_company_name_after_otp_initiation():
    """User provides company name while in EMAIL_VERIFICATION_PENDING."""
    session = AsyncMock()
    booking = _new_booking(state=BookingState.EMAIL_VERIFICATION_PENDING.value)
    booking.issue = "AI transformation"
    booking.name = "Hemant Sah"
    booking.email = "hemant@example.com"
    booking.company_name = None
    booking.phone = None
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, meta = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "My company is Acme Global",
    )

    assert booking.company_name == "Acme Global"
    assert booking.issue == "AI transformation"
