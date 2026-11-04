"""Unit tests for booking requirements 22 to 26:
- Rule 22: Correct email & phone preference flow (immediate booking after email verification, no phone question until phone OTP is ready).
- Rule 23: Correct calendar organizer (Ivan - Nav's Digi-twin <ivan@tnt4.us>).
- Rule 24: Require ISD code (reject bare numbers without '+', no auto-+91).
- Rule 25: Correct meeting reason (Podcast Guest Appearance).
- Rule 26: Use Pacific Time (America/Los_Angeles) for all displayed slots and calendar event alignment.
"""

import uuid
from datetime import date, datetime, time, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from types import SimpleNamespace

from app.conversation.guest_sessions import hash_session_token
from app.booking.calendar import GoogleCalendarProvider
from app.booking.email_otp import EmailOTPService
from app.booking.schemas import (
    AppointmentAvailability,
    AppointmentSlot,
    BookingState,
    BookingStatus,
)
from app.booking.service import (
    AppointmentBookingService,
    InvalidBookingRequest,
)
from app.core.config import Settings
from app.db.models import (
    AppointmentModel,
    ConversationModel,
    EmailOTPVerificationModel,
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
        return event

    def get_event(self, event_id):
        return self.events[event_id]


def _booking(
    state=BookingState.BOOKING_REQUESTED.value,
    status=BookingStatus.PENDING.value,
    issue="Podcast Guest Appearance",
) -> AppointmentModel:
    return AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=uuid.uuid4(),
        contact_id="cnt_test123",
        name="Sarah Connor",
        email="sarah@example.com",
        phone="+14155552671",
        company_name="Cyberdyne",
        issue=issue,
        timezone="America/Los_Angeles",
        state=state,
        status=status,
    )


def _configure_session(session: AsyncMock, booking: AppointmentModel, email_verified=False):
    session_id = "test_session_id_hash"
    session_hash = hash_session_token(session_id)
    verification = EmailOTPVerificationModel(
        id=uuid.uuid4(),
        booking_id=booking.id,
        session_hash=session_hash,
        email=booking.email,
        otp_hash="dummy_hash",
        otp_salt="dummy_salt",
        attempts=0,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        verified_at=datetime.now(timezone.utc) if email_verified else None,
        created_at=datetime.now(timezone.utc),
    )
    conv = ConversationModel(
        id=booking.conversation_id,
        session_id=session_id,
        owner_session_hash=session_hash,
        conv_metadata={},
    )
    guest_session = SimpleNamespace(
        session_hash=session_hash,
        expires_at=datetime.now(timezone.utc) + timedelta(days=1),
    )

    def execute(statement, *_args, **_kwargs):
        entity = statement.column_descriptions[0].get("entity") if statement.column_descriptions else None
        result = MagicMock()
        if entity is AppointmentModel:
            result.scalar_one_or_none.return_value = booking
            result.scalars.return_value.first.return_value = booking
        elif entity is EmailOTPVerificationModel:
            v_ret = verification if email_verified else None
            result.scalar_one_or_none.return_value = v_ret
            result.scalars.return_value.first.return_value = v_ret
        else:
            result.scalar_one_or_none.return_value = booking
            result.scalars.return_value.first.return_value = booking
            result.scalars.return_value.all.return_value = []
        return result

    session.execute.side_effect = execute
    session.get.side_effect = lambda model, _id: (
        booking if model is AppointmentModel else conv if model is ConversationModel else guest_session
    )
    return verification, conv


# ---------------------------------------------------------------------------
# Rule 22: Email & Phone Preference Flow
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rule_22_email_verification_immediately_books_slot_without_phone_question():
    """Rule 22: When email OTP is verified for a pre-selected slot, bot immediately finalizes

    booking via Google Meet and NEVER asks 'Would you also like to receive a phone call from Nav?'.
    """
    booking = _booking(state=BookingState.EMAIL_VERIFICATION_PENDING.value)
    zone = ZoneInfo("America/Los_Angeles")
    slot_date = datetime.now(zone).date() + timedelta(days=5)
    while slot_date.weekday() >= 5:
        slot_date += timedelta(days=1)
    booking.start_time = datetime.combine(slot_date, time(10, 0), tzinfo=zone)
    booking.end_time = booking.start_time + timedelta(minutes=45)
    booking.timezone = "America/Los_Angeles"

    session = AsyncMock()
    verification, conv = _configure_session(session, booking, email_verified=False)
    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)

    slot_obj = AppointmentSlot(start=booking.start_time, end=booking.end_time)
    avail = AppointmentAvailability(
        booking_id=booking.id,
        slots=[slot_obj],
        timezone="America/Los_Angeles",
    )
    service.get_availability = AsyncMock(return_value=avail)

    async def mock_verify(*args, **kwargs):
        verification.verified_at = datetime.now(timezone.utc)
        service._email_is_verified = AsyncMock(return_value=True)

        def execute(statement, *_args, **_kwargs):
            entity = statement.column_descriptions[0].get("entity")
            result = MagicMock()
            if entity is AppointmentModel:
                result.scalar_one_or_none.return_value = booking
                result.scalars.return_value.first.return_value = booking
            elif entity is EmailOTPVerificationModel:
                result.scalar_one_or_none.return_value = verification
                result.scalars.return_value.first.return_value = verification
            else:
                result.scalar_one_or_none.return_value = None
                result.scalars.return_value.all.return_value = []
            return result

        session.execute.side_effect = execute

    with patch.object(EmailOTPService, "verify_for_appointment", side_effect=mock_verify):
        reply, metadata = await service.handle_chat_turn(
            booking.conversation_id,
            None,
            "123456",
        )

    # Directly booked
    assert metadata["state"] == "booked"
    assert "Great! I've booked your appointment" in reply
    assert "Would you also like to receive a phone call from Nav?" not in reply
    assert "Would you like a phone call" not in reply
    assert booking.status == BookingStatus.CONFIRMED.value
    assert booking.state == BookingState.BOOKED.value


@pytest.mark.asyncio
async def test_rule_22_continue_after_verification_proceeds_directly_without_phone_question():
    """Rule 22: continue_after_verification finalizes appointment directly without asking phone question."""
    booking = _booking(state=BookingState.EMAIL_VERIFICATION_PENDING.value)
    zone = ZoneInfo("America/Los_Angeles")
    slot_date = datetime.now(zone).date() + timedelta(days=5)
    while slot_date.weekday() >= 5:
        slot_date += timedelta(days=1)
    booking.start_time = datetime.combine(slot_date, time(11, 0), tzinfo=zone)
    booking.end_time = booking.start_time + timedelta(minutes=45)
    booking.timezone = "America/Los_Angeles"

    session = AsyncMock()
    _configure_session(session, booking, email_verified=True)
    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)

    slot_obj = AppointmentSlot(start=booking.start_time, end=booking.end_time)
    avail = AppointmentAvailability(
        booking_id=booking.id,
        slots=[slot_obj],
        timezone="America/Los_Angeles",
    )
    service.get_availability = AsyncMock(return_value=avail)
    service._email_is_verified = AsyncMock(return_value=True)

    reply, metadata = await service.continue_after_verification(booking.id, booking.conversation_id)

    assert metadata["state"] == "booked"
    assert "Great! I've booked your appointment" in reply
    assert "Would you also like to receive a phone call from Nav?" not in reply
    assert booking.status == BookingStatus.CONFIRMED.value


def test_rule_22_intended_phone_callback_prompt_constant_defined():
    """Rule 22: Verify the intended phone callback prompt constant is defined for future use."""
    assert (
        AppointmentBookingService.PHONE_CALLBACK_PREFERENCE_PROMPT
        == "The meeting will take place over Google Meet, but if you'd prefer to receive a phone call from Nav, "
        "I can set it up that way too. Please let me know if a callback works for you."
    )


# ---------------------------------------------------------------------------
# Rule 23: Calendar Organizer Configuration
# ---------------------------------------------------------------------------

def test_rule_23_calendar_organizer_in_event_payload():
    """Rule 23: The event payload organizer must be 'Ivan - Nav's Digi-twin' with email 'ivan@tnt4.us'."""
    booking = _booking()
    booking.start_time = datetime(2026, 11, 10, 10, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
    booking.end_time = booking.start_time + timedelta(minutes=45)
    booking.timezone = "America/Los_Angeles"

    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    payload = service._event_payload(booking, "evt-001")

    assert payload["organizer"]["email"] == "ivan@tnt4.us"
    assert payload["organizer"]["displayName"] == "Ivan - Nav's Digi-twin"
    assert "Organizer: Ivan - Nav's Digi-twin <ivan@tnt4.us>" in payload["description"]


# ---------------------------------------------------------------------------
# Rule 24: Require ISD / Country Code
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rule_24_rejects_phone_without_isd_code():
    """Rule 24: Rejects phone numbers lacking an ISD code with a leading '+' and does not assume +91."""
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()
    booking.phone = None

    # Bare Indian 10-digit number without +
    with pytest.raises(InvalidBookingRequest, match="country/ISD code"):
        await service._collect_details(booking, "9876543210", asked_field="phone")

    # Bare US 10-digit number without +
    with pytest.raises(InvalidBookingRequest, match="country/ISD code"):
        await service._collect_details(booking, "4155552671", asked_field="phone")


@pytest.mark.asyncio
async def test_rule_24_accepts_valid_phone_with_isd_code():
    """Rule 24: Accepts numbers with valid country code and normalizes them."""
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())

    booking_us = _booking()
    booking_us.phone = None
    await service._collect_details(booking_us, "+1 415 555 2671", asked_field="phone")
    assert booking_us.phone == "+14155552671"

    booking_uk = _booking()
    booking_uk.phone = None
    await service._collect_details(booking_uk, "+44 20 7946 0958", asked_field="phone")
    assert booking_uk.phone == "+442079460958"

    booking_in = _booking()
    booking_in.phone = None
    await service._collect_details(booking_in, "+91 98765 43210", asked_field="phone")
    assert booking_in.phone == "+919876543210"


def test_rule_24_field_question_explicitly_requests_country_code():
    """Rule 24: Prompt question explicitly asks for country/ISD code."""
    question = AppointmentBookingService.FIELD_QUESTIONS["phone"]
    assert "country" in question.lower() or "isd" in question.lower()


# ---------------------------------------------------------------------------
# Rule 25: Correct Meeting Reason
# ---------------------------------------------------------------------------

def test_rule_25_podcast_guest_appearance_normalized():
    """Rule 25: Normalizes podcast guest inquiries to 'Podcast Guest Appearance'."""
    assert (
        AppointmentBookingService.normalize_meeting_reason("be a guest on the podcast")
        == "Podcast Guest Appearance"
    )
    assert (
        AppointmentBookingService.normalize_meeting_reason("Podcast guest appearance")
        == "Podcast Guest Appearance"
    )
    assert (
        AppointmentBookingService.normalize_meeting_reason("appear on Nav's show")
        == "Podcast Guest Appearance"
    )


def test_rule_25_event_payload_meeting_reason_and_summary():
    """Rule 25: Calendar event summary and description Reason are 'Podcast Guest Appearance'."""
    booking = _booking(issue="I want to appear on the podcast")
    booking.start_time = datetime(2026, 11, 10, 10, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
    booking.end_time = booking.start_time + timedelta(minutes=45)
    booking.timezone = "America/Los_Angeles"

    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    payload = service._event_payload(booking, "evt-002")

    assert payload["summary"] == "Podcast Guest Appearance"
    assert "Reason: Podcast Guest Appearance" in payload["description"]


# ---------------------------------------------------------------------------
# Rule 26: Pacific Time for All Displayed Slots
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rule_26_availability_uses_pacific_time():
    """Rule 26: Availability uses America/Los_Angeles and slots fall within Pacific workday."""
    booking = _booking()
    session = AsyncMock()
    _configure_session(session, booking, email_verified=True)

    # Even if Google Calendar account is in India (Asia/Kolkata), Nav's operating timezone is Pacific
    calendar = FakeCalendar(timezone_name="Asia/Kolkata")
    config = Settings(_env_file=None, APPOINTMENT_DEFAULT_TIMEZONE="America/Los_Angeles")
    service = AppointmentBookingService(session, calendar_provider=calendar, config=config)

    target_date = datetime.now(ZoneInfo("America/Los_Angeles")).date() + timedelta(days=2)
    while target_date.weekday() >= 5:
        target_date += timedelta(days=1)

    availability = await service.get_availability(booking.id, booking.conversation_id, requested_date=target_date)

    assert availability.timezone == "America/Los_Angeles"
    assert len(availability.slots) > 0
    # Every slot must fall in Pacific workday (9 AM - 5 PM PT)
    for slot in availability.slots:
        local_slot = slot.start.astimezone(ZoneInfo("America/Los_Angeles"))
        assert local_slot.hour >= 9
        assert local_slot.hour < 17


def test_rule_26_format_slots_displays_pacific_time_indicator():
    """Rule 26: _format_slots displays 'PT' for Pacific slots."""
    zone = ZoneInfo("America/Los_Angeles")
    target_date = date(2026, 11, 10)
    slot1 = AppointmentSlot(
        start=datetime.combine(target_date, time(10, 0), tzinfo=zone),
        end=datetime.combine(target_date, time(10, 45), tzinfo=zone),
    )
    slot2 = AppointmentSlot(
        start=datetime.combine(target_date, time(14, 0), tzinfo=zone),
        end=datetime.combine(target_date, time(14, 45), tzinfo=zone),
    )

    avail = AppointmentAvailability(
        booking_id=uuid.uuid4(),
        timezone="America/Los_Angeles",
        slots=[slot1, slot2],
    )

    formatted = AppointmentBookingService._format_slots(avail)
    assert "10:00 AM PT (45 min)" in formatted
    assert "02:00 PM PT (45 min)" in formatted
