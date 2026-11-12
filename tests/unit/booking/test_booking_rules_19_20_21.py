"""Tests covering Appointment Booking Rules 19, 20, and 21.

Rule 19: Inactivity Timer (90s) -> 3 slots:
  - 1 slot within next 5 business days (30 min duration).
  - 2 slots after 15 days (45 min duration each, <= 3 business days apart).
Rule 20: Responsive User (within 90s) -> 4 slots:
  - All after 15 days, 45 min duration each, 1 per day across 4 distinct days.
Rule 21: Post-slot selection verification:
  - Email verification is triggered AFTER slot selection.
  - Returns exact Rule 21 prompt with spam note and phone call preference inquiry.
  - Supports verification via magic link or 6-digit OTP in chat.
  - Phone OTP is excluded; attendee call preference is recorded in Google Calendar description.
  - Dynamic event duration (30m vs 45m) is respected in Calendar event payload.
"""

from datetime import date, datetime, time, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4
from zoneinfo import ZoneInfo
import pytest

from app.booking.calendar import CalendarError
from app.booking.email_otp import EmailOTPService, _hash_otp
from app.booking.schemas import (
    AppointmentAvailability,
    AppointmentSlot,
    BookingState,
    BookingStatus,
)
from app.booking.service import (
    AppointmentBookingService,
    InvalidBookingRequest,
    SlotUnavailable,
)
from app.conversation.guest_sessions import hash_session_token
from app.db.models import (
    AppointmentModel,
    ConversationModel,
    EmailOTPVerificationModel,
    GuestSessionModel,
)


class FakeCalendar:
    def __init__(self, timezone_name="Asia/Kolkata", busy_periods=None):
        self.timezone_name = timezone_name
        self.busy_periods = busy_periods or []
        self.events = {}

    def get_timezone(self):
        return self.timezone_name

    def get_busy_periods(self, start, end):
        return self.busy_periods

    def create_event(self, event):
        self.events[event["id"]] = {
            "id": event["id"],
            "summary": event.get("summary", ""),
            "description": event.get("description", ""),
            "start": event.get("start", {}),
            "end": event.get("end", {}),
        }
        return {"id": event["id"]}

    def get_event(self, event_id):
        if event_id not in self.events:
            from app.booking.calendar import CalendarEventNotFound
            raise CalendarEventNotFound()
        return self.events[event_id]

    def update_event(self, event_id, event):
        self.events[event_id] = event
        return event

    def delete_event(self, event_id):
        self.events.pop(event_id, None)


def _booking(state=BookingState.SLOTS_SHOWN.value, status=BookingStatus.PENDING.value):
    return AppointmentModel(
        id=uuid4(),
        conversation_id=uuid4(),
        status=status,
        state=state,
        name="Alex Mercer",
        email="alex@mercer.com",
        phone="+14155551234",
        company_name="Mercer Labs",
        issue="Autonomous AI Agents",
    )


def _configure_session(session, booking, *, session_id="test-sess", email_verified=False, conv_metadata=None):
    verification = EmailOTPVerificationModel(
        id=uuid4(),
        booking_id=booking.id,
        session_hash=hash_session_token(session_id),
        email=(booking.email or "").lower(),
        otp_hash=_hash_otp("123456", "aabbccddeeff00112233445566778899"),
        otp_salt="aabbccddeeff00112233445566778899",
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=15),
        attempts=0,
        verified_at=datetime.now(timezone.utc) if email_verified else None,
    )
    meta = dict(conv_metadata or {})
    conv_instance = SimpleNamespace(
        id=booking.conversation_id,
        session_id=session_id,
        owner_session_hash=hash_session_token(session_id),
        conv_metadata=meta,
    )

    def execute(statement, *_args, **_kwargs):
        entity = statement.column_descriptions[0].get("entity")
        result = MagicMock()
        if entity is AppointmentModel:
            result.scalar_one_or_none.return_value = booking
            result.scalars.return_value.first.return_value = booking
        elif entity is EmailOTPVerificationModel:
            val = verification if email_verified else None
            result.scalar_one_or_none.return_value = val
            result.scalars.return_value.first.return_value = val
        else:
            result.scalar_one_or_none.return_value = None
            result.scalars.return_value.all.return_value = []
        return result

    def get(model, _key):
        if model is ConversationModel:
            return conv_instance
        if model is GuestSessionModel:
            return SimpleNamespace(
                token_hash=hash_session_token(session_id),
                expires_at=datetime.now(timezone.utc) + timedelta(days=1),
            )
        return None

    session.execute.side_effect = execute
    session.get.side_effect = get
    session.add = MagicMock()
    return verification, conv_instance


# ---------------------------------------------------------------------------
# Rule 19: Inactivity Timer (90s) Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rule_19_inactivity_slots_structure():
    """Rule 19: 3 slots total: 1 slot in next 5 biz days (30 min) + 2 slots after 15 days (45 min each, <= 3 biz days apart)."""
    booking = _booking()
    session = AsyncMock()
    _configure_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    availability = await service.get_availability(
        booking.id, booking.conversation_id, variant="inactivity"
    )

    assert len(availability.slots) == 3

    # Slot 1: next 5 business days, 30 min duration
    slot1 = availability.slots[0]
    zone = ZoneInfo(availability.timezone)
    now = datetime.now(zone)
    slot1_dur = (slot1.end - slot1.start).total_seconds() / 60
    assert slot1_dur == 30
    assert slot1.start.date() <= service._add_business_days(now.date(), 5)

    # Slots 2 & 3: after 15 days, 45 min duration each
    slot2 = availability.slots[1]
    slot3 = availability.slots[2]
    slot2_dur = (slot2.end - slot2.start).total_seconds() / 60
    slot3_dur = (slot3.end - slot3.start).total_seconds() / 60
    assert slot2_dur == 45
    assert slot3_dur == 45

    min_date = now.date() + timedelta(days=15)
    assert slot2.start.date() >= min_date
    assert slot3.start.date() >= min_date

    # Distance between slot2 and slot3 <= 3 business days
    biz_diff = service._business_day_difference(slot2.start.date(), slot3.start.date())
    assert biz_diff <= 3


@pytest.mark.asyncio
async def test_rule_19_inactivity_timeout_chat_trigger():
    """Triggering __booking_inactivity_timeout__ delivers 3 inactivity slots to the user."""
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    session = AsyncMock()
    _configure_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "__booking_inactivity_timeout__",
    )

    assert metadata["state"] == "slots_shown"
    assert metadata.get("variant") == "inactivity"
    assert len(metadata.get("slots", [])) == 3
    assert "(30 min)" in reply
    assert "(45 min)" in reply
    assert "here are 3 available times on nav's calendar" in reply.lower()
    assert "Please select the time that works best for you." in reply


# ---------------------------------------------------------------------------
# Rule 20: Responsive User (within 90s) Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rule_20_responsive_slots_structure():
    """Rule 20: 4 slots total: all after 15 days, 45 min each, 1 per day across 4 distinct days."""
    booking = _booking()
    session = AsyncMock()
    _configure_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    availability = await service.get_availability(
        booking.id, booking.conversation_id, variant="responsive"
    )

    assert len(availability.slots) == 4

    zone = ZoneInfo(availability.timezone)
    min_date = datetime.now(zone).date() + timedelta(days=15)

    slot_dates = []
    for slot in availability.slots:
        dur = (slot.end - slot.start).total_seconds() / 60
        assert dur == 45
        assert slot.start.date() >= min_date
        slot_dates.append(slot.start.date())

    # Strictly 1 slot per day across 4 distinct days
    assert len(set(slot_dates)) == 4


@pytest.mark.asyncio
async def test_rule_20_responsive_flow_shows_4_slots():
    """When user completes details responsively, bot presents 4 responsive 45m slots."""
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.phone = None  # only phone missing
    session = AsyncMock()
    _configure_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "+14155551234",
    )

    assert metadata["state"] == "slots_shown"
    assert metadata.get("variant") == "responsive"
    assert len(metadata.get("slots", [])) == 4
    assert "(45 min)" in reply
    assert "Here are 4 available times on Nav's calendar (45 min each, one per day):" in reply


# ---------------------------------------------------------------------------
# Rule 21: Post-Slot Selection Verification & Messaging Shift Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rule_21_slot_selection_prompts_exact_message_and_dispatches_email():
    """Upon selecting a slot, bot saves slot, sends OTP/magic link, and renders the exact Rule 21 copy."""
    booking = _booking(state=BookingState.SLOTS_SHOWN.value)
    zone = ZoneInfo("Asia/Kolkata")
    slot_date = datetime.now(zone).date() + timedelta(days=16)
    while slot_date.weekday() >= 5:
        slot_date += timedelta(days=1)
    slot1_start = datetime.combine(slot_date, time(10, 0), tzinfo=zone)
    slot1_end = slot1_start + timedelta(minutes=45)

    session = AsyncMock()
    _configure_session(session, booking, email_verified=False)
    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)

    slot_obj = AppointmentSlot(start=slot1_start, end=slot1_end)
    avail = AppointmentAvailability(
        booking_id=booking.id,
        slots=[slot_obj],
        timezone="Asia/Kolkata",
    )
    service.get_availability = AsyncMock(return_value=avail)

    with patch.object(EmailOTPService, "send_for_appointment", new_callable=AsyncMock) as mock_send:
        reply, metadata = await service.handle_chat_turn(
            booking.conversation_id,
            None,
            "1",
        )

        mock_send.assert_awaited_once()

    # Rule 21 exact prompt verification
    assert "provider accepted a verification email request" in reply
    assert "delivery is not confirmed" in reply
    assert "Note: Do also check your spam folder just in case, and mark it not-spam for seamless future." in reply

    assert metadata["state"] == "awaiting_verification_and_call_pref"
    assert booking.start_time == slot1_start
    assert booking.end_time == slot1_end


@pytest.mark.asyncio
async def test_rule_21_phone_call_preference_yes_recorded_without_phone_otp():
    """Replying 'Yes' records wants_phone_call=True in conversation metadata and does NOT trigger phone OTP."""
    booking = _booking(state=BookingState.EMAIL_VERIFICATION_PENDING.value)
    zone = ZoneInfo("Asia/Kolkata")
    booking.start_time = datetime.now(zone) + timedelta(days=16)
    booking.end_time = booking.start_time + timedelta(minutes=45)
    booking.timezone = "Asia/Kolkata"

    session = AsyncMock()
    _, conv = _configure_session(session, booking, email_verified=False)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "Yes, I would like a phone call",
    )

    assert conv.conv_metadata.get("wants_phone_call") is True
    assert "Thank you, I've noted your preference!" in reply
    assert "Please enter the 6-digit verification code" in reply
    assert metadata["state"] == "awaiting_email_verification"


@pytest.mark.asyncio
async def test_rule_21_phone_call_preference_no_recorded():
    """Replying 'No' records wants_phone_call=False in conversation metadata."""
    booking = _booking(state=BookingState.EMAIL_VERIFICATION_PENDING.value)
    zone = ZoneInfo("Asia/Kolkata")
    booking.start_time = datetime.now(zone) + timedelta(days=16)
    booking.end_time = booking.start_time + timedelta(minutes=45)
    booking.timezone = "Asia/Kolkata"

    session = AsyncMock()
    _, conv = _configure_session(session, booking, email_verified=False)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "No, email is fine",
    )

    assert conv.conv_metadata.get("wants_phone_call") is False
    assert "Thank you, I've noted your preference!" in reply
    assert metadata["state"] == "awaiting_email_verification"


@pytest.mark.asyncio
async def test_rule_21_chat_otp_verification_finalizes_booking():
    """Providing the 6-digit OTP in chat verifies email and finalizes the appointment."""
    booking = _booking(state=BookingState.EMAIL_VERIFICATION_PENDING.value)
    zone = ZoneInfo("Asia/Kolkata")
    slot_date = datetime.now(zone).date() + timedelta(days=16)
    while slot_date.weekday() >= 5:
        slot_date += timedelta(days=1)
    booking.start_time = datetime.combine(slot_date, time(10, 0), tzinfo=zone)
    booking.end_time = booking.start_time + timedelta(minutes=45)
    booking.timezone = "Asia/Kolkata"

    session = AsyncMock()
    verification, _ = _configure_session(session, booking, email_verified=False)
    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)

    # Provide availability containing the booking slot so book_selected_slot finds it
    slot_obj = AppointmentSlot(start=booking.start_time, end=booking.end_time)
    avail = AppointmentAvailability(
        booking_id=booking.id,
        slots=[slot_obj],
        timezone="Asia/Kolkata",
    )
    service.get_availability = AsyncMock(return_value=avail)

    # When verify_for_appointment is called, mark email verified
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

    # Rule 22: When OTP is sent, bot confirms email verification and immediately finalizes the appointment
    assert metadata["state"] == "booked"
    assert "Great! I've booked your appointment" in reply
    assert "Would you also like to receive a phone call from Nav?" not in reply
    assert booking.status == BookingStatus.CONFIRMED.value
    assert booking.state == BookingState.BOOKED.value


@pytest.mark.asyncio
async def test_rule_21_calendar_payload_call_preference_and_duration():
    """Event description includes attendee phone preference, and dynamic duration matches slot."""
    booking = _booking()
    zone = ZoneInfo("Asia/Kolkata")
    slot_date = datetime.now(zone).date() + timedelta(days=2)
    booking.start_time = datetime.combine(slot_date, time(14, 0), tzinfo=zone)
    # 30-minute slot
    booking.end_time = booking.start_time + timedelta(minutes=30)
    booking.timezone = "Asia/Kolkata"
    booking.issue = "Podcast Guest Appearance"

    session = AsyncMock()
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    payload_yes = service._event_payload(booking, "event-123", wants_phone_call=True)
    assert "Phone Call Requested: Yes" in payload_yes["description"]
    assert payload_yes["location"] == booking.phone
    assert payload_yes["organizer"]["email"] == "ivan@tnt4.us"
    assert payload_yes["organizer"]["displayName"] == "Ivan - Nav's Digi-twin"
    assert payload_yes["summary"] == "Podcast Guest Appearance"
    assert payload_yes["start"]["dateTime"] == booking.start_time.isoformat()
    assert payload_yes["end"]["dateTime"] == booking.end_time.isoformat()

    payload_no = service._event_payload(booking, "event-456", wants_phone_call=False)
    assert "Phone Call Requested: No" in payload_no["description"]
    assert payload_no["location"] == "Google Meet"

    # 45-minute slot
    booking.end_time = booking.start_time + timedelta(minutes=45)
    payload_45 = service._event_payload(booking, "event-789", wants_phone_call=None)
    assert "Phone Call Requested: Not specified" in payload_45["description"]
    assert payload_45["location"] == "Google Meet"
    assert payload_45["end"]["dateTime"] == booking.end_time.isoformat()


@pytest.mark.asyncio
async def test_rule_19_inactivity_slot_then_details_dispatches_otp_only_after_selection(monkeypatch):
    """Deferred intake preserves early slot selection and waits until details are complete to send OTP."""
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.name = None
    booking.email = None
    booking.company_name = None
    booking.phone = None
    booking.issue = "Enterprise AI roadmap"

    session = AsyncMock()
    _configure_session(session, booking, email_verified=False)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())
    mock_send = AsyncMock()
    monkeypatch.setattr(EmailOTPService, "send_for_appointment", mock_send)

    # Step 1: User times out, inactivity slots shown
    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id, None, "__booking_inactivity_timeout__"
    )
    assert metadata["state"] == "slots_shown"
    assert metadata.get("variant") == "inactivity"
    mock_send.assert_not_awaited()

    # Step 2: User selects slot 2 ("2")
    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id, None, "2"
    )
    assert metadata["state"] == "collecting_details"
    assert booking.start_time is not None
    assert "reserved" in reply.lower()
    assert "name" in reply.lower()
    mock_send.assert_not_awaited()

    # The existing timer must not replace the slot the user selected.
    timeout_reply = await service.handle_chat_turn(
        booking.conversation_id, None, "__booking_inactivity_timeout__"
    )
    assert timeout_reply is None
    assert booking.start_time is not None
    mock_send.assert_not_awaited()

    # Step 3: User provides all missing details
    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "My name is Bruce Wayne, email: bruce@waynecorp.com, from Wayne Enterprises, phone: +14155551234",
    )
    mock_send.assert_awaited_once()

    assert metadata["state"] == "awaiting_verification_and_call_pref"
    assert "provider accepted a verification email request" in reply
    assert "delivery is not confirmed" in reply


@pytest.mark.asyncio
async def test_delimiter_separated_contact_details_extraction():
    """Comma-separated input 'Hemant sah, HSPL, +916294031626' should extract name, company, and phone when asked for name."""
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.name = None
    booking.email = None
    booking.company_name = None
    booking.phone = None
    booking.issue = "AI Integration"

    session = AsyncMock()
    _configure_session(session, booking, email_verified=False)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id, None, "Hemant sah, HSPL, +916294031626"
    )
    assert booking.name == "Hemant sah"
    assert booking.company_name == "HSPL"
    assert booking.phone == "+916294031626"
    assert booking.email is None
    assert "email" in reply.lower()

