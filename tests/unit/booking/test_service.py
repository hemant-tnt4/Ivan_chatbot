from datetime import date, datetime, time, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from app.booking.calendar import CalendarEventNotFound, CalendarNotConfigured
from app.booking.schemas import (
    AppointmentAvailability,
    AppointmentDetails,
    BookingState,
    BookingStatus,
)
from app.booking.service import (
    AppointmentBookingService,
    InvalidBookingRequest,
    SlotUnavailable,
)
from app.booking.email_otp import EmailOTPError
from app.conversation.guest_sessions import hash_session_token
from app.core.config import Settings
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
        assert start.tzinfo is not None
        assert end.tzinfo is not None
        return self.busy_periods

    def create_event(self, event):
        self.events[event["id"]] = event
        return {"id": event["id"]}

    def get_event(self, event_id):
        if event_id not in self.events:
            raise CalendarEventNotFound()
        return self.events[event_id]

    def list_events(self, start, end):
        return [
            event for event in self.events.values()
            if event["start"]["dateTime"] < end.isoformat()
            and event["end"]["dateTime"] > start.isoformat()
        ]

    def update_event(self, event_id, event):
        self.events[event_id] = event
        return event

    def delete_event(self, event_id):
        self.events.pop(event_id, None)


def _booking():
    return AppointmentModel(
        id=uuid4(),
        conversation_id=uuid4(),
        status=BookingStatus.PENDING.value,
        state="SLOTS_SHOWN"
    )


def _db_result(booking=None, conversation=None):
    result = MagicMock()
    result.scalars.return_value.first.return_value = booking
    result.scalar_one_or_none.return_value = conversation or booking
    return result


def _configure_booking_session(
    session, booking, *, email_verified=True, session_id=None, booking_row=None,
    verification_session_id=None,
):
    """Return bookings and a session-bound email verification row by query model."""
    verification = EmailOTPVerificationModel(
        id=uuid4(),
        booking_id=booking.id,
        session_hash=hash_session_token(verification_session_id or session_id or "test-session"),
        email=(booking.email or "").lower(),
        otp_hash="consumed",
        otp_salt="consumed",
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        attempts=1,
        verified_at=datetime.now(timezone.utc),
    )
    selected_booking = booking_row or booking

    def execute(statement, *_args, **_kwargs):
        entity = statement.column_descriptions[0].get("entity")
        result = MagicMock()
        if entity is AppointmentModel:
            result.scalar_one_or_none.return_value = selected_booking
            result.scalars.return_value.first.return_value = selected_booking
        elif entity is EmailOTPVerificationModel:
            params = statement.compile().params
            expected_session_hash = next(
                (value for key, value in params.items() if key.startswith("session_hash")), None
            )
            session_matches = verification.session_hash == expected_session_hash
            result.scalar_one_or_none.return_value = (
                verification.id if email_verified and session_matches else None
            )
        else:
            result.scalar_one_or_none.return_value = None
            result.scalars.return_value.all.return_value = []
        return result

    session.execute.side_effect = execute

    def get(model, _row_id):
        if model is ConversationModel:
            return SimpleNamespace(
                id=booking.conversation_id,
                owner_session_hash=hash_session_token(session_id or "test-session"),
            )
        if model is GuestSessionModel and session_id:
            return SimpleNamespace(
                expires_at=datetime.now(timezone.utc) + timedelta(days=1),
            )
        return None

    session.get.side_effect = get


@pytest.mark.asyncio
async def test_details_extraction_collects_all_required_fields():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(
        booking,
        "I'm John Smith from ABC Corp. My email is john@example.com, "
        "phone +14155552671, and I want to discuss AI strategy with Nav."
    )

    assert booking.name == "John Smith"
    assert booking.email == "john@example.com"
    assert booking.phone == "+14155552671"
    assert booking.company_name == "ABC Corp"
    assert booking.issue == "AI strategy with Nav"
    assert service._missing_fields(booking) == []


@pytest.mark.asyncio
async def test_name_collection_accepts_full_name_phrase_when_asked_for_name():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "My full name is Vijay sharma.")

    assert booking.name == "Vijay sharma"


@pytest.mark.asyncio
async def test_invalid_email_is_rejected():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    with pytest.raises(InvalidBookingRequest, match="email address"):
        await service._collect_details(booking, "not-an-email@", asked_field="email")


@pytest.mark.asyncio
async def test_invalid_phone_is_rejected_when_requested():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()
    booking.name = "John Smith"
    booking.email = "john@example.com"
    booking.company_name = "ABC Corp"
    booking.issue = "AI strategy"

    with pytest.raises(InvalidBookingRequest, match="phone number"):
        await service._collect_details(booking, "123", asked_field="phone")


# Single-field extraction tests
@pytest.mark.asyncio
async def test_name_extraction_single_field_plain_name():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "Vijay Sharma", asked_field="name")

    assert booking.name == "Vijay Sharma"


@pytest.mark.asyncio
async def test_name_extraction_single_field_with_prefix():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "My name is Vijay Sharma")

    assert booking.name == "Vijay Sharma"


@pytest.mark.asyncio
async def test_name_extraction_single_field_full_name():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "My full name is Vijay Sharma")

    assert booking.name == "Vijay Sharma"


@pytest.mark.asyncio
async def test_email_extraction_single_field_plain_email():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "vijay@example.com")

    assert booking.email == "vijay@example.com"


@pytest.mark.asyncio
async def test_email_extraction_single_field_with_prefix():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "My email is vijay@example.com")

    assert booking.email == "vijay@example.com"


@pytest.mark.asyncio
async def test_phone_extraction_single_field_plain_phone():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "+919876543210")

    assert booking.phone == "+919876543210"


@pytest.mark.asyncio
async def test_phone_extraction_single_field_with_prefix():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "My phone number is +919876543210")

    assert booking.phone == "+919876543210"


@pytest.mark.asyncio
async def test_phone_without_isd_code_is_rejected():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()
    booking.phone = None
    with pytest.raises(InvalidBookingRequest, match="country/ISD code"):
        await service._collect_details(booking, "9876543210", asked_field="phone")


@pytest.mark.asyncio
async def test_company_name_extraction_single_field_plain_company():
    """Test the bug fix: plain company name should be extracted."""
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "ABC Technologies", asked_field="company_name")

    assert booking.company_name == "ABC Technologies"


@pytest.mark.asyncio
async def test_company_name_extraction_single_field_with_prefix():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "My company is ABC Technologies")

    assert booking.company_name == "ABC Technologies"


@pytest.mark.asyncio
async def test_company_name_extraction_single_field_work_at():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "I work at ABC Technologies")

    assert booking.company_name == "ABC Technologies"


@pytest.mark.asyncio
async def test_issue_extraction_single_field_plain_issue():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "I want to discuss AI implementation")

    assert booking.issue == "AI implementation"


@pytest.mark.asyncio
async def test_issue_extraction_single_field_with_prefix():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(booking, "My issue is improving our AI strategy")

    assert booking.issue == "improving our AI strategy"


# Multi-field extraction tests
@pytest.mark.asyncio
async def test_multi_field_extraction_name_and_email():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(
        booking,
        "My name is Vijay Sharma and my email is vijay@example.com"
    )

    assert booking.name == "Vijay Sharma"
    assert booking.email == "vijay@example.com"


@pytest.mark.asyncio
async def test_multi_field_extraction_name_company_phone():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(
        booking,
        "My name is Vijay Sharma, I work at ABC Technologies and my phone number is +919876543210"
    )

    assert booking.name == "Vijay Sharma"
    assert booking.company_name == "ABC Technologies"
    assert booking.phone == "+919876543210"


@pytest.mark.asyncio
async def test_multi_field_extraction_name_email_company():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(
        booking,
        "My name is Vijay Sharma, my email is vijay@example.com, and I work at ABC Technologies"
    )

    assert booking.name == "Vijay Sharma"
    assert booking.email == "vijay@example.com"
    assert booking.company_name == "ABC Technologies"


@pytest.mark.asyncio
async def test_multi_field_extraction_all_fields():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()

    await service._collect_details(
        booking,
        "I'm John Smith from ABC Corp. My email is john@example.com, "
        "phone +14155552671, and I want to discuss AI strategy with Nav."
    )

    assert booking.name == "John Smith"
    assert booking.email == "john@example.com"
    assert booking.phone == "+14155552671"
    assert booking.company_name == "ABC Corp"
    assert booking.issue == "AI strategy with Nav"


@pytest.mark.asyncio
async def test_bare_company_is_not_extracted_when_phone_is_the_asked_field():
    """Bare text belongs to the prompted field; explicit company syntax remains field independent."""
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()
    booking.name = "John Smith"
    booking.email = "john@example.com"
    # company_name is missing but not first (phone comes first in REQUIRED_FIELDS)

    await service._collect_details(booking, "ABC Technologies", asked_field="phone")

    assert booking.company_name is None


@pytest.mark.asyncio
async def test_email_extraction_when_not_first_missing_field():
    """Test that email is extracted even when it's not the first missing field."""
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()
    booking.name = "John Smith"
    # email is missing but not first (phone comes first in REQUIRED_FIELDS)

    await service._collect_details(booking, "john@example.com")

    assert booking.email == "john@example.com"


@pytest.mark.asyncio
async def test_phone_extraction_when_not_first_missing_field():
    """Test that phone is extracted even when it's not the first missing field."""
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()
    booking.name = "John Smith"
    booking.email = "john@example.com"
    booking.company_name = "ABC Corp"
    booking.issue = "AI strategy"
    # phone is missing and is the first missing field

    await service._collect_details(booking, "+919876543210")

    assert booking.phone == "+919876543210"


@pytest.mark.asyncio
async def test_issue_extraction_when_not_first_missing_field():
    """Test that issue is extracted even when it's not the first missing field."""
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    booking = _booking()
    booking.name = "John Smith"
    booking.email = "john@example.com"
    booking.company_name = "ABC Corp"
    booking.phone = "+14155552671"
    # issue is missing and is the first missing field

    await service._collect_details(booking, "I want to discuss AI implementation")

    assert booking.issue == "AI implementation"


def test_requested_time_is_parsed_in_calendar_timezone():
    zone = ZoneInfo("Asia/Kolkata")
    local_now = datetime(2026, 10, 8, 8, 0, tzinfo=zone)

    requested_date, requested_start = AppointmentBookingService._parse_requested_schedule(
        "tomorrow at 7 pm",
        zone,
        local_now
    )

    assert requested_date == date(2026, 10, 9)
    assert requested_start == datetime(2026, 10, 9, 19, 0, tzinfo=zone)
    assert requested_start.utcoffset() == timedelta(hours=5, minutes=30)


def test_cancel_intent_recognizes_my_appointment_wording():
    assert AppointmentBookingService.CANCEL_PATTERN.search("Please cancel my appointment.")


@pytest.mark.asyncio
async def test_availability_uses_real_busy_times_and_dynamic_calendar_timezone():
    booking = _booking()
    booking.email = "john@example.com"
    timezone_name = "Asia/Kolkata"
    zone = ZoneInfo(timezone_name)
    local_today = datetime.now(zone).date()
    target_date = local_today + timedelta(days=1)
    while target_date.weekday() >= 5:
        target_date += timedelta(days=1)
    busy_start = datetime.combine(target_date, time(9), tzinfo=zone)
    session = AsyncMock()
    _configure_booking_session(session, booking)
    calendar = FakeCalendar(
        timezone_name,
        busy_periods=[(busy_start, busy_start + timedelta(minutes=30))]
    )
    config = Settings(
        _env_file=None,
        APPOINTMENT_DEFAULT_TIMEZONE=None,
        APPOINTMENT_WORKDAY_START_HOUR=9,
        APPOINTMENT_WORKDAY_END_HOUR=17,
        APPOINTMENT_SLOT_DURATION_MINUTES=30
    )
    service = AppointmentBookingService(session, calendar_provider=calendar, config=config)

    availability = await service.get_availability(
        booking.id,
        booking.conversation_id,
        requested_date=target_date
    )

    assert availability.timezone == timezone_name
    assert availability.date == target_date
    assert len(availability.slots) == 15
    assert all(slot.start.date() == target_date for slot in availability.slots)
    assert all(slot.start != busy_start for slot in availability.slots)
    assert all(slot.end - slot.start == timedelta(minutes=30) for slot in availability.slots)


@pytest.mark.asyncio
async def test_calendar_not_configured_does_not_fabricate_availability():
    booking = _booking()
    booking.email = "john@example.com"
    session = AsyncMock()
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(
        session,
        config=Settings(_env_file=None),
    )

    with pytest.raises(CalendarNotConfigured):
        await service.get_availability(booking.id, booking.conversation_id)


@pytest.mark.asyncio
async def test_availability_does_not_require_email_verification_prior_to_slot_presentation():
    booking = _booking()
    booking.email = "john@example.com"
    booking.phone_verified_at = None
    session = AsyncMock()
    _configure_booking_session(session, booking, email_verified=False)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    availability = await service.get_availability(booking.id, booking.conversation_id)
    assert availability.booking_id == booking.id
    assert booking.phone_verified_at is None


@pytest.mark.asyncio
async def test_post_details_otp_dispatch_failure_does_not_claim_email_was_sent(monkeypatch):
    booking = _booking()
    booking.start_time = datetime.now(timezone.utc) + timedelta(days=1)
    booking.email = "john@example.com"
    booking.state = BookingState.SLOT_SELECTED.value
    session = AsyncMock()
    session.get.return_value = SimpleNamespace(session_id="opaque-session")
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())
    service._email_is_verified = AsyncMock(return_value=False)

    class FailingEmailOTPService:
        def __init__(self, _session):
            pass

        async def send_for_appointment(self, *_args):
            raise EmailOTPError("email_unavailable", "provider rejected", 503)

    monkeypatch.setattr("app.booking.email_otp.EmailOTPService", FailingEmailOTPService)
    reply, metadata = await service._proceed_to_post_details_step(booking, str(booking.conversation_id))

    assert "couldn't submit" in reply.lower()
    assert "sent" not in reply.lower()
    assert metadata["state"] == "email_verification_send_failed"
    assert booking.state == BookingState.SLOT_SELECTED.value


@pytest.mark.asyncio
async def test_slot_selection_otp_dispatch_failure_does_not_claim_email_was_sent(monkeypatch):
    from app.booking.schemas import AppointmentAvailability, AppointmentSlot

    booking = _booking()
    booking.state = BookingState.SLOTS_SHOWN.value
    booking.name = "John Smith"
    booking.email = "john@example.com"
    booking.company_name = "ABC Corp"
    booking.phone = "+14155552671"
    booking.issue = "AI strategy"
    slot_start = datetime.now(timezone.utc) + timedelta(days=1)
    slot = AppointmentSlot(start=slot_start, end=slot_start + timedelta(minutes=45))
    session = AsyncMock()
    session.get.return_value = SimpleNamespace(session_id="opaque-session")
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())
    service.get_availability = AsyncMock(return_value=AppointmentAvailability(
        booking_id=booking.id, slots=[slot], timezone="UTC"
    ))
    service._email_is_verified = AsyncMock(return_value=False)

    class FailingEmailOTPService:
        def __init__(self, _session):
            pass

        async def send_for_appointment(self, *_args):
            raise EmailOTPError("email_unavailable", "provider rejected", 503)

    monkeypatch.setattr("app.booking.email_otp.EmailOTPService", FailingEmailOTPService)
    reply, metadata = await service._handle_slot_selection(
        booking, booking.conversation_id, "1"
    )

    assert "couldn't submit" in reply.lower()
    assert "sent" not in reply.lower()
    assert metadata["state"] == "email_verification_send_failed"
    assert booking.state == BookingState.SLOT_SELECTED.value


@pytest.mark.asyncio
async def test_booking_requires_persisted_email_but_not_phone_verification():
    session_id = "unverified-email-session-1234567890"
    booking = _booking()
    booking.name = "John Smith"
    booking.email = "john@example.com"
    booking.phone = "+14155552671"
    booking.company_name = "ABC Corp"
    booking.issue = "AI strategy"
    session = AsyncMock()
    _configure_booking_session(session, booking, email_verified=False, session_id=session_id)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    with pytest.raises(InvalidBookingRequest, match="email address"):
        await service.book_selected_slot(
            booking.id,
            booking.conversation_id,
            session_id,
            datetime.now(ZoneInfo("Asia/Kolkata")) + timedelta(days=1),
            "Asia/Kolkata",
        )


@pytest.mark.asyncio
async def test_booking_rejects_verified_email_bound_to_another_session():
    booking = _booking()
    booking.name = "John Smith"
    booking.email = "john@example.com"
    booking.phone = "+14155552671"
    booking.company_name = "ABC Corp"
    booking.issue = "AI strategy"
    session = AsyncMock()
    _configure_booking_session(
        session,
        booking,
        email_verified=True,
        session_id="current-session-1234567890",
        verification_session_id="different-session-1234567890",
    )
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    with pytest.raises(InvalidBookingRequest, match="Verify the appointment email"):
        await service.book_selected_slot(
            booking.id,
            booking.conversation_id,
            session_id="current-session-1234567890",
            start_time=datetime.now(ZoneInfo("Asia/Kolkata")) + timedelta(days=1),
            timezone_name="Asia/Kolkata",
        )


@pytest.mark.asyncio
async def test_start_booking_persists_validated_details():
    conversation_id = uuid4()
    session = AsyncMock()
    session.execute.return_value = _db_result(booking=None)
    session.add = MagicMock()
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    booking = await service.start_booking(
        conversation_id,
        AppointmentDetails(
            name="John Smith",
            email="john@example.com",
            phone="+14155552671",
            company_name="ABC Corp",
            issue="AI strategy"
        )
    )

    assert session.add.call_count == 1
    assert booking.conversation_id == conversation_id
    assert booking.name == "John Smith"
    assert booking.email == "john@example.com"
    assert booking.phone == "+14155552671"
    assert booking.company_name == "ABC Corp"
    assert booking.issue == "AI strategy"
    assert booking.state == BookingState.READY_FOR_AVAILABILITY.value
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_reschedule_updates_owned_booking_calendar_event():
    booking = _booking()
    booking.status = BookingStatus.CONFIRMED.value
    booking.calendar_event_id = booking.id.hex
    booking.start_time = datetime(2026, 10, 9, 9, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
    booking.end_time = booking.start_time + timedelta(minutes=30)
    zone = ZoneInfo("America/Los_Angeles")
    target_date = datetime.now(zone).date() + timedelta(days=1)
    while target_date.weekday() >= 5:
        target_date += timedelta(days=1)
    requested_start = datetime.combine(target_date, time(10, 0), tzinfo=zone)
    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session_id = "a" * 32
    session.get.side_effect = lambda model, _key: (
        SimpleNamespace(owner_session_hash=hash_session_token(session_id))
        if model is ConversationModel
        else SimpleNamespace(
            expires_at=datetime.now(timezone.utc) + timedelta(days=1)
        )
    )
    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)

    rescheduled = await service.reschedule_booking(
        booking.id,
        booking.conversation_id,
        session_id,
        requested_start
    )

    assert rescheduled is booking
    assert rescheduled.start_time == requested_start
    assert rescheduled.status == BookingStatus.CONFIRMED.value
    assert calendar.events[booking.calendar_event_id]["start"]["dateTime"] == requested_start.isoformat()
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancel_deletes_owned_booking_calendar_event_and_persists_status():
    booking = _booking()
    booking.status = BookingStatus.CONFIRMED.value
    booking.calendar_event_id = booking.id.hex
    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session_id = "b" * 32
    session.get.side_effect = lambda model, _key: (
        SimpleNamespace(owner_session_hash=hash_session_token(session_id))
        if model is ConversationModel
        else SimpleNamespace(
            expires_at=datetime.now(timezone.utc) + timedelta(days=1)
        )
    )
    calendar = FakeCalendar()
    calendar.events[booking.calendar_event_id] = {"id": booking.calendar_event_id}
    service = AppointmentBookingService(session, calendar_provider=calendar)

    cancelled = await service.cancel_booking(
        booking.id,
        booking.conversation_id,
        session_id
    )

    assert cancelled is booking
    assert cancelled.status == BookingStatus.CANCELLED.value
    assert cancelled.state == BookingState.CANCELLED.value
    assert booking.calendar_event_id not in calendar.events
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_chat_booking_persists_partial_details_and_asks_only_for_missing_field():
    conversation_id = uuid4()
    conversation = SimpleNamespace(
        id=conversation_id, session_id="test-session", owner_session_hash=None,
        user_id=None, conv_metadata={},
    )

    def execute(statement, *_args, **_kwargs):
        result = MagicMock()
        entity = statement.column_descriptions[0].get("entity")
        if entity is ConversationModel:
            result.scalar_one_or_none.return_value = conversation
        else:
            result.scalar_one_or_none.return_value = None
            result.scalars.return_value.first.return_value = None
            result.scalars.return_value.all.return_value = []
        return result

    session = AsyncMock()
    session.execute.side_effect = execute
    session.get.side_effect = lambda model, _key: conversation if model is ConversationModel else None
    session.add = MagicMock()
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        conversation_id,
        None,
        "I want to book a meeting with Nav. I'm John Smith from ABC Corp. "
        "Email: john@example.com. I want to discuss AI strategy."
    )

    assert "phone" in reply.lower()
    assert metadata["state"] == "collecting_details"
    assert metadata["missing_fields"] == ["phone"]
    saved_booking = session.add.call_args.args[0]
    assert saved_booking.name == "John Smith"
    assert saved_booking.company_name == "ABC Corp"
    assert saved_booking.email == "john@example.com"
    assert saved_booking.issue == "AI strategy"
    assert saved_booking.status == BookingStatus.PENDING.value
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_selected_slot_is_rechecked_then_calendar_confirmation_is_idempotent():
    session_id = "a" * 40
    booking = _booking()
    booking.name = "John Smith"
    booking.email = "john@example.com"
    booking.phone = "+14155552671"
    booking.company_name = "ABC Corp"
    booking.issue = "AI strategy"
    zone = ZoneInfo("America/Los_Angeles")
    slot_date = datetime.now(zone).date() + timedelta(days=1)
    while slot_date.weekday() >= 5:
        slot_date += timedelta(days=1)
    slot_start = datetime.combine(slot_date, time(9, 30), tzinfo=zone)

    session = AsyncMock()
    _configure_booking_session(session, booking, session_id=session_id)
    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)

    confirmed = await service.book_selected_slot(
        booking.id,
        booking.conversation_id,
        session_id,
        slot_start,
        "America/Los_Angeles"
    )
    repeated = await service.book_selected_slot(
        booking.id,
        booking.conversation_id,
        session_id,
        slot_start,
        "Asia/Kolkata"
    )

    assert confirmed.status == BookingStatus.CONFIRMED.value
    assert repeated.id == confirmed.id
    assert len(calendar.events) == 1
    created_event = next(iter(calendar.events.values()))
    assert created_event["attendees"] == [{"email": "john@example.com"}]
    assert created_event["start"]["dateTime"] == slot_start.isoformat()


@pytest.mark.asyncio
async def test_slot_that_becomes_busy_is_not_booked():
    session_id = "b" * 40
    booking = _booking()
    booking.name = "John Smith"
    booking.email = "john@example.com"
    booking.phone = "+14155552671"
    booking.company_name = "ABC Corp"
    booking.issue = "AI strategy"
    zone = ZoneInfo("Asia/Kolkata")
    slot_date = datetime.now(zone).date() + timedelta(days=1)
    while slot_date.weekday() >= 5:
        slot_date += timedelta(days=1)
    slot_start = datetime.combine(slot_date, time(9, 30), tzinfo=zone)
    session = AsyncMock()
    _configure_booking_session(session, booking, session_id=session_id)
    calendar = FakeCalendar(
        "Asia/Kolkata",
        busy_periods=[(slot_start, slot_start + timedelta(minutes=30))]
    )
    service = AppointmentBookingService(session, calendar_provider=calendar)

    with pytest.raises(SlotUnavailable) as exc_info:
        await service.book_selected_slot(
            booking.id,
            booking.conversation_id,
            session_id,
            slot_start,
            "Asia/Kolkata"
        )

    assert exc_info.value.availability.slots
    assert all(slot.start != slot_start for slot in exc_info.value.availability.slots)
    assert calendar.events == {}


@pytest.mark.asyncio
async def test_conflicting_slot_uses_booking_id_without_rolling_back_session():
    session_id = "c" * 40
    booking = _booking()
    booking.name = "John Smith"
    booking.email = "john@example.com"
    booking.phone = "+14155552671"
    booking.company_name = "ABC Corp"
    booking.issue = "AI strategy"
    booking_id = booking.id
    conversation_id = booking.conversation_id

    class ExpiringIdBooking:
        def __getattr__(self, name):
            return getattr(booking, name)

        @property
        def id(self):
            return booking_id

    expired_booking = ExpiringIdBooking()
    session = AsyncMock()
    _configure_booking_session(
        session,
        booking,
        session_id=session_id,
        booking_row=expired_booking,
    )
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())
    target_date = datetime.now(ZoneInfo("America/Los_Angeles")).date() + timedelta(days=1)
    slot_start = datetime.combine(
        target_date,
        time(9, 0),
        tzinfo=ZoneInfo("America/Los_Angeles")
    )
    initial_availability = AppointmentAvailability(
        booking_id=booking_id,
        date=target_date,
        timezone="America/Los_Angeles",
        slots=[]
    )
    refreshed_availability = AppointmentAvailability(
        booking_id=booking_id,
        date=target_date,
        timezone="America/Los_Angeles",
        slots=[]
    )
    service.get_availability = AsyncMock(
        side_effect=[initial_availability, refreshed_availability]
    )

    with pytest.raises(SlotUnavailable) as exc_info:
        await service.book_selected_slot(
            booking_id,
            conversation_id,
            session_id,
            slot_start,
            "America/Los_Angeles"
        )

    assert exc_info.value.availability is refreshed_availability
    assert session.rollback.await_count == 0
    assert [call.args[0] for call in service.get_availability.await_args_list] == [
        booking_id,
        booking_id
    ]


def test_is_assessment_access_request_recognition():
    """Verify that is_assessment_access_request identifies all required link/access phrasings."""
    positives = [
        "Send me the assessment link.",
        "I've changed my mind. Send me the assessment link.",
        "Actually, I've changed my mind. Send me the assessment link.",
        "Can you share the SMAF URL?",
        "Give me access to the assessment.",
        "Send me the DMA7T link.",
        "Where can I take the assessment?",
        "How can I access the assessment?",
        "Can I get the link for the SMAF assessment?",
        "Send the DMA7T URL.",
        "I'd like to take the assessment.",
    ]
    for p in positives:
        assert AppointmentBookingService.is_assessment_access_request(p), f"Should match: {p}"

    negatives = [
        "What does the assessment evaluate?",
        "What are the assessment pillars?",
        "Tell me about the assessment methodology.",
        "I don't want to take an assessment. Just give me advice.",
        "Cancel my appointment.",
        "Cancel the appointment.",
        "I changed my mind, cancel the appointment.",
        "I changed my mind; I'd like to book now.",
        "Stop discussing CRM integrations.",
        "Tell me about business maturity/readiness.",
    ]
    for n in negatives:
        assert not AppointmentBookingService.is_assessment_access_request(n), f"Should not match: {n}"


def test_cancel_pattern_does_not_falsely_match_assessment_access_change_of_mind():
    """Verify CANCEL_PATTERN does not match 'changed mind' when requesting assessment link."""
    assert not AppointmentBookingService.CANCEL_PATTERN.search("I've changed my mind. Send me the assessment link.")
    assert not AppointmentBookingService.CANCEL_PATTERN.search("Actually, I've changed my mind. Send me the assessment link.")
    assert not AppointmentBookingService.CANCEL_PATTERN.search("I changed my mind. Can you share the SMAF URL?")
    assert not AppointmentBookingService.CANCEL_PATTERN.search("I changed my mind. Give me access to the assessment.")
    assert not AppointmentBookingService.CANCEL_PATTERN.search("I've changed my mind. Send me the DMA7T link.")

    # Genuine cancellations remain matched
    assert AppointmentBookingService.CANCEL_PATTERN.search("Cancel my appointment.")
    assert AppointmentBookingService.CANCEL_PATTERN.search("Cancel the appointment.")
    assert AppointmentBookingService.CANCEL_PATTERN.search("I changed my mind, cancel the appointment.")
    assert AppointmentBookingService.CANCEL_PATTERN.search("Actually, I changed my mind.")
    assert AppointmentBookingService.CANCEL_PATTERN.search("I changed my mind")


@pytest.mark.asyncio
async def test_handle_chat_turn_protects_assessment_link_when_no_booking():
    """Verify handle_chat_turn returns None (routing to RAG) for assessment request without active booking."""
    session = AsyncMock()
    session.execute.return_value = _db_result(booking=None)
    service = AppointmentBookingService(session)

    conv_id = uuid4()
    contact_id = "contact-123"

    # Assessment request with changed mind wording -> must NOT return no_active_booking
    res = await service.handle_chat_turn(
        conversation_id=conv_id,
        contact_id=contact_id,
        user_message="Actually, I've changed my mind. Send me the assessment link."
    )
    assert res is None, "Assessment link request must not be intercepted by booking cancellation"

    # Genuine cancellation with no booking -> MUST return no_active_booking
    res_cancel = await service.handle_chat_turn(
        conversation_id=conv_id,
        contact_id=contact_id,
        user_message="Cancel the appointment."
    )
    assert res_cancel is not None
    answer, metadata = res_cancel
    assert "don't currently have an active appointment" in answer.lower()
    assert metadata.get("state") == "no_active_booking"


# ---------------------------------------------------------------------------
# Regression tests: meeting-reason extraction from introductory context messages
# ---------------------------------------------------------------------------

class TestExtractIssueFromIntroductoryMessage:
    """Regression: introductory context messages must never be stored verbatim as the meeting reason.
    The extracted reason must be the embedded business intent clause only."""

    def test_cto_intro_with_ai_cx_intent_extracts_clause(self):
        """Bug repro: 'I'm the CTO of Techwell... I want to integrate AI into our CX department.'
        Should extract just the AI integration intent, not the full intro."""
        msg = "I'm the CTO of Techwell Pvt Ltd. Our budget is limited, and I want to integrate AI into our CX department."
        result = AppointmentBookingService._extract_issue_from_user_message(msg)
        # Must not return the full verbose intro
        assert result != msg.strip()
        assert result != msg.strip().rstrip(".")
        # If a result is returned, it must be a concise business topic
        if result is not None:
            assert len(result) <= 150
            assert "I'm the CTO" not in result
            assert "Our budget is limited" not in result

    def test_normalize_meeting_reason_rejects_overly_long_strings(self):
        """normalize_meeting_reason must return None for strings longer than 150 chars."""
        long_text = "I'm the CTO of Techwell Pvt Ltd. Our budget is limited, and I want to integrate AI into our CX department to improve customer satisfaction."
        result = AppointmentBookingService.normalize_meeting_reason(long_text)
        assert result is None, f"Expected None for long intro text, got: {result!r}"

    def test_normalize_meeting_reason_accepts_concise_topic(self):
        """normalize_meeting_reason must still work for short, clean topics."""
        assert AppointmentBookingService.normalize_meeting_reason("integrate AI into the CX department") == "integrate AI into the CX department"
        assert AppointmentBookingService.normalize_meeting_reason("enterprise AI strategy") == "enterprise AI strategy"
        assert AppointmentBookingService.normalize_meeting_reason("scaling our data engineering team") == "scaling our data engineering team"

    def test_extract_issue_standard_discuss_with_nav(self):
        """Standard 'I want to discuss X with Nav' still works correctly."""
        msg = "I want to discuss AI strategy with Nav."
        result = AppointmentBookingService._extract_issue_from_user_message(msg)
        assert result == "AI strategy"

    def test_extract_issue_direct_booking_request_with_topic(self):
        """Single-sentence topic from a booking request is still extracted."""
        msg = "I want to book a meeting with Nav to discuss how to integrate AI into my business operations."
        result = AppointmentBookingService._extract_issue_from_user_message(msg)
        assert result == "how to integrate AI into my business operations"

    def test_extract_issue_ceo_intro_with_embedded_implement_ai(self):
        """CEO intro with 'we want to implement AI' extracts just the intent."""
        msg = "I'm the CEO of Acme Corp. Our team has 200 people. We want to implement AI in our support workflows."
        result = AppointmentBookingService._extract_issue_from_user_message(msg)
        if result is not None:
            assert "I'm the CEO" not in result
            assert len(result) <= 150
            assert "AI" in result or "support" in result

    def test_format_meeting_intro_with_long_reason_falls_back_to_generic(self):
        """_format_meeting_intro must fall back to generic phrasing when reason normalizes to None."""
        long_reason = "I'm the CTO of Techwell Pvt Ltd. Our budget is limited, and I want to integrate AI into our CX department."
        intro = AppointmentBookingService._format_meeting_intro(long_reason)
        assert "I'm the CTO" not in intro
        assert "Our budget is limited" not in intro
        assert "arrange a meeting with Nav" in intro

    def test_format_meeting_context_with_long_reason_returns_empty(self):
        """_format_meeting_context must return empty string when reason is too long."""
        long_reason = "I'm the CTO of Techwell Pvt Ltd. Our budget is limited, and I want to integrate AI into our CX department."
        ctx = AppointmentBookingService._format_meeting_context(long_reason)
        assert ctx == ""


class TestMeetingReasonClauseBoundaries:
    """Regression: a captured reason must not absorb a following intent clause,
    and composed sentences must stay grammatical."""

    COMPOUND = (
        "I am facing problem in integrating ai in my existing business, "
        "I need to talk directly to Nav regarding this"
    )

    def test_compound_message_keeps_only_topic_clause(self):
        assert AppointmentBookingService._extract_issue_from_user_message(self.COMPOUND) == (
            "problem in integrating ai in my existing business"
        )

    def test_intro_adds_article_and_drops_intent_clause(self):
        intro = AppointmentBookingService._format_meeting_intro(
            "problem in integrating ai in my existing business"
        )
        assert "regarding the problem in integrating ai in my existing business" in intro
        assert "I need to talk" not in intro
        assert "regarding problem" not in intro

    def test_context_adds_article_and_drops_intent_clause(self):
        ctx = AppointmentBookingService._format_meeting_context(self.COMPOUND)
        assert ctx == " regarding the problem in integrating ai in my existing business"

    def test_conjunction_without_pronoun_is_preserved(self):
        topic = "enterprise AI strategy and CX automation"
        assert AppointmentBookingService.normalize_meeting_reason(topic) == topic

    def test_deictic_reason_is_rejected(self):
        assert AppointmentBookingService.normalize_meeting_reason("regarding this") is None
        assert AppointmentBookingService.normalize_meeting_reason("this") is None

    def test_full_clause_topic_falls_back_to_generic_intro(self):
        intro = AppointmentBookingService._format_meeting_intro(
            "I need to talk directly to Nav regarding this"
        )
        assert "regarding I need" not in intro
        assert "I'll need a few details first" in intro
