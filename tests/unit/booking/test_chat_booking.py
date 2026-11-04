"""Tests for chat-layer appointment booking actions."""

from datetime import date, datetime, time, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from app.booking.calendar import CalendarError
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
    UserMemoryModel,
)


class FakeCalendar:
    def __init__(self, timezone_name="Asia/Kolkata", busy_periods=None):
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
        self.events[event["id"]] = {
            "id": event["id"],
            "start": event.get("start", {}),
            "end": event.get("end", {})
        }
        return {"id": event["id"]}

    def get_event(self, event_id):
        if event_id not in self.events:
            from app.booking.calendar import CalendarEventNotFound
            raise CalendarEventNotFound()
        return self.events[event_id]

    def list_events(self, start, end):
        return [
            event for event in self.events.values()
            if event.get("start", {}).get("dateTime", "") < end.isoformat()
            and event.get("end", {}).get("dateTime", "") > start.isoformat()
        ]

    def update_event(self, event_id, event):
        self.events[event_id] = {
            "id": event_id,
            "start": event.get("start", {}),
            "end": event.get("end", {})
        }
        return event

    def delete_event(self, event_id):
        self.events.pop(event_id, None)


def _booking(state=BookingState.SLOTS_SHOWN.value, status=BookingStatus.PENDING.value):
    return AppointmentModel(
        id=uuid4(),
        conversation_id=uuid4(),
        status=status,
        state=state,
        name="John Smith",
        email="john@example.com",
        phone="+14155552671",
        company_name="ABC Corp",
        issue="AI strategy"
    )


def _db_result(booking=None, conversation=None):
    result = MagicMock()
    result.scalars.return_value.first.return_value = booking
    result.scalar_one_or_none.return_value = conversation or booking
    return result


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
        entity = statement.column_descriptions[0].get("entity")
        result = MagicMock()
        if entity is AppointmentModel:
            result.scalar_one_or_none.return_value = booking
            result.scalars.return_value.first.return_value = booking
        elif entity is EmailOTPVerificationModel:
            params = statement.compile().params
            expected_email = next(
                (value for key, value in params.items() if key.startswith("email")), None
            )
            expected_booking_id = next(
                (value for key, value in params.items() if key.startswith("booking_id")), None
            )
            expected_session_hash = next(
                (value for key, value in params.items() if key.startswith("session_hash")), None
            )
            matches = (
                email_verified
                and (expected_email is None or verification.email == expected_email)
                and (expected_booking_id is None or verification.booking_id == expected_booking_id)
                and (expected_session_hash is None or verification.session_hash == expected_session_hash)
            )
            result.scalar_one_or_none.return_value = verification if matches else None
        else:
            # Includes UserMemoryModel; return no memory row instead of an AppointmentModel.
            result.scalar_one_or_none.return_value = None
            result.scalars.return_value.all.return_value = []
        return result

    def get(model, _key):
        if model is ConversationModel:
            return SimpleNamespace(
                id=booking.conversation_id,
                session_id=session_id,
                owner_session_hash=hash_session_token(session_id),
                conv_metadata=conv_metadata or {},
            )
        if model is GuestSessionModel:
            return SimpleNamespace(
                token_hash=hash_session_token(session_id),
                expires_at=datetime.now(timezone.utc) + timedelta(days=1),
            )
        return None

    session.execute.side_effect = execute
    session.get.side_effect = get
    session.add = MagicMock()
    return verification


@pytest.mark.asyncio
async def test_slot_selection_parses_ordinal_first():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    assert service._parse_slot_selection("the first one") == 1
    assert service._parse_slot_selection("first slot") == 1
    assert service._parse_slot_selection("1st time") == 1
    assert service._parse_slot_selection("the first") == 1


@pytest.mark.asyncio
async def test_slot_selection_parses_ordinal_second():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    assert service._parse_slot_selection("the second one") == 2
    assert service._parse_slot_selection("second slot") == 2
    assert service._parse_slot_selection("2nd time") == 2


@pytest.mark.asyncio
async def test_slot_selection_parses_numbers():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    assert service._parse_slot_selection("the 3rd one") == 3
    assert service._parse_slot_selection("select 4") == 4
    assert service._parse_slot_selection("5") == 5


@pytest.mark.asyncio
async def test_slot_selection_returns_none_for_ambiguous():
    service = AppointmentBookingService(AsyncMock(), calendar_provider=FakeCalendar())
    assert service._parse_slot_selection("hello") is None
    assert service._parse_slot_selection("book it") is None


@pytest.mark.asyncio
async def test_handle_slot_selection_returns_awaiting_for_unclear_selection():
    """Test that unclear slot selection returns awaiting_slot_selection state."""
    booking = _booking()
    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)

    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)

    # Test with unclear message
    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "hello there"
    )

    assert "Please select a time" in reply
    assert metadata["state"] == "awaiting_slot_selection"


@pytest.mark.asyncio
async def test_handle_slot_selection_books_first_slot():
    booking = _booking()
    zone = ZoneInfo("Asia/Kolkata")
    slot_date = datetime.now(zone).date() + timedelta(days=1)
    while slot_date.weekday() >= 5:
        slot_date += timedelta(days=1)
    slot_start = datetime.combine(slot_date, time(9, 0), tzinfo=zone)
    slot_end = slot_start + timedelta(minutes=30)

    session = AsyncMock()
    _configure_booking_session(session, booking)

    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)

    # Mock get_availability to return slots
    availability = AppointmentAvailability(
        booking_id=booking.id,
        date=slot_date,
        timezone="Asia/Kolkata",
        slots=[
            AppointmentSlot(start=slot_start, end=slot_end),
            AppointmentSlot(start=slot_start + timedelta(hours=1), end=slot_end + timedelta(hours=1)),
        ]
    )
    service.get_availability = AsyncMock(return_value=availability)

    response, metadata = await service._handle_slot_selection(
        booking,
        booking.conversation_id,
        "the first one"
    )

    assert "booked your appointment" in response.lower()
    assert metadata["state"] == "booked"
    assert booking.state == BookingState.BOOKED.value
    assert len(calendar.events) == 1


@pytest.mark.asyncio
async def test_handle_slot_selection_books_second_slot():
    booking = _booking()
    zone = ZoneInfo("Asia/Kolkata")
    slot_date = datetime.now(zone).date() + timedelta(days=1)
    while slot_date.weekday() >= 5:
        slot_date += timedelta(days=1)
    slot_start = datetime.combine(slot_date, time(9, 0), tzinfo=zone)
    slot_end = slot_start + timedelta(minutes=30)

    session = AsyncMock()
    _configure_booking_session(session, booking)

    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)

    # Mock get_availability to return slots
    availability = AppointmentAvailability(
        booking_id=booking.id,
        date=slot_date,
        timezone="Asia/Kolkata",
        slots=[
            AppointmentSlot(start=slot_start, end=slot_end),
            AppointmentSlot(start=slot_start + timedelta(hours=1), end=slot_end + timedelta(hours=1)),
        ]
    )
    service.get_availability = AsyncMock(return_value=availability)

    response, metadata = await service._handle_slot_selection(
        booking,
        booking.conversation_id,
        "the second one"
    )

    assert "booked your appointment" in response.lower()
    # Should have booked the second slot (index 1)
    created_event = next(iter(calendar.events.values()))
    expected_time = (slot_start + timedelta(hours=1)).isoformat()
    assert created_event["start"]["dateTime"] == expected_time


@pytest.mark.asyncio
async def test_handle_slot_selection_rejects_invalid_index():
    booking = _booking()
    zone = ZoneInfo("Asia/Kolkata")
    slot_date = datetime.now(zone).date() + timedelta(days=1)
    while slot_date.weekday() >= 5:
        slot_date += timedelta(days=1)
    slot_start = datetime.combine(slot_date, time(9, 0), tzinfo=zone)
    slot_end = slot_start + timedelta(minutes=30)

    session = AsyncMock()
    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)

    # Mock get_availability to return only 2 slots
    availability = AppointmentAvailability(
        booking_id=booking.id,
        date=slot_date,
        timezone="Asia/Kolkata",
        slots=[
            AppointmentSlot(start=slot_start, end=slot_end),
            AppointmentSlot(start=slot_start + timedelta(hours=1), end=slot_end + timedelta(hours=1)),
        ]
    )
    service.get_availability = AsyncMock(return_value=availability)

    response, metadata = await service._handle_slot_selection(
        booking,
        booking.conversation_id,
        "the 5th one"  # Invalid - only 2 slots available
    )

    assert "not one of the available slots" in response.lower()
    assert metadata["state"] == "invalid_slot_selection"
    assert len(calendar.events) == 0


@pytest.mark.asyncio
async def test_handle_slot_selection_returns_fresh_availability_on_conflict():
    booking = _booking()
    zone = ZoneInfo("Asia/Kolkata")
    slot_date = datetime.now(zone).date() + timedelta(days=1)
    while slot_date.weekday() >= 5:
        slot_date += timedelta(days=1)
    slot_start = datetime.combine(slot_date, time(9, 0), tzinfo=zone)
    slot_end = slot_start + timedelta(minutes=30)

    session = AsyncMock()
    calendar = FakeCalendar(
        "Asia/Kolkata",
        busy_periods=[(slot_start, slot_end)]  # First slot is now busy
    )
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=calendar)

    # Don't mock get_availability - let it calculate real availability
    # Since first slot is busy, the second available slot will be booked
    response, metadata = await service._handle_slot_selection(
        booking,
        booking.conversation_id,
        "the first one"
    )

    # Should book successfully (the second available slot)
    assert "booked your appointment" in response.lower()
    assert metadata["state"] == "booked"


@pytest.mark.asyncio
async def test_chat_cancel_confirmed_booking():
    booking = _booking(
        state=BookingState.BOOKED.value,
        status=BookingStatus.CONFIRMED.value
    )
    booking.start_time = datetime.now(ZoneInfo("Asia/Kolkata")) + timedelta(days=1)
    booking.end_time = booking.start_time + timedelta(minutes=30)
    booking.timezone = "Asia/Kolkata"
    booking.calendar_event_id = booking.id.hex

    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session.get.side_effect = lambda model, _key: (
        SimpleNamespace(
            id=booking.conversation_id,
            session_id="test-session",
            owner_session_hash=hash_session_token("test-session")
        )
        if model is ConversationModel
        else SimpleNamespace(
            token_hash=hash_session_token("test-session"),
            expires_at=datetime.now(timezone.utc) + timedelta(days=1)
        )
    )

    calendar = FakeCalendar()
    calendar.events[booking.calendar_event_id] = {
        "id": booking.calendar_event_id,
        "start": {"dateTime": booking.start_time.isoformat()},
        "end": {"dateTime": booking.end_time.isoformat()}
    }
    service = AppointmentBookingService(session, calendar_provider=calendar)

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "cancel my appointment"
    )

    assert "cancelled your appointment" in reply.lower()
    assert metadata["state"] == "cancelled"
    assert booking.calendar_event_id not in calendar.events


@pytest.mark.asyncio
async def test_chat_reschedule_with_time():
    booking = _booking(
        state=BookingState.BOOKED.value,
        status=BookingStatus.CONFIRMED.value
    )
    booking.start_time = datetime.now(ZoneInfo("Asia/Kolkata")) + timedelta(days=1)
    booking.end_time = booking.start_time + timedelta(minutes=30)
    booking.timezone = "Asia/Kolkata"
    booking.calendar_event_id = booking.id.hex

    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session.get.side_effect = lambda model, _key: (
        SimpleNamespace(
            id=booking.conversation_id,
            session_id="test-session",
            owner_session_hash=hash_session_token("test-session")
        )
        if model is ConversationModel
        else SimpleNamespace(
            token_hash=hash_session_token("test-session"),
            expires_at=datetime.now(timezone.utc) + timedelta(days=1)
        )
    )

    calendar = FakeCalendar()
    calendar.events[booking.calendar_event_id] = {
        "id": booking.calendar_event_id,
        "start": {"dateTime": booking.start_time.isoformat()},
        "end": {"dateTime": booking.end_time.isoformat()}
    }
    service = AppointmentBookingService(session, calendar_provider=calendar)

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "reschedule to Monday at 10am"
    )

    assert "rescheduled your appointment" in reply.lower()
    assert metadata["state"] == "rescheduled"


@pytest.mark.asyncio
async def test_scenario_a_booking_request_with_no_details_explains_requirements_and_asks_reason():
    """Scenario A: User asks to book without providing details -> explains requirements and asks for reason."""
    conv_id = uuid4()
    session = AsyncMock()
    # 1. No existing booking -> None
    # 2. Conversation query -> found
    # 3. Pending booking query -> None
    conv_obj = SimpleNamespace(id=conv_id, session_id="sess-1", owner_session_hash=None, user_id=None, conv_metadata={})
    session.execute.side_effect = [
        _db_result(booking=None),
        _db_result(conversation=conv_obj),
        _db_result(booking=None),
    ]
    session.get.side_effect = lambda model, _key: conv_obj if model is ConversationModel else None
    session.add = MagicMock()
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        conv_id,
        None,
        "I want to book a meeting with Nav."
    )

    assert "To arrange a meeting with Nav, I'll need a few details first: the reason for your meeting, your full name, email address, company name, and mobile number." in reply
    assert "What would you like to discuss with Nav?" in reply
    assert metadata["state"] == "collecting_details"
    assert metadata["missing_fields"] == ["issue", "name", "email", "company_name", "phone"]


@pytest.mark.asyncio
async def test_scenario_b_request_with_reason_supplied_asks_name_next():
    """Scenario B: Reason supplied in booking request -> explains requirements, captures reason, and asks for name."""
    conv_id = uuid4()
    session = AsyncMock()
    conv_obj = SimpleNamespace(id=conv_id, session_id="sess-1", owner_session_hash=None, user_id=None, conv_metadata={})
    session.execute.side_effect = [
        _db_result(booking=None),
        _db_result(conversation=conv_obj),
        _db_result(booking=None),
    ]
    session.add = MagicMock()
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        conv_id,
        None,
        "I want to book a meeting with Nav to discuss AI strategy."
    )

    assert ("To arrange a meeting with Nav, I'll need a few details first" in reply or "To arrange a meeting with Nav regarding" in reply)
    assert "May I have your full name?" in reply
    assert metadata["state"] == "collecting_details"
    assert metadata["missing_fields"] == ["name", "email", "company_name", "phone"]
    saved_booking = session.add.call_args.args[0]
    assert saved_booking.issue == "AI strategy"


@pytest.mark.asyncio
async def test_scenario_b_multiple_details_in_one_message():
    """Scenario B: Multiple details in one message are retained, and only next missing field is asked."""
    conv_id = uuid4()
    session = AsyncMock()
    conv_obj = SimpleNamespace(id=conv_id, session_id="sess-1", owner_session_hash=None, user_id=None, conv_metadata={})
    def execute(statement, *_args, **_kwargs):
        entity = statement.column_descriptions[0].get("entity")
        result = MagicMock()
        if entity is ConversationModel:
            result.scalar_one_or_none.return_value = conv_obj
        result.scalars.return_value.first.return_value = None
        result.scalars.return_value.all.return_value = []
        if entity is not ConversationModel:
            result.scalar_one_or_none.return_value = None
        return result

    session.execute.side_effect = execute
    session.add = MagicMock()
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        conv_id,
        None,
        "I want to book a meeting with Nav to discuss enterprise architecture. My name is Bruce Wayne, email: bruce@waynecorp.com."
    )

    assert "company or organization" in reply.lower() or "company name" in reply.lower()
    assert metadata["state"] == "collecting_details"
    assert metadata["missing_fields"] == ["company_name", "phone"]
    saved_booking = session.add.call_args.args[0]
    assert saved_booking.issue == "enterprise architecture"
    assert saved_booking.name == "Bruce Wayne"
    assert saved_booking.email == "bruce@waynecorp.com"


@pytest.mark.asyncio
async def test_scenario_c_user_asks_why_details_are_required():
    """Scenario C: When user asks why details are needed, explains briefly without restarting collection."""
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.name = None
    booking.email = None
    booking.company_name = None
    booking.phone = None
    booking.issue = "AI transformation roadmap"

    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "Why do you need this information?"
    )

    assert "I need these details to arrange your appointment with Nav and contact you about the booking." in reply
    assert "May I have your full name?" in reply
    assert metadata["state"] == "collecting_details"
    assert metadata["missing_fields"] == ["name", "email", "company_name", "phone"]
    # Issue must be preserved
    assert booking.issue == "AI transformation roadmap"


@pytest.mark.asyncio
async def test_scenario_d_off_topic_message_during_booking_preserves_workflow():
    """Scenario D: Off-topic message or joke keeps booking active and guides back to next requirement."""
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.name = "Tony Stark"
    booking.email = None
    booking.company_name = None
    booking.phone = None
    booking.issue = "Clean energy"

    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session.get.return_value = None
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "Tell me a joke!"
    )

    assert "finish setting up your appointment with nav" in reply.lower()
    assert "What email address should I use for the calendar invitation?" in reply
    assert metadata["state"] == "collecting_details"
    assert metadata["missing_fields"] == ["email", "company_name", "phone"]


@pytest.mark.parametrize(
    "message",
    [
        "okay",
        "sure",
        "yes please",
        "let's proceed",
        "sounds good",
        "that works for me",
        "okay, let's proceed",
    ],
)
def test_is_availability_confirmation_accepts_clear_affirmatives(message):
    """Common affirmative replies should be treated as confirmation when all details are already collected."""
    assert AppointmentBookingService.is_availability_confirmation_message(message)


@pytest.mark.parametrize("message", ["not yet", "maybe", "yes, but I have a question"])
def test_is_availability_confirmation_rejects_non_confirmation_responses(message):
    assert not AppointmentBookingService.is_availability_confirmation_message(message)


def _availability_confirmation_context():
    return {
        "booking_confirmation_state": "PENDING_AVAILABILITY_CONFIRMATION",
        "pending_appointment_offer": {
            "topic": "AI strategy",
            "purpose": "availability_confirmation",
        },
        "awaiting_booking_slot": "availability_confirmation",
    }


def _service_with_availability_mock(booking):
    session = AsyncMock()
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())
    service.get_availability = AsyncMock(
        return_value=SimpleNamespace(slots=[], timezone="UTC")
    )
    return session, service


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["okay", "sure"])
async def test_handle_chat_turn_pending_availability_confirmation_checks_calendar(message):
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    _, service = _service_with_availability_mock(booking)

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        message,
        confirmation_context=_availability_confirmation_context(),
    )

    assert metadata["state"] == "slots_shown"
    assert "couldn’t find an open appointment slot" in reply
    service.get_availability.assert_awaited_once()


@pytest.mark.asyncio
async def test_handle_chat_turn_email_request_with_okay_does_not_check_availability():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    _, service = _service_with_availability_mock(booking)

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "What is Nav's email? okay",
        confirmation_context=_availability_confirmation_context(),
    )

    assert metadata["state"] == "direct_email_provided"
    assert AppointmentBookingService.NAV_DIRECT_EMAIL in reply
    service.get_availability.assert_not_awaited()


@pytest.mark.asyncio
async def test_complete_verified_booking_with_affirmative_shows_slots_without_a_second_offer():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    _, service = _service_with_availability_mock(booking)

    result = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "okay",
        confirmation_context={},
    )

    assert result[1]["state"] == "slots_shown"
    assert "Would you like me to check the currently available appointment times now" not in result[0]
    service.get_availability.assert_awaited_once()


@pytest.mark.asyncio
async def test_ready_for_availability_without_confirmation_context_can_show_slots_after_email_verification():
    booking = _booking(state=BookingState.READY_FOR_AVAILABILITY.value)
    _, service = _service_with_availability_mock(booking)

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "okay",
    )

    assert metadata["state"] == "slots_shown"
    assert "Would you like me to check the currently available appointment times now" not in reply
    assert booking.state == BookingState.SLOTS_SHOWN.value
    service.get_availability.assert_awaited_once()


@pytest.mark.asyncio
async def test_handle_chat_turn_detail_correction_precedes_pending_confirmation():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    _, service = _service_with_availability_mock(booking)

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "new-address@example.com",
        confirmation_context=_availability_confirmation_context(),
    )

    assert booking.email == "new-address@example.com"
    assert metadata["state"] == "slots_shown"
    service.get_availability.assert_awaited()


@pytest.mark.asyncio
async def test_handle_chat_turn_missing_required_fields_and_okay_does_not_check_availability():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.email = None
    _, service = _service_with_availability_mock(booking)

    result = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "okay",
        confirmation_context=_availability_confirmation_context(),
    )

    assert result[1]["state"] == "collecting_details"
    assert "email" in result[0].lower()
    service.get_availability.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_chat_turn_maybe_during_pending_confirmation_requests_clarification():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    _, service = _service_with_availability_mock(booking)

    result = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "maybe",
        confirmation_context=_availability_confirmation_context(),
    )

    assert result is None
    service.get_availability.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_chat_turn_not_yet_during_pending_confirmation_does_not_check_availability():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    _, service = _service_with_availability_mock(booking)

    result = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "not yet",
        confirmation_context=_availability_confirmation_context(),
    )

    assert result is None
    service.get_availability.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_chat_turn_repeated_confirmation_does_not_repeat_availability_lookup():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    _, service = _service_with_availability_mock(booking)
    context = _availability_confirmation_context()

    first_reply, first_metadata = await service.handle_chat_turn(
        booking.conversation_id, None, "okay", confirmation_context=context
    )
    second_reply, second_metadata = await service.handle_chat_turn(
        booking.conversation_id, None, "okay", confirmation_context=context
    )

    assert first_metadata["state"] == "slots_shown"
    assert second_metadata["state"] == "awaiting_slot_selection"
    assert "Please select a time" in second_reply
    service.get_availability.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "expected_state"),
    [
        ("Cancel booking", "cancelled"),
        ("I prefer not to share my personal details", "cancelled_privacy_refusal"),
    ],
)
async def test_handle_chat_turn_confirmation_preserves_cancel_and_privacy_safeguards(
    message,
    expected_state,
):
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    _, service = _service_with_availability_mock(booking)

    _, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        message,
        confirmation_context=_availability_confirmation_context(),
    )

    assert metadata["state"] == expected_state
    service.get_availability.assert_not_awaited()


@pytest.mark.asyncio
async def test_scenario_e_verified_email_allows_availability_without_phone_verification():
    """A verified email is sufficient for availability; phone OTP is not implemented."""
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.name = "Diana Prince"
    booking.email = "diana@themyscira.org"
    booking.company_name = "Themyscira Embassy"
    booking.phone = None
    booking.issue = "Global AI ethics"

    session = AsyncMock()
    _configure_booking_session(session, booking)
    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)


    # Provide phone number -> verified email permits direct availability lookup.
    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "+14155552671"
    )

    assert metadata["state"] == "slots_shown"
    assert "Would you like me to check the currently available appointment times now" not in reply
    assert metadata.get("phone_verified") is not True
    assert booking.state == BookingState.SLOTS_SHOWN.value

    assert metadata.get("phone_verified") is not True
    assert booking.state == BookingState.SLOTS_SHOWN.value
    assert "available times" in reply.lower()



@pytest.mark.asyncio
async def test_scenario_e_ready_for_availability_fetches_and_shows_slots_without_otp():
    """A verified email permits availability without phone OTP verification."""
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.name = "Diana Prince"
    booking.email = "diana@themyscira.org"
    booking.company_name = "Themyscira Embassy"
    booking.phone = "+14155552671"
    booking.issue = "Global AI ethics"

    zone = ZoneInfo("Asia/Kolkata")
    slot_date = datetime.now(zone).date() + timedelta(days=1)
    while slot_date.weekday() >= 5:
        slot_date += timedelta(days=1)
    slot_start = datetime.combine(slot_date, time(10, 0), tzinfo=zone)
    slot_end = slot_start + timedelta(minutes=30)

    session = AsyncMock()
    _configure_booking_session(
        session,
        booking,
        conv_metadata={"phone_verified": False},
    )

    calendar = FakeCalendar()
    service = AppointmentBookingService(session, calendar_provider=calendar)

    # A legacy affirmative can continue the verified booking without phone OTP.
    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "okay",
    )

    assert metadata["state"] == "slots_shown"
    assert metadata.get("phone_verified") is not True
    assert booking.state == BookingState.SLOTS_SHOWN.value
    assert "available times" in reply.lower()


@pytest.mark.asyncio
async def test_calendar_error_handled_without_misreporting_as_otp():
    """CalendarError produces safe fallback and is not misclassified as OTP failure."""
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.name = "Diana Prince"
    booking.email = "diana@themyscira.org"
    booking.company_name = "Themyscira Embassy"
    booking.phone = "+14155552671"
    booking.issue = "Global AI ethics"

    session = AsyncMock()
    _configure_booking_session(session, booking)

    class FailingCalendar:
        def get_timezone(self):
            raise CalendarError("Calendar service down")
        def get_busy_periods(self, start, end):
            raise CalendarError("Calendar service down")

    service = AppointmentBookingService(session, calendar_provider=FailingCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "okay",
        confirmation_context=_availability_confirmation_context(),
    )

    assert metadata["state"] == "calendar_unavailable"
    assert "couldn't check the live calendar" in reply
    assert "verification" not in reply.lower()
    assert "otp" not in reply.lower()


@pytest.mark.asyncio
async def test_email_does_not_gate_collection_when_other_booking_fields_are_missing():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.email = None
    booking.company_name = None
    booking.phone = None
    session = AsyncMock()
    _configure_booking_session(session, booking, email_verified=False)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())
    service.get_availability = AsyncMock()

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id, None, "new@example.com"
    )

    assert "company or organization" in reply.lower()
    assert booking.email == "new@example.com"
    assert metadata["state"] == "collecting_details"
    assert metadata["missing_fields"] == ["company_name", "phone"]
    service.get_availability.assert_not_awaited()


@pytest.mark.asyncio
async def test_changed_email_invalidates_existing_persisted_verification():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    session = AsyncMock()
    verification = _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    await service._collect_details(
        booking,
        "new-address@example.com",
        asked_field="company_name",
    )

    assert booking.email == "new-address@example.com"
    assert verification.email == "john@example.com"
    assert verification.verified_at is None
    assert verification.otp_hash == ""
    assert verification.expires_at <= datetime.now(timezone.utc)


@pytest.mark.asyncio
async def test_company_name_at_company_prompt_is_not_misread_as_phone():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.company_name = None
    booking.phone = None
    session = AsyncMock()
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id, None, "TNT4 Inc"
    )

    assert booking.company_name == "TNT4 Inc"
    assert metadata["state"] == "collecting_details"
    assert "That phone number doesnâ€™t look valid" not in reply
    assert "What phone number can Nav use" in reply


@pytest.mark.asyncio
async def test_company_like_text_at_email_prompt_gets_email_retry_and_is_not_saved_as_company():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.email = None
    booking.company_name = None
    session = AsyncMock()
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id, None, "TNT4 inc"
    )

    assert booking.company_name is None
    assert booking.email is None
    assert reply == AppointmentBookingService.FIELD_RETRY["email"]
    assert metadata["state"] == "collecting_details"


@pytest.mark.asyncio
async def test_company_like_text_at_phone_prompt_gets_phone_retry_and_is_not_saved_as_phone():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.phone = None
    session = AsyncMock()
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id, None, "TNT4 Inc"
    )

    assert booking.phone is None
    assert booking.company_name == "ABC Corp"
    assert "doesn't look like a phone number" in reply
    assert metadata["state"] == "collecting_details"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phone", "expected_fragment", "unexpected_fragment"),
    [
        ("9876543210", "country/isd code", "too short"),
        ("+91 73524 1797", "digit is missing or incorrect", "country/isd code"),
        ("+1 415 555 267111", "too long", "country/isd code"),
    ],
)
async def test_invalid_phone_feedback_matches_validation_failure(phone, expected_fragment, unexpected_fragment):
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.phone = None
    session = AsyncMock()
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        phone,
    )

    assert expected_fragment in reply.lower()
    assert unexpected_fragment not in reply.lower()
    assert booking.phone is None
    assert metadata["state"] == "collecting_details"
    assert metadata["missing_fields"] == ["phone"]


@pytest.mark.asyncio
async def test_invalid_phone_from_combined_details_is_reported_and_other_details_are_kept():
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.name = None
    booking.email = None
    booking.company_name = None
    booking.phone = None
    session = AsyncMock()
    _configure_booking_session(session, booking)
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "Here are my details",
        initial_details={
            "name": "Jane Doe",
            "email": "jane@example.com",
            "company_name": "Example Corp",
            "phone": "+91 73524 1797",
        },
    )

    assert "digit is missing or incorrect" in reply.lower()
    assert "country/isd code" not in reply.lower()
    assert "send your phone number again" in reply.lower()
    assert booking.name == "Jane Doe"
    assert booking.email == "jane@example.com"
    assert booking.company_name == "Example Corp"
    assert booking.phone is None
    assert metadata["state"] == "collecting_details"
    assert metadata["missing_fields"] == ["phone"]


@pytest.mark.asyncio
async def test_privacy_refusal_at_name_prompt():
    """User refuses to provide personal details when asked for name -> cancels workflow and gives direct email."""
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.name = None
    booking.email = None
    booking.company_name = None
    booking.phone = None
    booking.issue = "AI Advisory"

    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session.get.return_value = None
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "I don't want to provide a personal details"
    )

    assert ("prefer not to share your personal details" in reply or "not comfortable providing" in reply or "understand" in reply)
    assert AppointmentBookingService.NAV_DIRECT_EMAIL in reply
    assert "closed the appointment booking request" not in reply
    assert metadata["state"] == "cancelled_privacy_refusal"
    assert booking.state == BookingState.CANCELLED.value
    assert booking.status == BookingStatus.CANCELLED.value


@pytest.mark.asyncio
async def test_privacy_refusal_at_email_prompt_with_typo():
    """User provides name, then refuses personal details at email prompt with typo 'dteails' -> cancels workflow."""
    booking = _booking(state=BookingState.COLLECTING_DETAILS.value)
    booking.name = "Hemant Kumar Sah"
    booking.email = None
    booking.company_name = None
    booking.phone = None
    booking.issue = None

    session = AsyncMock()
    session.execute.return_value = _db_result(booking=booking)
    session.get.return_value = None
    service = AppointmentBookingService(session, calendar_provider=FakeCalendar())

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        "I don't want to provide a personal dteails"
    )

    assert ("prefer not to share your personal details" in reply or "not comfortable providing" in reply or "understand" in reply)
    assert AppointmentBookingService.NAV_DIRECT_EMAIL in reply
    assert "closed the appointment booking request" not in reply
    assert metadata["state"] == "cancelled_privacy_refusal"
    assert booking.state == BookingState.CANCELLED.value
    assert booking.status == BookingStatus.CANCELLED.value


def test_issue_extraction_ignores_connect_with_nav():
    """Ensure 'I want to connect with nav' and 'I want to call nav' are not mistakenly extracted as an issue topic."""
    assert AppointmentBookingService.extract_issue_from_user_message("I want to connect with nav") is None
    assert AppointmentBookingService.extract_issue_from_user_message("I want to call nav") is None
    assert AppointmentBookingService.extract_issue_from_user_message("call nav") is None
    assert AppointmentBookingService.extract_issue_from_user_message("can I speak with nav") is None
    assert AppointmentBookingService.extract_issue_from_user_message("talk to nav") is None
    assert AppointmentBookingService.extract_issue_from_user_message("reach out to nav") is None

    assert AppointmentBookingService.is_pure_contact_request("I want to call nav") is True
    assert AppointmentBookingService.is_pure_contact_request("I want to connect with nav") is True
    assert AppointmentBookingService.is_pure_contact_request("call nav") is True
    assert AppointmentBookingService.is_pure_contact_request("Would you like to book an appointment with Nav?") is True
    # Substantive business topics should NOT be pure contact requests
    assert AppointmentBookingService.is_pure_contact_request("I want to discuss AI strategy with Nav") is False
    assert AppointmentBookingService.is_pure_contact_request("We need help with cloud migration") is False



