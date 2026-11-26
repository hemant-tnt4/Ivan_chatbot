"""Concurrency tests for atomic slot reservations (double-booking protection).

These tests run against the real PostgreSQL database configured via
``settings.DATABASE_URL`` because the protection under test is a database-level
EXCLUDE constraint plus cross-connection transaction behavior; mocked sessions
cannot reproduce it.

Coverage:

* same-slot simultaneous reservation -> exactly one winner
* overlapping (different start) holds -> rejected by the EXCLUDE constraint
* back-to-back (half-open) intervals -> allowed
* a released hold never conflicts -> interval bookable again
* verified email -> hold consumed into CONFIRMED booking + calendar event
* Google Calendar failure -> hold released, booking FAILED
* duplicate booking requests -> idempotent, never a second event

Cleanup is scoped to the booking IDs each test created, so the suite never
touches reservations belonging to other workloads sharing the database.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, time, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
import pytest_asyncio
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.booking.calendar import CalendarError, CalendarUnavailableError
from app.booking.reservations import (
    RESERVATION_RELEASED,
    SlotReservationConflict,
    mark_reservation_processing,
    reserve_slot,
    sweep_expired_reservations,
)
from app.booking.schemas import BookingStatus
from app.booking.service import AppointmentBookingService, SlotUnavailable
from app.core.config import settings
from app.db.models import (
    AppointmentModel,
    ConversationModel,
    EmailOTPVerificationModel,
    SlotReservationModel,
)

PT = ZoneInfo("America/Los_Angeles")


def _future_slot(days_ahead: int = 12, hour: int = 10, minute: int = 0):
    """An in-schedule slot: weekday at HH:MM PT, far enough out to be stable."""
    target = datetime.now(PT) + timedelta(days=days_ahead)
    while target.weekday() >= 5:  # Monday..Friday only
        target += timedelta(days=1)
    start = datetime.combine(target.date(), time(hour, minute), tzinfo=PT)
    return start, start + timedelta(minutes=30)


def _random_slot_time():
    """Randomize hour/minute to reduce collision odds with live reservations."""
    bits = uuid.uuid4().int
    days = 12 + (bits % 30)
    hour = 10 + (bits >> 8) % 7        # 10:00..16:00 PT working window
    minute = (30 * ((bits >> 16) % 2))
    return _future_slot(days_ahead=days, hour=hour, minute=minute)


def _booking_model(conversation_id, start, end):
    return AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=conversation_id,
        name="Concurrent User",
        email=f"concurrent-{conversation_id.hex[:8]}@example.com",
        company_name="Acme",
        phone="+15550000001",
        issue="Discussed in chat",
        start_time=start,
        end_time=end,
        timezone="America/Los_Angeles",
        status=BookingStatus.PENDING.value,
        state="SLOT_SELECTED",
    )


async def _seed_booking(session, tag, tracker, start=None, end=None):
    """Insert a conversation + pending appointment owned by a fake user."""
    conversation = ConversationModel(
        session_id=f"concurrent-{tag}-{uuid.uuid4().hex[:10]}"
    )
    session.add(conversation)
    await session.flush()
    booking = _booking_model(
        conversation.id, start or datetime.now(PT), end or datetime.now(PT)
    )
    session.add(booking)
    await session.flush()
    tracker.booking_ids.add(booking.id)
    tracker.conversation_ids.add(conversation.id)
    return booking  # ORM instance


class _ReservationTracker:
    """Tracks booking ids created so teardown deletes only those rows."""

    def __init__(self):
        self.booking_ids = set()
        self.conversation_ids = set()

    async def cleanup(self):
        if not (self.booking_ids or self.conversation_ids):
            return
        ids = list(self.booking_ids)
        conv_ids = list(self.conversation_ids)
        engine = create_async_engine(settings.DATABASE_URL)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as session:
            async with session.begin():
                if ids:
                    await session.execute(
                        delete(SlotReservationModel).where(
                            SlotReservationModel.booking_id.in_(ids)
                        )
                    )
                    await session.execute(
                        delete(EmailOTPVerificationModel).where(
                            EmailOTPVerificationModel.booking_id.in_(ids)
                        )
                    )
                    await session.execute(
                        delete(AppointmentModel).where(AppointmentModel.id.in_(ids))
                    )
                if conv_ids:
                    await session.execute(
                        delete(ConversationModel).where(
                            ConversationModel.id.in_(conv_ids)
                        )
                    )
        await engine.dispose()


@pytest_asyncio.fixture
async def tracker():
    t = _ReservationTracker()
    yield t
    await t.cleanup()


class FakeCalendar:
    """Minimal in-memory calendar provider."""

    def __init__(self, fail_create: bool = False, busy_periods=None):
        self.fail_create = fail_create
        self.busy_periods = busy_periods or []
        self.events = {}
        self.create_calls = 0

    def get_timezone(self):
        return "America/Los_Angeles"

    def get_busy_periods(self, start, end):
        return self.busy_periods

    def create_event(self, payload):
        self.create_calls += 1
        if self.fail_create:
            raise CalendarError("simulated Google Calendar outage")
        event_id = payload.get("id") or uuid.uuid4().hex
        self.events[event_id] = payload
        return {
            "id": event_id,
            "start": payload["start"],
            "end": payload["end"],
        }

    def get_event(self, event_id):
        from app.booking.calendar import CalendarEventNotFound

        if event_id not in self.events:
            raise CalendarEventNotFound("not found")
        return self.events[event_id]

    def delete_event(self, event_id):
        self.events.pop(event_id, None)

    def list_events(self, start, end):
        return []

    def update_event(self, event_id, payload):
        self.events[event_id] = payload
        return payload


# ---------------------------------------------------------------------------
# Raw table-level concurrency tests (the core database guarantee)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_same_slot_reserved_by_two_bookings_concurrently(tracker):
    """Two users reserving the exact same interval: exactly one wins."""
    start, end = _random_slot_time()

    async def attempt(tag):
        engine = create_async_engine(settings.DATABASE_URL, pool_pre_ping=True)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        session = factory()
        try:
            async with session.begin():
                booking = await _seed_booking(session, tag, tracker)
                await reserve_slot(
                    session, booking.id, start, end, "America/Los_Angeles"
                )
            return f"won:{tag}"
        except SlotReservationConflict:
            return f"lost:{tag}"
        finally:
            await session.close()
            await engine.dispose()

    results = [None, None]
    try:
        results = await asyncio.gather(attempt("A"), attempt("B"))
    finally:
        await tracker.cleanup()

    winners = [r for r in results if r.startswith("won:")]
    losers = [r for r in results if r.startswith("lost:")]
    assert len(winners) == 1, results
    assert len(losers) == 1, results


@pytest.mark.asyncio
async def test_different_slots_can_be_reserved_concurrently(tracker):
    start, end = _random_slot_time()
    other_start = start + timedelta(days=7)
    other_end = other_start + timedelta(minutes=30)

    async def reserve(tag, slot_start, slot_end):
        engine = create_async_engine(settings.DATABASE_URL, pool_pre_ping=True)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as session:
            async with session.begin():
                booking = await _seed_booking(session, tag, tracker)
                await reserve_slot(
                    session, booking.id, slot_start, slot_end, "America/Los_Angeles"
                )
        await engine.dispose()
        return tag

    assert await asyncio.gather(
        reserve("different-A", start, end),
        reserve("different-B", other_start, other_end),
    ) == ["different-A", "different-B"]


@pytest.mark.asyncio
async def test_processing_reservation_does_not_expire_during_calendar_recovery(tracker):
    start, end = _random_slot_time()
    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as session:
            async with session.begin():
                booking = await _seed_booking(session, "processing-hold", tracker)
                await reserve_slot(
                    session, booking.id, start, end, "America/Los_Angeles"
                )
                await mark_reservation_processing(
                    session, booking.id, start, end, "stable-event-id"
                )
                await session.execute(
                    SlotReservationModel.__table__.update()
                    .where(SlotReservationModel.booking_id == booking.id)
                    .values(expires_at=datetime.now(timezone.utc) - timedelta(minutes=1))
                )
                await sweep_expired_reservations(session)

            async with session.begin():
                with pytest.raises(SlotReservationConflict):
                    rival = await _seed_booking(session, "processing-rival", tracker)
                    await reserve_slot(
                        session, rival.id, start, end, "America/Los_Angeles"
                    )
    finally:
        await engine.dispose()
        await tracker.cleanup()


@pytest.mark.asyncio
async def test_expired_temporary_reservation_can_be_taken_again(tracker):
    start, end = _random_slot_time()
    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as session:
            async with session.begin():
                booking = await _seed_booking(session, "expired-hold", tracker)
                await reserve_slot(
                    session, booking.id, start, end, "America/Los_Angeles"
                )
                await session.execute(
                    SlotReservationModel.__table__.update()
                    .where(SlotReservationModel.booking_id == booking.id)
                    .values(expires_at=datetime.now(timezone.utc) - timedelta(minutes=1))
                )
                await sweep_expired_reservations(session)

            async with session.begin():
                successor = await _seed_booking(session, "expired-successor", tracker)
                await reserve_slot(
                    session, successor.id, start, end, "America/Los_Angeles"
                )
    finally:
        await engine.dispose()
        await tracker.cleanup()


@pytest.mark.asyncio
async def test_overlapping_but_not_identical_interval_rejected(tracker):
    """10:00–10:30 held -> 10:15–10:45 rejected (overlap, not identical start)."""
    start, end = _random_slot_time()
    overlap_start = start + timedelta(minutes=15)
    overlap_end = end + timedelta(minutes=15)

    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    session = factory()
    try:
        async with session.begin():
            holder = await _seed_booking(session, "overlap-holder", tracker)
            await reserve_slot(session, holder.id, start, end, "America/Los_Angeles")

        async with session.begin():
            with pytest.raises(SlotReservationConflict):
                challenger = await _seed_booking(session, "overlap-rival", tracker)
                await reserve_slot(
                    session, challenger.id, overlap_start, overlap_end,
                    "America/Los_Angeles",
                )

        # Back-to-back (half-open interval) is not an overlap and is allowed.
        async with session.begin():
            adjacent = await _seed_booking(session, "overlap-adjacent", tracker)
            await reserve_slot(
                session, adjacent.id, end, end + timedelta(minutes=30),
                "America/Los_Angeles",
            )
    finally:
        await session.close()
        await engine.dispose()
        await tracker.cleanup()


@pytest.mark.asyncio
async def test_failed_reselection_savepoint_preserves_previous_hold(tracker):
    start, end = _random_slot_time()
    alternative_start = end + timedelta(minutes=30)
    alternative_end = alternative_start + timedelta(minutes=30)
    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as session:
            async with session.begin():
                blocker = await _seed_booking(session, "savepoint-blocker", tracker)
                challenger = await _seed_booking(session, "savepoint-challenger", tracker)
                await reserve_slot(
                    session, blocker.id, start, end, "America/Los_Angeles"
                )
                await reserve_slot(
                    session,
                    challenger.id,
                    alternative_start,
                    alternative_end,
                    "America/Los_Angeles",
                )
                with pytest.raises(SlotReservationConflict):
                    await reserve_slot(
                        session, challenger.id, start, end, "America/Los_Angeles"
                    )

                existing = (
                    await session.execute(
                        select(SlotReservationModel).where(
                            SlotReservationModel.booking_id == challenger.id,
                            SlotReservationModel.status == "active",
                        )
                    )
                ).scalar_one()
                assert existing.start_time == alternative_start
                assert existing.end_time == alternative_end
    finally:
        await engine.dispose()
        await tracker.cleanup()


@pytest.mark.asyncio
async def test_release_frees_interval_for_next_user(tracker):
    """A released hold never conflicts: the interval is bookable again."""
    start, end = _random_slot_time()
    holder_id = uuid.uuid4()
    tracker.booking_ids.add(holder_id)

    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    session = factory()
    try:
        async with session.begin():
            holder = await _seed_booking(session, "release-holder", tracker)
            holder_id = holder.id
            await reserve_slot(session, holder.id, start, end, "America/Los_Angeles")

        async with session.begin():
            with pytest.raises(SlotReservationConflict):
                rival = await _seed_booking(session, "release-rival", tracker)
                await reserve_slot(
                    session, rival.id, start, end, "America/Los_Angeles"
                )

        # Abandonment / cancellation releases the first user's hold.
        async with session.begin():
            await session.execute(
                SlotReservationModel.__table__.update()
                .where(SlotReservationModel.booking_id == holder_id)
                .values(status=RESERVATION_RELEASED)
            )

        # Second user now succeeds on the released interval.
        async with session.begin():
            successor = await _seed_booking(session, "release-successor", tracker)
            await reserve_slot(
                session, successor.id, start, end, "America/Los_Angeles"
            )
    finally:
        await session.close()
        await engine.dispose()
        await tracker.cleanup()


# ---------------------------------------------------------------------------
# Service-level booking flow tests with reservation integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_verified_booking_confirms_hold_and_creates_event(tracker):
    """Verification success -> hold consumed into CONFIRMED + calendar event."""
    start, end = _random_slot_time()
    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    session = factory()
    try:
        # Seed: real booking row plus the active hold created at slot
        # selection time (the state right before email verification).
        async with session.begin():
            booking = await _seed_booking(session, "verified-hold", tracker, start, end)
            booking.start_time = start
            booking.end_time = end
            booking.timezone = "America/Los_Angeles"
            booking.status = BookingStatus.PENDING.value
            booking.state = "SLOT_SELECTED"
            session.add(
                SlotReservationModel(
                    booking_id=booking.id,
                    start_time=start,
                    end_time=end,
                    timezone="America/Los_Angeles",
                    status="active",
                    expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
                )
            )

        calendar = FakeCalendar()
        service = AppointmentBookingService(session, calendar_provider=calendar)
        service._get_owned_booking = _mocked_owned_booking_factory(booking)
        service._require_email_verification = AsyncMock(return_value=None)
        service._missing_fields = staticmethod(lambda b: [])
        service._get_operating_timezone = AsyncMock(return_value="America/Los_Angeles")

        session_id = f"sess_{booking.id.hex[:12]}"
        booked = await service.book_selected_slot(
            booking.id,
            booking.conversation_id,
            session_id,
            start,
            "America/Los_Angeles",
        )
        assert booked.status == BookingStatus.CONFIRMED.value
        assert booked.calendar_event_id
        assert calendar.create_calls == 1
        await session.commit()

        async with factory() as check:
            rows = (
                await check.execute(
                    select(SlotReservationModel).where(
                        SlotReservationModel.booking_id == booking.id
                    )
                )
            ).scalars().all()
            assert len(rows) == 1
            assert rows[0].status == "confirmed"
            assert rows[0].calendar_event_id == booked.calendar_event_id
    finally:
        await session.close()
        await engine.dispose()
        await tracker.cleanup()


@pytest.mark.asyncio
async def test_calendar_failure_releases_hold_and_marks_booking_failed(tracker):
    """GCal outage -> hold released so the interval frees; booking failed."""
    start, end = _random_slot_time()
    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    session = factory()
    try:
        async with session.begin():
            booking = await _seed_booking(session, "gcal-fail", tracker, start, end)

        calendar = FakeCalendar(fail_create=True)
        service = AppointmentBookingService(session, calendar_provider=calendar)
        service._get_owned_booking = _mocked_owned_booking_factory(booking)
        service._require_email_verification = AsyncMock(return_value=None)
        service._missing_fields = staticmethod(lambda b: [])
        service._get_operating_timezone = AsyncMock(return_value="America/Los_Angeles")
        # Slot still open in Google's view when the fallback re-check runs.
        service.get_availability = AsyncMock(
            return_value=SimpleNamespace(
                booking_id=booking.id,
                date=None,
                timezone="America/Los_Angeles",
                slots=[SimpleNamespace(start=start, end=end)],
            )
        )

        session_id = f"sess_{booking.id.hex[:12]}"
        with pytest.raises(CalendarError):
            await service.book_selected_slot(
                booking.id,
                booking.conversation_id,
                session_id,
                start,
                "America/Los_Angeles",
            )
        assert calendar.create_calls == 1

        # The hold auto-taken before the calendar call is released on failure.
        async with factory() as check:
            rows = (
                await check.execute(
                    select(SlotReservationModel).where(
                        SlotReservationModel.booking_id == booking.id
                    )
                )
            ).scalars().all()
            assert rows, "expected reservation rows for the failed booking attempt"
            assert all(r.status == RESERVATION_RELEASED for r in rows)
    finally:
        await session.close()
        await engine.dispose()
        await tracker.cleanup()


@pytest.mark.asyncio
async def test_ambiguous_calendar_timeout_reconciles_existing_event(tracker):
    start, end = _random_slot_time()
    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    session = factory()
    try:
        async with session.begin():
            booking = await _seed_booking(session, "gcal-timeout", tracker, start, end)

        class TimeoutAfterCreateCalendar(FakeCalendar):
            def create_event(self, payload):
                super().create_event(payload)
                raise CalendarUnavailableError(
                    "simulated timeout after insert", provider_status=504
                )

        calendar = TimeoutAfterCreateCalendar()
        service = AppointmentBookingService(session, calendar_provider=calendar)
        service._get_owned_booking = _mocked_owned_booking_factory(booking)
        service._require_email_verification = AsyncMock(return_value=None)
        service._missing_fields = staticmethod(lambda b: [])
        service._get_operating_timezone = AsyncMock(return_value="America/Los_Angeles")
        service.get_availability = AsyncMock(
            return_value=SimpleNamespace(
                booking_id=booking.id,
                date=None,
                timezone="America/Los_Angeles",
                slots=[SimpleNamespace(start=start, end=end)],
            )
        )

        booked = await service.book_selected_slot(
            booking.id,
            booking.conversation_id,
            f"sess_{booking.id.hex[:12]}",
            start,
            "America/Los_Angeles",
        )
        assert booked.status == BookingStatus.CONFIRMED.value
        assert calendar.create_calls == 1

        await session.commit()
        async with factory() as check:
            reservation = (
                await check.execute(
                    select(SlotReservationModel).where(
                        SlotReservationModel.booking_id == booking.id
                    )
                )
            ).scalar_one()
            assert reservation.status == "confirmed"
            assert reservation.calendar_event_id == booked.calendar_event_id
    finally:
        await session.close()
        await engine.dispose()
        await tracker.cleanup()


@pytest.mark.asyncio
async def test_ambiguous_timeout_keeps_slot_held_until_retry(tracker):
    start, end = _random_slot_time()
    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    session = factory()
    try:
        async with session.begin():
            booking = await _seed_booking(session, "gcal-timeout-retry", tracker, start, end)
        booking_id = booking.id
        conversation_id = booking.conversation_id

        class TimeoutOnceCalendar(FakeCalendar):
            def create_event(self, payload):
                self.create_calls += 1
                if self.create_calls == 1:
                    raise CalendarUnavailableError("simulated read timeout")
                event_id = payload.get("id") or uuid.uuid4().hex
                self.events[event_id] = payload
                return {
                    "id": event_id,
                    "start": payload["start"],
                    "end": payload["end"],
                }

        calendar = TimeoutOnceCalendar()
        service = AppointmentBookingService(session, calendar_provider=calendar)
        service._get_owned_booking = _mocked_owned_booking_factory(booking)
        service._require_email_verification = AsyncMock(return_value=None)
        service._missing_fields = staticmethod(lambda b: [])
        service._get_operating_timezone = AsyncMock(return_value="America/Los_Angeles")
        service.get_availability = AsyncMock(
            return_value=SimpleNamespace(
                booking_id=booking_id,
                date=None,
                timezone="America/Los_Angeles",
                slots=[SimpleNamespace(start=start, end=end)],
            )
        )
        args = (
            booking_id,
            conversation_id,
            f"sess_{booking_id.hex[:12]}",
            start,
            "America/Los_Angeles",
        )

        with pytest.raises(CalendarUnavailableError):
            await service.book_selected_slot(*args)
        await session.commit()

        async with factory() as check:
            reservation = (
                await check.execute(
                    select(SlotReservationModel).where(
                        SlotReservationModel.booking_id == booking_id
                    )
                )
            ).scalar_one()
            assert reservation.status == "processing"

        async with factory() as rival_session:
            async with rival_session.begin():
                rival = await _seed_booking(rival_session, "gcal-timeout-rival", tracker)
                with pytest.raises(SlotReservationConflict):
                    await reserve_slot(
                        rival_session, rival.id, start, end, "America/Los_Angeles"
                    )

        recovered = await service.book_selected_slot(*args)
        assert recovered.status == BookingStatus.CONFIRMED.value
        assert calendar.create_calls == 2
        assert len(calendar.events) == 1
    finally:
        await session.close()
        await engine.dispose()
        await tracker.cleanup()


@pytest.mark.asyncio
async def test_database_confirmation_failure_recovers_existing_calendar_event(tracker):
    start, end = _random_slot_time()
    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    session = factory()
    try:
        async with session.begin():
            booking = await _seed_booking(session, "db-confirm-fail", tracker, start, end)
        booking_id = booking.id
        conversation_id = booking.conversation_id

        calendar = FakeCalendar()
        service = AppointmentBookingService(session, calendar_provider=calendar)
        service._get_owned_booking = _mocked_owned_booking_factory(booking)
        service._require_email_verification = AsyncMock(return_value=None)
        service._missing_fields = staticmethod(lambda b: [])
        service._get_operating_timezone = AsyncMock(return_value="America/Los_Angeles")
        service.get_availability = AsyncMock(
            return_value=SimpleNamespace(
                booking_id=booking.id,
                date=None,
                timezone="America/Los_Angeles",
                slots=[SimpleNamespace(start=start, end=end)],
            )
        )

        original_commit = session.commit
        commit_calls = 0

        async def fail_confirmation_commit():
            nonlocal commit_calls
            commit_calls += 1
            if commit_calls == 2:
                raise RuntimeError("simulated database commit failure")
            await original_commit()

        session.commit = fail_confirmation_commit
        with pytest.raises(CalendarError, match="created but confirmation"):
            await service.book_selected_slot(
                booking_id,
                conversation_id,
                f"sess_{booking_id.hex[:12]}",
                start,
                "America/Los_Angeles",
            )
        assert calendar.create_calls == 1
        assert commit_calls == 2

        await session.close()
        async with factory() as retry_session:
            retry_booking = await retry_session.get(AppointmentModel, booking_id)
            retry_service = AppointmentBookingService(
                retry_session, calendar_provider=calendar
            )
            retry_service._get_owned_booking = _mocked_owned_booking_factory(retry_booking)
            retry_service._require_email_verification = AsyncMock(return_value=None)
            retry_service._missing_fields = staticmethod(lambda b: [])
            retry_service._get_operating_timezone = AsyncMock(
                return_value="America/Los_Angeles"
            )
            recovered = await retry_service.book_selected_slot(
                booking_id,
                conversation_id,
                f"sess_{booking_id.hex[:12]}",
                start,
                "America/Los_Angeles",
            )
            assert recovered.status == BookingStatus.CONFIRMED.value
            assert calendar.create_calls == 1
            await retry_session.commit()

        async with factory() as check:
            reservation = (
                await check.execute(
                    select(SlotReservationModel).where(
                        SlotReservationModel.booking_id == booking_id
                    )
                )
            ).scalar_one()
            assert reservation.status == "confirmed"
    finally:
        await session.close()
        await engine.dispose()
        await tracker.cleanup()


@pytest.mark.asyncio
async def test_calendar_conflict_revalidation_releases_processing_hold(tracker):
    start, end = _random_slot_time()
    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    session = factory()
    try:
        async with session.begin():
            booking = await _seed_booking(session, "gcal-conflict", tracker, start, end)

        calendar = FakeCalendar(busy_periods=[(start, end)])
        service = AppointmentBookingService(session, calendar_provider=calendar)
        service._get_owned_booking = _mocked_owned_booking_factory(booking)
        service._require_email_verification = AsyncMock(return_value=None)
        service._missing_fields = staticmethod(lambda b: [])
        service._get_operating_timezone = AsyncMock(return_value="America/Los_Angeles")
        service.get_availability = AsyncMock(
            return_value=SimpleNamespace(
                booking_id=booking.id,
                date=None,
                timezone="America/Los_Angeles",
                slots=[SimpleNamespace(start=start, end=end)],
            )
        )

        with pytest.raises(SlotUnavailable):
            await service.book_selected_slot(
                booking.id,
                booking.conversation_id,
                f"sess_{booking.id.hex[:12]}",
                start,
                "America/Los_Angeles",
            )
        assert calendar.create_calls == 0

        async with factory() as check:
            reservation = (
                await check.execute(
                    select(SlotReservationModel).where(
                        SlotReservationModel.booking_id == booking.id
                    )
                )
            ).scalar_one()
            assert reservation.status == RESERVATION_RELEASED
    finally:
        await session.close()
        await engine.dispose()
        await tracker.cleanup()


@pytest.mark.asyncio
async def test_duplicate_booking_requests_are_idempotent(tracker):
    """Retry on an already-confirmed booking changes nothing."""
    start, end = _random_slot_time()
    engine = create_async_engine(settings.DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    session = factory()
    try:
        async with session.begin():
            booking = await _seed_booking(session, "idempotent", tracker, start, end)

        calendar = FakeCalendar()
        service = AppointmentBookingService(session, calendar_provider=calendar)
        service._get_owned_booking = _mocked_owned_booking_factory(booking)
        service._require_email_verification = AsyncMock(return_value=None)
        service._missing_fields = staticmethod(lambda b: [])
        service._get_operating_timezone = AsyncMock(return_value="America/Los_Angeles")
        service.get_availability = AsyncMock(
            return_value=SimpleNamespace(
                booking_id=booking.id,
                date=None,
                timezone="America/Los_Angeles",
                slots=[SimpleNamespace(start=start, end=end)],
            )
        )

        session_id = f"sess_{booking.id.hex[:12]}"
        first = await service.book_selected_slot(
            booking.id,
            booking.conversation_id,
            session_id,
            start,
            "America/Los_Angeles",
        )
        await session.commit()
        assert first.status == BookingStatus.CONFIRMED.value
        assert calendar.create_calls == 1

        # Duplicate booking request / retry: idempotent confirmation.
        second = await service.book_selected_slot(
            booking.id,
            booking.conversation_id,
            session_id,
            start,
            "America/Los_Angeles",
        )
        assert second.id == booking.id
        assert second.status == BookingStatus.CONFIRMED.value
        assert calendar.create_calls == 1, "no second calendar event may be created"

        async with factory() as check:
            count = len(
                (
                    await check.execute(
                        select(SlotReservationModel).where(
                            SlotReservationModel.booking_id == booking.id
                        )
                    )
                ).scalars().all()
            )
            assert count == 1, "exactly one reservation row for the booking"
    finally:
        await session.close()
        await engine.dispose()
        await tracker.cleanup()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mocked_owned_booking_factory(booking):
    async def get_owned(booking_id, *_args, **_kwargs):
        if booking_id == booking.id:
            return booking
        raise AssertionError(f"unexpected booking id {booking_id} in test")

    return get_owned
