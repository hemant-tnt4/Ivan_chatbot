"""Transactional slot reservations preventing concurrent double booking.

The ``slot_reservations`` table carries a Postgres EXCLUDE constraint:

    EXCLUDE USING gist (tstzrange(start_time, end_time, '[)') WITH &&)
    WHERE (status IN ('active', 'processing', 'confirmed'))

PostgreSQL itself rejects any second active, processing, or confirmed reservation overlapping
in time, independent of application-level checks.  A reservation is created the
moment a user selects a slot, is held while email verification runs, and moved
to ``processing`` before calling Google Calendar. Processing reservations do
not expire while the result is uncertain; they become ``confirmed`` after
reconciliation or are released after a definitive failure.
"""

from datetime import datetime, timedelta, timezone
from typing import List, Optional, Sequence, Tuple

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import logger
from app.db.models import SlotReservationModel

# Status values used by the DB exclusion predicate — keep in sync with the
# CHECK constraint and the EXCLUDE index predicate on slot_reservations.
RESERVATION_ACTIVE = "active"
RESERVATION_PROCESSING = "processing"
RESERVATION_CONFIRMED = "confirmed"
RESERVATION_RELEASED = "released"
RESERVATION_EXPIRED = "expired"
EXCLUSIVE_STATUSES: Tuple[str, ...] = (
    RESERVATION_ACTIVE, RESERVATION_PROCESSING, RESERVATION_CONFIRMED
)

DEFAULT_EXPIRY_SECONDS = 300


class SlotReservationConflict(Exception):
    """Raised when PostgreSQL rejected an overlapping active reservation."""


def _expiry_from(expires_in_seconds: Optional[int]) -> int:
    if expires_in_seconds is None:
        return DEFAULT_EXPIRY_SECONDS
    return max(1, int(expires_in_seconds))


async def sweep_expired_reservations(session: AsyncSession) -> None:
    """Lazily expire holds whose TTL elapsed (abandoned verifications etc.)."""
    await session.execute(
        update(SlotReservationModel)
        .where(
            SlotReservationModel.status == RESERVATION_ACTIVE,
            SlotReservationModel.expires_at <= func.now(),
        )
        .values(
            status=RESERVATION_EXPIRED,
            updated_at=func.now(),
        )
    )


async def release_reservations(
    session: AsyncSession,
    booking_id,
    include_confirmed: bool = False,
    include_processing: bool = False,
) -> None:
    """Release holds for a booking (e.g. cancelled / abandoned re-selection)."""
    statuses = (
        EXCLUSIVE_STATUSES
        if include_confirmed
        else (
            (RESERVATION_ACTIVE, RESERVATION_PROCESSING)
            if include_processing
            else (RESERVATION_ACTIVE,)
        )
    )
    await session.execute(
        update(SlotReservationModel)
        .where(
            SlotReservationModel.booking_id == booking_id,
            SlotReservationModel.status.in_(statuses),
        )
        .values(
            status=RESERVATION_RELEASED,
            updated_at=func.now(),
        )
    )


async def reserve_slot(
    session: AsyncSession,
    booking_id,
    start_time: datetime,
    end_time: datetime,
    timezone_name: Optional[str],
    expires_in_seconds: Optional[int] = None,
    replace_confirmed: bool = False,
) -> SlotReservationModel:
    """Atomically take the interval for a booking.

    Runs inside a savepoint so an exclusion-constraint rejection (another
    booking already holds an overlapping active/confirmed reservation) raises
    :class:`SlotReservationConflict` without poisoning the caller's
    transaction.  The caller is responsible for committing.
    """
    await sweep_expired_reservations(session)
    reservation = SlotReservationModel(
        booking_id=booking_id,
        start_time=start_time,
        end_time=end_time,
        timezone=timezone_name,
        status=RESERVATION_ACTIVE,
        expires_at=datetime.now(timezone.utc)
        + timedelta(seconds=_expiry_from(expires_in_seconds)),
    )
    try:
        async with session.begin_nested():
            # Replace a previous hold inside the savepoint. If the new interval
            # conflicts, rolling back the savepoint restores the old hold too.
            await release_reservations(
                session, booking_id, include_confirmed=replace_confirmed
            )
            session.add(reservation)
            await session.flush()
    except IntegrityError as exc:
        # PostgreSQL rejected the overlap (EXCLUDE constraint) or the row was
        # otherwise invalid; the savepoint is rolled back automatically.
        logger.info(
            "Slot reservation rejected for booking_id=%s interval=%s..%s (%s)",
            booking_id, start_time, end_time, exc.orig,
        )
        raise SlotReservationConflict() from exc
    return reservation


async def get_consumable_reservation(
    session: AsyncSession,
    booking_id,
    start_time: datetime,
    end_time: datetime,
) -> Optional[SlotReservationModel]:
    """Return the booking's still-valid active hold covering the interval."""
    await sweep_expired_reservations(session)
    result = await session.execute(
        select(SlotReservationModel)
        .where(
            SlotReservationModel.booking_id == booking_id,
            SlotReservationModel.status.in_((RESERVATION_ACTIVE, RESERVATION_PROCESSING)),
            SlotReservationModel.start_time <= start_time,
            SlotReservationModel.end_time >= end_time,
        )
        .order_by(SlotReservationModel.created_at.desc())
        .limit(1)
    )
    reservation = result.scalars().first()
    if not isinstance(reservation, SlotReservationModel):
        return None
    return reservation


async def confirm_reservation(
    session: AsyncSession,
    booking_id,
    calendar_event_id: Optional[str] = None,
) -> None:
    """Mark the booking's active hold as confirmed (calendar event created)."""
    values: dict = {"status": RESERVATION_CONFIRMED, "updated_at": func.now()}
    if calendar_event_id:
        values["calendar_event_id"] = calendar_event_id
    await session.execute(
        update(SlotReservationModel)
        .where(
            SlotReservationModel.booking_id == booking_id,
            SlotReservationModel.status.in_((RESERVATION_ACTIVE, RESERVATION_PROCESSING)),
        )
        .values(**values)
    )


async def mark_reservation_processing(
    session: AsyncSession,
    booking_id,
    start_time: datetime,
    end_time: datetime,
    calendar_event_id: Optional[str] = None,
) -> bool:
    """Make a selected hold non-expiring while Calendar creation is uncertain."""
    values: dict = {"status": RESERVATION_PROCESSING, "updated_at": func.now()}
    if calendar_event_id:
        values["calendar_event_id"] = calendar_event_id
    result = await session.execute(
        update(SlotReservationModel)
        .where(
            SlotReservationModel.booking_id == booking_id,
            SlotReservationModel.status == RESERVATION_ACTIVE,
            SlotReservationModel.start_time == start_time,
            SlotReservationModel.end_time == end_time,
        )
        .values(**values)
    )
    return bool(result.rowcount)


async def confirm_reservation_starting_at(
    session: AsyncSession,
    booking_id,
    start_time: datetime,
    calendar_event_id: Optional[str] = None,
) -> None:
    """Mark holds starting exactly at ``start_time`` as confirmed (reschedule)."""
    values: dict = {"status": RESERVATION_CONFIRMED, "updated_at": func.now()}
    if calendar_event_id:
        values["calendar_event_id"] = calendar_event_id
    await session.execute(
        update(SlotReservationModel)
        .where(
            SlotReservationModel.booking_id == booking_id,
            SlotReservationModel.status == RESERVATION_ACTIVE,
            SlotReservationModel.start_time == start_time,
        )
        .values(**values)
    )


async def activate_reservation (
    session: AsyncSession,
    booking_id,
    start_time: datetime,
    end_time: datetime,
    timezone_name: Optional[str],
    calendar_event_id: Optional[str] = None,
    expires_in_seconds: Optional[int] = None,
) -> bool:
    """Best-effort insert of a CONFIRMED reservation (deferred holds).

    Used when an appointment is finalized without a prior temporary hold
    (e.g. legacy rows) so the DB still enforces non-overlap going forward.
    Returns True when the row was inserted.
    """
    reservation = SlotReservationModel(
        booking_id=booking_id,
        start_time=start_time,
        end_time=end_time,
        timezone=timezone_name,
        status=RESERVATION_CONFIRMED,
        expires_at=datetime.now(timezone.utc)
        + timedelta(seconds=_expiry_from(expires_in_seconds)),
        calendar_event_id=calendar_event_id,
    )
    try:
        async with session.begin_nested():
            session.add(reservation)
            await session.flush()
    except IntegrityError:
        # Already covered by another reservation/hold — nothing to do; the
        # booking itself remains confirmed and idempotent.
        return False
    return True


def intervals_overlap(
    start_a: datetime, end_a: datetime, start_b: datetime, end_b: datetime
) -> bool:
    """Half-open interval overlap: back-to-back intervals do NOT overlap."""
    return start_a < end_b and start_b < end_a


async def reserved_ranges(
    session: AsyncSession,
    window_start: datetime,
    window_end: datetime,
    exclude_booking_id=None,
) -> List[Tuple[datetime, datetime]]:
    """Active/confirmed reservation intervals intersecting the window."""
    conditions = [
        SlotReservationModel.status.in_(EXCLUSIVE_STATUSES),
        SlotReservationModel.start_time < window_end,
        SlotReservationModel.end_time > window_start,
    ]
    if exclude_booking_id is not None:
        conditions.append(SlotReservationModel.booking_id != exclude_booking_id)
    result = await session.execute(
        select(
            SlotReservationModel.start_time,
            SlotReservationModel.end_time,
        ).where(*conditions)
    )
    ranges: List[Tuple[datetime, datetime]] = []
    for row in result.all():
        row_start, row_end = row[0], row[1]
        if isinstance(row_start, datetime) and isinstance(row_end, datetime):
            ranges.append((row_start, row_end))
    return ranges
