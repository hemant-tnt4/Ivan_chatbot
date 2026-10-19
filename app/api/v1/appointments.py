"""Authenticated API for real Google Calendar appointment booking."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, Security, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.dependencies import require_api_key
from app.booking.calendar import (
    CalendarAuthorizationError,
    CalendarError,
    CalendarNotConfigured,
    CalendarRateLimitError,
)
from app.booking.schemas import (
    AppointmentAvailability,
    AppointmentResponse,
    AppointmentStartResponse,
    BookAppointmentRequest,
    CancelAppointmentRequest,
    GetAvailabilityRequest,
    RescheduleAppointmentRequest,
    StartAppointmentRequest,
)
from app.booking.service import (
    AppointmentBookingService,
    BookingNotFound,
    InvalidBookingRequest,
    SlotUnavailable,
)
from app.conversation.guest_sessions import GuestSessionService
from app.conversation.service import ConversationContextService
from app.core.logging import logger
from app.db.session import get_db_session

router = APIRouter(prefix="/appointments", tags=["Appointments"])


def _calendar_unavailable(error: CalendarError) -> HTTPException:
    if isinstance(error, CalendarNotConfigured):
        message = "Appointment scheduling is not configured yet."
    elif isinstance(error, CalendarAuthorizationError):
        message = "The appointment calendar is unavailable. Please contact support."
    elif isinstance(error, CalendarRateLimitError):
        message = "The appointment calendar is busy. Please retry shortly."
    else:
        message = "The appointment calendar is temporarily unavailable."
    return HTTPException(status_code=503, detail=message)


@router.post(
    "/start",
    response_model=AppointmentStartResponse,
    dependencies=[Security(require_api_key)]
)
async def start_appointment(
    request: StartAppointmentRequest,
    db: AsyncSession = Depends(get_db_session)
):
    guest_session = await GuestSessionService(db).resolve(request.session_id)
    conversation_service = ConversationContextService(db)
    if request.conversation_id is not None:
        context = await conversation_service.get_conversation_context(
            str(request.conversation_id)
        )
        if (
            context is None
            or context.owner_session_hash != guest_session.token_hash
        ):
            raise HTTPException(status_code=403, detail="Conversation not accessible.")
    else:
        context = await conversation_service.get_or_create_conversation_context(
            guest_session.session_id,
            owner_session_hash=guest_session.token_hash
        )
        if context.owner_session_hash != guest_session.token_hash:
            raise HTTPException(status_code=403, detail="Conversation not accessible.")

    try:
        booking = await AppointmentBookingService(db).start_booking(
            uuid.UUID(context.conversation_id),
            request
        )
        return AppointmentStartResponse(
            booking_id=booking.id,
            conversation_id=uuid.UUID(context.conversation_id),
            session_id=guest_session.session_id,
            state=booking.state
        )
    except InvalidBookingRequest as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/availability",
    response_model=AppointmentAvailability,
    dependencies=[Security(require_api_key)]
)
async def get_availability(
    request: GetAvailabilityRequest,
    db: AsyncSession = Depends(get_db_session)
):
    service = AppointmentBookingService(db)
    try:
        return await service.get_availability(
            request.booking_id,
            request.conversation_id,
            requested_date=request.date,
            session_id=request.session_id
        )
    except BookingNotFound as exc:
        raise HTTPException(status_code=404, detail="Booking not found.") from exc
    except InvalidBookingRequest as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except CalendarError as exc:
        if isinstance(exc, CalendarAuthorizationError):
            logger.warning(
                "Appointment availability lookup failed: %s "
                "(Google status=%s code=%s message=%s reason=%s)",
                type(exc).__name__,
                exc.provider_status,
                exc.provider_code,
                exc.provider_message,
                exc.provider_reason
            )
        else:
            logger.warning(
                "Appointment availability lookup failed: %s",
                type(exc).__name__
            )
        raise _calendar_unavailable(exc) from exc


@router.post(
    "/book",
    response_model=AppointmentResponse,
    dependencies=[Security(require_api_key)]
)
async def book_appointment(
    request: BookAppointmentRequest,
    db: AsyncSession = Depends(get_db_session)
):
    service = AppointmentBookingService(db)
    try:
        booking = await service.book_selected_slot(
            request.booking_id,
            request.conversation_id,
            request.session_id,
            request.start_time,
            request.timezone
        )
        return AppointmentResponse.model_validate(booking)
    except BookingNotFound as exc:
        raise HTTPException(status_code=404, detail="Booking not found.") from exc
    except InvalidBookingRequest as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except SlotUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "slot_unavailable",
                "timezone": exc.availability.timezone,
                "date": (
                    exc.availability.date.isoformat()
                    if exc.availability.date else None
                ),
                "available_slots": [
                    slot.model_dump(mode="json")
                    for slot in exc.availability.slots
                ]
            }
        ) from exc
    except CalendarError as exc:
        logger.warning("Appointment confirmation failed: %s", type(exc).__name__)
        raise _calendar_unavailable(exc) from exc


@router.post(
    "/reschedule",
    response_model=AppointmentResponse,
    dependencies=[Security(require_api_key)]
)
async def reschedule_appointment(
    request: RescheduleAppointmentRequest,
    db: AsyncSession = Depends(get_db_session)
):
    try:
        booking = await AppointmentBookingService(db).reschedule_booking(
            request.booking_id,
            request.conversation_id,
            request.session_id,
            request.start_time
        )
        return AppointmentResponse.model_validate(booking)
    except BookingNotFound as exc:
        raise HTTPException(status_code=404, detail="Booking not found.") from exc
    except InvalidBookingRequest as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except CalendarError as exc:
        logger.warning("Appointment reschedule failed: %s", type(exc).__name__)
        raise _calendar_unavailable(exc) from exc


@router.post(
    "/cancel",
    response_model=AppointmentResponse,
    dependencies=[Security(require_api_key)]
)
async def cancel_appointment(
    request: CancelAppointmentRequest,
    db: AsyncSession = Depends(get_db_session)
):
    try:
        booking = await AppointmentBookingService(db).cancel_booking(
            request.booking_id,
            request.conversation_id,
            request.session_id
        )
        return AppointmentResponse.model_validate(booking)
    except BookingNotFound as exc:
        raise HTTPException(status_code=404, detail="Booking not found.") from exc
    except InvalidBookingRequest as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except CalendarError as exc:
        logger.warning("Appointment cancellation failed: %s", type(exc).__name__)
        raise _calendar_unavailable(exc) from exc
