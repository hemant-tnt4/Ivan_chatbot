from datetime import date as Date
from datetime import datetime
from enum import StrEnum
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class BookingStatus(StrEnum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class BookingState(StrEnum):
    BOOKING_REQUESTED = "BOOKING_REQUESTED"
    COLLECTING_DETAILS = "COLLECTING_DETAILS"
    EMAIL_VERIFICATION_PENDING = "EMAIL_VERIFICATION_PENDING"
    READY_FOR_AVAILABILITY = "READY_FOR_AVAILABILITY"
    SLOTS_SHOWN = "SLOTS_SHOWN"
    SLOT_SELECTED = "SLOT_SELECTED"
    BOOKING_IN_PROGRESS = "BOOKING_IN_PROGRESS"
    BOOKED = "BOOKED"
    BOOKING_FAILED = "BOOKING_FAILED"
    CANCELLED = "CANCELLED"


class BookingResponseCategory(StrEnum):
    PROVIDED_DETAIL = "provided_detail"
    PRIVACY_REFUSAL = "privacy_refusal"
    SKIP_REQUEST = "skip_request"
    CLARIFICATION_REQUEST = "clarification_request"
    BOOKING_CANCELLATION = "booking_cancellation"
    UNRELATED_OR_AMBIGUOUS = "unrelated_or_ambiguous"


class AppointmentSlot(BaseModel):
    start: datetime
    end: datetime


class AppointmentAvailability(BaseModel):
    booking_id: UUID
    date: Optional[Date] = None
    timezone: str
    slots: list[AppointmentSlot]


class AppointmentDetails(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    email: str = Field(min_length=3, max_length=320)
    phone: str = Field(min_length=6, max_length=32)
    company_name: str = Field(min_length=1, max_length=255)
    issue: str = Field(min_length=1, max_length=5000)


class StartAppointmentRequest(AppointmentDetails):
    conversation_id: Optional[UUID] = None
    session_id: Optional[str] = Field(default=None, min_length=24, max_length=128)


class AppointmentStartResponse(BaseModel):
    booking_id: UUID
    conversation_id: UUID
    session_id: str
    state: BookingState


class BookAppointmentRequest(BaseModel):
    booking_id: UUID
    conversation_id: UUID
    session_id: str = Field(min_length=24, max_length=128)
    start_time: datetime
    timezone: str = Field(min_length=1, max_length=64)

    @field_validator("start_time")
    @classmethod
    def require_aware_start_time(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("start_time must include a timezone offset")
        return value


class RescheduleAppointmentRequest(BaseModel):
    booking_id: UUID
    conversation_id: UUID
    session_id: str = Field(min_length=24, max_length=128)
    start_time: datetime

    @field_validator("start_time")
    @classmethod
    def require_aware_start_time(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("start_time must include a timezone offset")
        return value


class CancelAppointmentRequest(BaseModel):
    booking_id: UUID
    conversation_id: UUID
    session_id: str = Field(min_length=24, max_length=128)


class GetAvailabilityRequest(BaseModel):
    booking_id: UUID
    conversation_id: UUID
    session_id: str = Field(min_length=24, max_length=128)
    date: Optional[Date] = None


class AppointmentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    status: BookingStatus
    state: BookingState
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    timezone: Optional[str] = None
    calendar_event_id: Optional[str] = None
