"""Typed contracts between the conversation LLM and booking tools.

Tools return machine codes, never user-facing text; the LLM words the reply.
"""

from datetime import date, datetime
from enum import StrEnum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from app.booking.schemas import BookingState


class Reason(StrEnum):
    INVALID_NAME = "invalid_name"
    INVALID_EMAIL = "invalid_email"
    INVALID_PHONE = "invalid_phone"
    INVALID_COMPANY = "invalid_company"
    INVALID_ISSUE = "invalid_issue"   # content is not an acceptable meeting topic
    EMAIL_VERIFICATION_REQUIRED = "email_verification_required"
    SLOT_TAKEN = "slot_taken"
    NO_SLOTS = "no_slots"
    CALENDAR_UNAVAILABLE = "calendar_unavailable"
    CALENDAR_IN_PROGRESS = "calendar_in_progress"   # cancel deferred
    NOT_ALLOWED_IN_STATE = "not_allowed_in_state"
    NOT_FOUND = "not_found"
    UNKNOWN = "unknown"


class ToolResult(BaseModel):
    ok: bool
    state: BookingState
    reason: Optional[Reason] = None
    missing: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)   # grounded evidence for validators


class SaveDetailsArgs(BaseModel):
    name: Optional[str] = Field(default=None, max_length=255, description="User name (first name or full name; single or multiple words are both valid).")
    email: Optional[str] = Field(default=None, max_length=320)
    phone: Optional[str] = Field(default=None, max_length=32)
    company_name: Optional[str] = Field(default=None, max_length=255)
    # Only when the user states a reason for the MEETING. A question about Nav is not one.
    issue: Optional[str] = Field(default=None, max_length=5000)


class GetAvailabilityArgs(BaseModel):
    date: Optional[date] = None


class SelectSlotArgs(BaseModel):
    slot_index: int = Field(ge=1, le=6)


class RescheduleArgs(BaseModel):
    start_time: datetime

    @field_validator("start_time")
    @classmethod
    def require_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("start_time must include a timezone offset")
        return v


# Exception class name -> Reason. Name-based so this module stays import-light;
# the service wrapper catches these exceptions and calls reason_from_exception.
_EXC_REASON = {
    "InvalidPhoneNumber": Reason.INVALID_PHONE,
    "EmailVerificationRequired": Reason.EMAIL_VERIFICATION_REQUIRED,
    "SlotUnavailable": Reason.SLOT_TAKEN,
    "BookingNotFound": Reason.NOT_FOUND,
    "CalendarUnavailableError": Reason.CALENDAR_UNAVAILABLE,
    "CalendarRateLimitError": Reason.CALENDAR_UNAVAILABLE,
    "CalendarAuthorizationError": Reason.CALENDAR_UNAVAILABLE,
    "IllegalTransition": Reason.NOT_ALLOWED_IN_STATE,
}


def reason_from_exception(exc: BaseException) -> Reason:
    for cls in type(exc).__mro__:
        if cls.__name__ in _EXC_REASON:
            return _EXC_REASON[cls.__name__]
    return Reason.UNKNOWN