"""Pure booking state machine: no DB, no LLM, no text.

Transitions mirror what service.py does today (verified against the
`booking.state = ...` assignments), so it can be adopted incrementally.
Conversation (questions, jokes, refusals, "why") never produces an event,
so it can never move state.
"""

from enum import StrEnum
from typing import Optional

from app.booking.schemas import BookingState as S


class IllegalTransition(Exception):
    def __init__(self, state: S, event: "Event"):
        super().__init__(f"{event} not allowed from {state}")
        self.state, self.event = state, event


class Event(StrEnum):
    START = "start"                          # BOOKING_REQUESTED -> COLLECTING_DETAILS
    DETAILS_INCOMPLETE = "details_incomplete"  # details missing/invalid/changed
    DETAILS_COMPLETE = "details_complete"
    VERIFICATION_REQUIRED = "verification_required"  # email unverified or changed
    EMAIL_VERIFIED = "email_verified"
    SLOTS_SHOWN = "slots_shown"
    SLOT_SELECTED = "slot_selected"
    CONFIRM = "confirm"
    BOOKING_SUCCEEDED = "booking_succeeded"
    BOOKING_FAILED = "booking_failed"
    RETRY = "retry"
    RESCHEDULED = "rescheduled"
    CANCEL = "cancel"


_PRE_BOOKING = {S.BOOKING_REQUESTED, S.COLLECTING_DETAILS, S.EMAIL_VERIFICATION_PENDING,
                S.READY_FOR_AVAILABILITY, S.SLOTS_SHOWN, S.SLOT_SELECTED}

_FIXED: dict[tuple[S, Event], S] = {}


def _add(states, event, target):
    for s in states:
        _FIXED[(s, event)] = target


_add({S.BOOKING_REQUESTED}, Event.START, S.COLLECTING_DETAILS)
_add(_PRE_BOOKING, Event.DETAILS_INCOMPLETE, S.COLLECTING_DETAILS)
_add({S.READY_FOR_AVAILABILITY, S.SLOTS_SHOWN, S.SLOT_SELECTED, S.EMAIL_VERIFICATION_PENDING},
     Event.VERIFICATION_REQUIRED, S.EMAIL_VERIFICATION_PENDING)
_add({S.READY_FOR_AVAILABILITY, S.SLOTS_SHOWN, S.SLOT_SELECTED, S.BOOKING_FAILED},
     Event.SLOTS_SHOWN, S.SLOTS_SHOWN)
_add({S.SLOTS_SHOWN, S.SLOT_SELECTED}, Event.SLOT_SELECTED, S.SLOT_SELECTED)
_add({S.SLOT_SELECTED}, Event.CONFIRM, S.BOOKING_IN_PROGRESS)
_add({S.BOOKING_IN_PROGRESS}, Event.BOOKING_SUCCEEDED, S.BOOKED)
_add({S.BOOKING_IN_PROGRESS}, Event.BOOKING_FAILED, S.BOOKING_FAILED)
_add({S.BOOKING_FAILED}, Event.RETRY, S.SLOTS_SHOWN)
_add({S.BOOKED}, Event.RESCHEDULED, S.BOOKED)
# Cancel is legal everywhere except terminal states and while the calendar
# write is in flight (service.py defers that case until the calendar reconciles).
_add(set(S) - {S.CANCELLED, S.BOOKING_IN_PROGRESS}, Event.CANCEL, S.CANCELLED)


def next_state(state: S, event: Event, *, email_verified: bool = False,
               has_slot: bool = False) -> S:
    state = S(state)
    if event == Event.DETAILS_COMPLETE:
        if state not in {S.BOOKING_REQUESTED, S.COLLECTING_DETAILS}:
            raise IllegalTransition(state, event)
        return S.READY_FOR_AVAILABILITY if email_verified else S.EMAIL_VERIFICATION_PENDING
    if event == Event.EMAIL_VERIFIED:
        if state != S.EMAIL_VERIFICATION_PENDING:
            raise IllegalTransition(state, event)
        # service.py supports verify-after-slot-selection: go straight to booking.
        return S.BOOKING_IN_PROGRESS if has_slot else S.READY_FOR_AVAILABILITY
    try:
        return _FIXED[(state, event)]
    except KeyError:
        raise IllegalTransition(state, event) from None


class Tool(StrEnum):
    START_BOOKING = "start_booking"
    DECLINE_OFFER = "decline_offer"
    SAVE_DETAILS = "save_details"
    RESEND_OTP = "resend_otp"
    GET_AVAILABILITY = "get_availability"
    SELECT_SLOT = "select_slot"
    CONFIRM = "confirm"
    RESCHEDULE = "reschedule"
    CANCEL = "cancel"


_TOOLS: dict[S, frozenset[Tool]] = {
    S.BOOKING_REQUESTED: frozenset({Tool.SAVE_DETAILS, Tool.CANCEL}),
    S.COLLECTING_DETAILS: frozenset({Tool.SAVE_DETAILS, Tool.CANCEL}),
    S.EMAIL_VERIFICATION_PENDING: frozenset({Tool.RESEND_OTP, Tool.SAVE_DETAILS, Tool.CANCEL}),
    S.READY_FOR_AVAILABILITY: frozenset({Tool.GET_AVAILABILITY, Tool.SAVE_DETAILS, Tool.CANCEL}),
    S.SLOTS_SHOWN: frozenset({Tool.SELECT_SLOT, Tool.GET_AVAILABILITY, Tool.SAVE_DETAILS, Tool.CANCEL}),
    S.SLOT_SELECTED: frozenset({Tool.CONFIRM, Tool.SELECT_SLOT, Tool.SAVE_DETAILS, Tool.CANCEL}),
    S.BOOKING_IN_PROGRESS: frozenset(),
    S.BOOKED: frozenset({Tool.RESCHEDULE, Tool.CANCEL}),
    S.BOOKING_FAILED: frozenset({Tool.GET_AVAILABILITY, Tool.CANCEL}),
    S.CANCELLED: frozenset({Tool.START_BOOKING}),
}


def allowed_tools(state: Optional[S], *, offer_pending: bool = False) -> frozenset[Tool]:
    """Tools the LLM may even see. No row: only start_booking (+ decline if an
    offer is pending). An unaccepted offer never creates a row."""
    if state is None:
        return frozenset({Tool.START_BOOKING} | ({Tool.DECLINE_OFFER} if offer_pending else set()))
    return _TOOLS[S(state)]