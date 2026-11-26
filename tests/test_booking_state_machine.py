import json
import pathlib

import pytest

from app.booking.reply_guard import ReplyKind, Turn, Verdict, check_reply, is_near_duplicate
from app.booking.schemas import BookingState as S
from app.booking.state_machine import Event, IllegalTransition, Tool, allowed_tools, next_state
from app.booking.tool_contracts import Reason, RescheduleArgs, SelectSlotArgs, reason_from_exception


def walk(state, *steps):
    for ev, kw in steps:
        state = next_state(state, ev, **kw)
    return state


def test_happy_path_verify_before_slots():
    end = walk(S.BOOKING_REQUESTED,
               (Event.START, {}), (Event.DETAILS_COMPLETE, {"email_verified": False}),
               (Event.EMAIL_VERIFIED, {}), (Event.SLOTS_SHOWN, {}), (Event.SLOT_SELECTED, {}),
               (Event.CONFIRM, {}), (Event.BOOKING_SUCCEEDED, {}))
    assert end == S.BOOKED


def test_verify_after_slot_selection_path():
    # service.py:2469 -- slot chosen first, email verified afterwards.
    s = walk(S.READY_FOR_AVAILABILITY, (Event.SLOTS_SHOWN, {}), (Event.SLOT_SELECTED, {}),
             (Event.VERIFICATION_REQUIRED, {}))
    assert s == S.EMAIL_VERIFICATION_PENDING
    assert next_state(s, Event.EMAIL_VERIFIED, has_slot=True) == S.BOOKING_IN_PROGRESS


def test_details_change_returns_to_collecting_from_any_prebooking_state():
    for s in (S.EMAIL_VERIFICATION_PENDING, S.READY_FOR_AVAILABILITY, S.SLOTS_SHOWN, S.SLOT_SELECTED):
        assert next_state(s, Event.DETAILS_INCOMPLETE) == S.COLLECTING_DETAILS


@pytest.mark.parametrize("state,event", [
    (S.COLLECTING_DETAILS, Event.CONFIRM),
    (S.COLLECTING_DETAILS, Event.SLOT_SELECTED),
    (S.SLOTS_SHOWN, Event.CONFIRM),          # must select a slot first
    (S.BOOKED, Event.CONFIRM),
    (S.CANCELLED, Event.START),              # cancelled is terminal; new booking = new row
    (S.BOOKING_IN_PROGRESS, Event.CANCEL),   # deferred until calendar reconciles
    (S.READY_FOR_AVAILABILITY, Event.BOOKING_SUCCEEDED),
])
def test_illegal_transitions(state, event):
    with pytest.raises(IllegalTransition):
        next_state(state, event)


def test_cancel_legal_from_every_state_except_terminal_and_in_flight():
    for s in S:
        if s in (S.CANCELLED, S.BOOKING_IN_PROGRESS):
            with pytest.raises(IllegalTransition):
                next_state(s, Event.CANCEL)
        else:
            assert next_state(s, Event.CANCEL) == S.CANCELLED


def test_failed_booking_can_retry_or_cancel():
    assert next_state(S.BOOKING_FAILED, Event.RETRY) == S.SLOTS_SHOWN
    assert next_state(S.BOOKING_FAILED, Event.CANCEL) == S.CANCELLED


def test_every_state_has_a_tool_policy():
    for s in S:
        allowed_tools(s)


def test_no_row_exposes_only_start_and_never_confirm():
    assert allowed_tools(None) == {Tool.START_BOOKING}
    assert allowed_tools(None, offer_pending=True) == {Tool.START_BOOKING, Tool.DECLINE_OFFER}


def test_collecting_details_cannot_see_confirm_or_availability():
    t = allowed_tools(S.COLLECTING_DETAILS)
    assert Tool.CONFIRM not in t and Tool.GET_AVAILABILITY not in t and Tool.SELECT_SLOT not in t


def test_confirm_only_visible_when_slot_selected():
    assert [s for s in S if Tool.CONFIRM in allowed_tools(s)] == [S.SLOT_SELECTED]


def test_tool_visibility_matches_transition_table():
    # a visible mutating tool must correspond to at least one legal event from that state
    needs = {Tool.CONFIRM: Event.CONFIRM, Tool.SELECT_SLOT: Event.SLOT_SELECTED,
             Tool.CANCEL: Event.CANCEL}
    for s in S:
        for tool, ev in needs.items():
            if tool in allowed_tools(s):
                try:
                    next_state(s, ev)
                except IllegalTransition:
                    pytest.fail(f"{tool} visible in {s} but {ev} illegal")


def test_args_validation():
    with pytest.raises(ValueError):
        SelectSlotArgs(slot_index=0)
    with pytest.raises(ValueError):
        RescheduleArgs(start_time="2026-12-01T10:00:00")   # naive datetime rejected


def test_exception_mapping():
    class InvalidBookingRequest(Exception): ...
    class InvalidPhoneNumber(InvalidBookingRequest): ...
    class Weird(Exception): ...
    assert reason_from_exception(InvalidPhoneNumber()) == Reason.INVALID_PHONE
    assert reason_from_exception(Weird()) == Reason.UNKNOWN


# ---- reply guard, using the real broken Ivan replies --------------------------------
BROKEN = [
    Turn("To arrange a meeting with Nav, I'll need a few details first: the reason for your meeting, "
         "your full name, email address, company name, and mobile number.", ReplyKind.FIELD_PROMPT),
    Turn("May I have your full name?", ReplyKind.FIELD_PROMPT),
]


def test_guard_escalates_on_real_loop():
    v = check_reply("I didn't catch a name. Please send your full name, e.g. Priya Sharma.",
                    ReplyKind.FIELD_PROMPT, BROKEN)
    assert v == Verdict.ESCALATE


def test_guard_regenerates_literal_repeat():
    assert check_reply("May I have your full name?", ReplyKind.FIELD_PROMPT,
                       BROKEN) == Verdict.REGENERATE


def test_guard_allows_normal_flow_and_progress_resets_streak():
    hist = BROKEN + [Turn("Thanks Priya. Email?", ReplyKind.FIELD_PROMPT, fields_saved=1)]
    assert check_reply("And your company name?", ReplyKind.FIELD_PROMPT, hist) == Verdict.OK
    assert check_reply("Episode 27 ...", ReplyKind.ANSWER, BROKEN) == Verdict.OK


def test_near_duplicate_is_whitespace_and_punctuation_insensitive():
    assert is_near_duplicate("May  I have your full name??", ["May I have your full name?"])


def test_replay_case_file_is_well_formed():
    case = json.loads((pathlib.Path(__file__).parent / "replay" /
                       "ivan_public_appearance_midbooking.json").read_text())
    assert case["turns"] and all("user" in t and "expect" in t for t in case["turns"])