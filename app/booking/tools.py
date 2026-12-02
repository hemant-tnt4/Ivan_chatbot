"""State-gated booking tool executor backed by AppointmentBookingService.

Conforms strictly to:
- app.booking.state_machine (Event, IllegalTransition, Tool, allowed_tools, next_state)
- app.booking.tool_contracts (ToolResult, Reason, SaveDetailsArgs, GetAvailabilityArgs,
  SelectSlotArgs, RescheduleArgs, reason_from_exception)
- app.booking.schemas (BookingState, BookingStatus)
"""

import uuid
from datetime import datetime
from typing import Any, Optional
from zoneinfo import ZoneInfo

from email_validator import EmailNotValidError, validate_email
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import case, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.booking.calendar import CalendarError, CalendarNotConfigured
from app.booking.email_otp import EmailOTPError, EmailOTPService
from app.booking.reservations import SlotReservationConflict, release_reservations, reserve_slot
from app.booking.schemas import BookingState, BookingStatus
from app.booking.service import (
    AppointmentBookingService,
    InvalidBookingRequest,
    InvalidPhoneNumber,
    SlotUnavailable,
)
from app.booking.state_machine import Event, IllegalTransition, Tool, allowed_tools, next_state
from app.booking.tool_contracts import (
    GetAvailabilityArgs,
    Reason,
    RescheduleArgs,
    SaveDetailsArgs,
    SelectSlotArgs,
    ToolResult,
    reason_from_exception,
)
from app.core.logging import logger
from app.db.models import AppointmentModel, ConversationModel


class _StartBookingInput(BaseModel):
    issue: Optional[str] = Field(
        default=None,
        max_length=5000,
        description="Optional business problem or topic the user stated for the meeting.",
    )
    name: Optional[str] = Field(default=None, max_length=255, description="User name (first name or full name, single-word or multi-word).")
    email: Optional[str] = Field(default=None, max_length=320)
    company_name: Optional[str] = Field(default=None, max_length=255)
    phone: Optional[str] = Field(default=None, max_length=32)


class _EmptyInput(BaseModel):
    pass


_TOOL_SPECS: dict[Tool, tuple[str, type[BaseModel]]] = {
    Tool.START_BOOKING: (
        "Start a new appointment booking with Nav ONLY when the user explicitly asks to book/schedule an appointment "
        "or confirms a pending appointment offer. "
        "Pass 'issue' and ONLY contact details (name, email, company_name, phone) literally written by the user in THIS conversation. "
        "NEVER invent, guess, or pass placeholder emails (such as name@example.com) or placeholder phone numbers.",
        _StartBookingInput,
    ),
    Tool.DECLINE_OFFER: (
        "Record that the user declined an appointment offer without creating a booking record.",
        _EmptyInput,
    ),
    Tool.SAVE_DETAILS: (
        "Save or update one or more booking details explicitly provided by the user as THEIR OWN details "
        "(name, email, phone with '+' country code, company_name, issue). "
        "NEVER call this for third-party names/emails/companies mentioned in questions about other people, employees, Nav, or TNT4 Inc.",
        SaveDetailsArgs,
    ),
    Tool.RESEND_OTP: (
        "Resend the 6-digit email verification code to the email address on file for the pending booking.",
        _EmptyInput,
    ),
    Tool.GET_AVAILABILITY: (
        "Fetch available appointment time slots on Nav's calendar (all 4 responsive slots or for a specific requested date).",
        GetAvailabilityArgs,
    ),
    Tool.SELECT_SLOT: (
        "Reserve one of the displayed appointment slots by its 1-based slot_index (1 to 6).",
        SelectSlotArgs,
    ),
    Tool.CONFIRM: (
        "Finalize and book the currently selected time slot on Nav's calendar after the user confirms.",
        _EmptyInput,
    ),
    Tool.RESCHEDULE: (
        "Reschedule a confirmed appointment to a new timezone-aware ISO-8601 start_time.",
        RescheduleArgs,
    ),
    Tool.CANCEL: (
        "Cancel the active or confirmed appointment booking when the user requests cancellation or declines sharing required contact details.",
        _EmptyInput,
    ),
}


def tool_to_openai_schema(tool: Tool) -> dict[str, Any]:
    """Build an OpenAI/OpenRouter function tool schema for a state_machine.Tool."""
    description, model_cls = _TOOL_SPECS[tool]
    schema = model_cls.model_json_schema()
    schema.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": tool.value,
            "description": description,
            "parameters": schema,
        },
    }


def active_booking_state(booking: Optional[AppointmentModel]) -> Optional[BookingState]:
    """Return the persisted BookingState enum for an active booking, or None if no active row."""
    if booking is None or booking.status == BookingStatus.CANCELLED.value:
        return None
    if booking.status == BookingStatus.CONFIRMED.value:
        return BookingState.BOOKED
    return BookingState(booking.state)


class BookingToolExecutor:
    """Executes state-gated booking tools for a single conversation turn."""

    def __init__(
        self,
        session: AsyncSession,
        conversation_id: uuid.UUID,
        session_id: str,
        contact_id: Optional[str] = None,
        offer_pending: bool = False,
        fallback_issue: Optional[str] = None,
        fallback_profile: Optional[dict[str, Any]] = None,
        blocked_entities: Optional[dict[str, set[str]]] = None,
        user_transcript: str = "",
    ):
        self.session = session
        self.conversation_id = conversation_id
        self.session_id = session_id
        self.contact_id = contact_id
        self.offer_pending = offer_pending
        self.fallback_issue = fallback_issue
        self.fallback_profile = dict(fallback_profile or {})
        self.blocked_entities: dict[str, set[str]] = {
            k: {str(v).strip().lower() for v in vals if v}
            for k, vals in (blocked_entities or {}).items()
        }
        self.user_transcript: str = str(user_transcript or "")
        # Set per turn by the turn policy gate. When False, no meeting topic may be saved.
        self.issue_allowed: bool = True
        self.service = AppointmentBookingService(session)
        self.executed_results: list[dict[str, Any]] = []
        self.fields_saved_count: int = 0

    def _is_grounded_in_transcript(self, field: str, value: Optional[str]) -> bool:
        """Code-level grounding firewall: prevent LLM-hallucinated contact details from entering DB.

        When `user_transcript` is provided (all raw user messages in the current conversation),
        contact fields must appear in the user's own words.
        """
        if not isinstance(value, str) or not value.strip():
            return False
        if not self.user_transcript.strip():
            return True
        transcript_lower = self.user_transcript.lower()
        val_clean = " ".join(value.split()).strip()
        if field == "email":
            return val_clean.lower() in transcript_lower
        if field == "phone":
            val_digits = "".join(ch for ch in val_clean if ch.isdigit())
            transcript_digits = "".join(ch for ch in self.user_transcript if ch.isdigit())
            if len(val_digits) < 7:
                return False
            return val_digits[-7:] in transcript_digits
        if field in ("name", "company_name"):
            tokens = [t.lower() for t in val_clean.replace(".", " ").split() if len(t) >= 2]
            if not tokens:
                return False
            return any(tok in transcript_lower for tok in tokens)
        return True

    def _is_blocked_entity(self, field: str, value: Optional[str]) -> bool:
        """Code-level write firewall: block third-party and system addresses from polluting bookings."""
        if not isinstance(value, str) or not value.strip():
            return False
        norm = " ".join(value.split()).strip().lower()
        blocked_vals = self.blocked_entities.get(field) or set()
        if norm in blocked_vals:
            return True
        if field == "company_name":
            if norm in (self.blocked_entities.get("company") or set()):
                return True
            from app.conversation.user_memory import is_host_org_company
            if is_host_org_company(value):
                return True
        if field == "email":
            if norm in {self.service.NAV_DIRECT_EMAIL.lower(), "ivan@tnt4.us"}:
                return True
        return False

    async def get_active_booking(self) -> Optional[AppointmentModel]:
        priority = case(
            (AppointmentModel.status == BookingStatus.PENDING.value, 0),
            (AppointmentModel.status == BookingStatus.FAILED.value, 1),
            else_=2,
        )
        res = await self.session.execute(
            select(AppointmentModel)
            .where(
                AppointmentModel.conversation_id == self.conversation_id,
                AppointmentModel.status.in_([
                    BookingStatus.PENDING.value,
                    BookingStatus.FAILED.value,
                    BookingStatus.CONFIRMED.value,
                ]),
            )
            .order_by(priority, AppointmentModel.created_at.desc())
        )
        return res.scalars().first()

    async def get_allowed_tool_schemas(self, offer_pending: Optional[bool] = None) -> list[dict[str, Any]]:
        effective_offer = self.offer_pending if offer_pending is None else offer_pending
        booking = await self.get_active_booking()
        state = active_booking_state(booking)
        legal = allowed_tools(state, offer_pending=effective_offer)
        # Deterministic ordering so OpenRouter prompt caching stays stable
        ordered = [t for t in Tool if t in legal]
        return [tool_to_openai_schema(t) for t in ordered]

    async def execute(self, tool_name: str, raw_args: dict[str, Any]) -> ToolResult:
        booking = await self.get_active_booking()
        state = active_booking_state(booking)
        fallback_state = state or BookingState.BOOKING_REQUESTED

        try:
            tool = Tool(tool_name)
        except ValueError:
            result = ToolResult(
                ok=False,
                state=fallback_state,
                reason=Reason.UNKNOWN,
                data={"tool": tool_name},
            )
            self._record(tool_name, result)
            return result

        legal = allowed_tools(state, offer_pending=self.offer_pending)
        if tool not in legal:
            result = ToolResult(
                ok=False,
                state=fallback_state,
                reason=Reason.NOT_ALLOWED_IN_STATE,
                data={"tool": tool.value, "current_state": state.value if state else "NONE"},
            )
            self._record(tool.value, result)
            return result

        handlers = {
            Tool.START_BOOKING: self._start_booking,
            Tool.DECLINE_OFFER: self._decline_offer,
            Tool.SAVE_DETAILS: self._save_details,
            Tool.RESEND_OTP: self._resend_otp,
            Tool.GET_AVAILABILITY: self._get_availability,
            Tool.SELECT_SLOT: self._select_slot,
            Tool.CONFIRM: self._confirm,
            Tool.RESCHEDULE: self._reschedule,
            Tool.CANCEL: self._cancel,
        }

        try:
            result = await handlers[tool](booking, state, raw_args or {})
        except IllegalTransition as exc:
            result = ToolResult(
                ok=False,
                state=exc.state,
                reason=Reason.NOT_ALLOWED_IN_STATE,
                data={"tool": tool.value, "event": exc.event.value},
            )
        except ValidationError as exc:
            result = ToolResult(
                ok=False,
                state=fallback_state,
                reason=self._reason_from_validation_error(exc),
                missing=self.service._missing_fields(booking) if booking else [],
                data={"errors": exc.errors(include_url=False)},
            )
        except Exception as exc:
            logger.exception("Booking tool %s failed", tool.value)
            result = ToolResult(
                ok=False,
                state=fallback_state,
                reason=reason_from_exception(exc),
                missing=self.service._missing_fields(booking) if booking else [],
                data={"message": str(exc)},
            )

        self._record(tool.value, result)
        return result

    def _record(self, tool_name: str, result: ToolResult) -> None:
        self.executed_results.append({"tool": tool_name, **result.model_dump(mode="json")})

    @staticmethod
    def _reason_from_validation_error(exc: ValidationError) -> Reason:
        for err in exc.errors():
            loc = str(err.get("loc", ("",))[0]) if err.get("loc") else ""
            if loc == "name":
                return Reason.INVALID_NAME
            if loc == "email":
                return Reason.INVALID_EMAIL
            if loc == "phone":
                return Reason.INVALID_PHONE
            if loc == "company_name":
                return Reason.INVALID_COMPANY
        return Reason.UNKNOWN

    @staticmethod
    def _format_local_slot(
        start_dt: Optional[datetime], end_dt: Optional[datetime], tz_name: Optional[str]
    ) -> Optional[str]:
        if start_dt is None:
            return None
        try:
            zone = ZoneInfo(tz_name or "America/Los_Angeles")
            local_start = start_dt.astimezone(zone)
            is_pacific = "Los_Angeles" in (tz_name or "") or "Pacific" in (tz_name or "")
            tz_label = "PT" if is_pacific else local_start.strftime("%Z")
            if end_dt is not None:
                dur = int((end_dt - start_dt).total_seconds() // 60)
                return f"{local_start:%a, %b %d at %I:%M %p} {tz_label} ({dur} min)"
            return f"{local_start:%a, %b %d at %I:%M %p} {tz_label}"
        except Exception:
            return start_dt.isoformat()

    def _booking_snapshot(self, booking: AppointmentModel) -> dict[str, Any]:
        return {
            "booking_id": str(booking.id),
            "state": booking.state,
            "status": booking.status,
            "issue": booking.issue,
            "name": booking.name,
            "email": booking.email,
            "company_name": booking.company_name,
            "phone": booking.phone,
            "start_time": booking.start_time.isoformat() if booking.start_time else None,
            "end_time": booking.end_time.isoformat() if booking.end_time else None,
            "timezone": booking.timezone,
            "slot_display": self._format_local_slot(booking.start_time, booking.end_time, booking.timezone),
        }

    def _normalize_issue_safe(self, raw_issue: Optional[str]) -> Optional[str]:
        if not raw_issue:
            return None
        compact = " ".join(str(raw_issue).split()).strip()
        if not compact:
            return None
        if (
            self.service.is_generic_booking_placeholder(compact)
            or self.service.is_pure_contact_request(compact)
        ):
            return None
        norm = self.service.normalize_meeting_reason(compact)
        if norm and not self.service.is_generic_booking_placeholder(norm):
            return norm
        if len(compact) > 95:
            trimmed = compact[:95].rsplit(" ", 1)[0].rstrip(",;: ")
            norm_trimmed = self.service.normalize_meeting_reason(trimmed)
            if norm_trimmed and not self.service.is_generic_booking_placeholder(norm_trimmed):
                return norm_trimmed
        return None

    def _prefill_known_profile(
        self,
        booking: AppointmentModel,
        *,
        name: Optional[str] = None,
        email: Optional[str] = None,
        company_name: Optional[str] = None,
        phone: Optional[str] = None,
        skip_fields: Optional[set[str]] = None,
    ) -> list[str]:
        """Fill missing booking fields from explicit args or verified session profile.

        Invalid or incomplete fallback values (e.g., phone without '+' ISD code)
        are skipped so they remain in `missing` and get requested cleanly.
        """
        filled: list[str] = []
        skip = skip_fields or set()
        profile = self.fallback_profile or {}

        if "name" not in skip and not booking.name:
            for cand_name in (name, profile.get("name")):
                if isinstance(cand_name, str):
                    clean = " ".join(cand_name.split()).strip()
                    if (
                        not self._is_blocked_entity("name", clean)
                        and self.service.is_valid_person_name(clean)
                        and self._is_grounded_in_transcript("name", clean)
                    ):
                        booking.name = clean
                        filled.append("name")
                        break

        if "company_name" not in skip and not booking.company_name:
            for cand_company in (company_name, profile.get("company_name"), profile.get("company")):
                if isinstance(cand_company, str):
                    clean = cand_company.strip()
                    if (
                        not self._is_blocked_entity("company_name", clean)
                        and self.service.is_valid_company_name(clean, issue=booking.issue)
                        and self._is_grounded_in_transcript("company_name", clean)
                    ):
                        booking.company_name = clean
                        filled.append("company_name")
                        break

        if "email" not in skip and not booking.email:
            for cand_email in (email, profile.get("email")):
                if isinstance(cand_email, str) and cand_email.strip():
                    if not self.service.is_valid_booking_email(cand_email):
                        continue
                    norm_email = validate_email(
                        cand_email.strip(), check_deliverability=False
                    ).normalized.lower()
                    if (
                        not self._is_blocked_entity("email", norm_email)
                        and self._is_grounded_in_transcript("email", norm_email)
                    ):
                        booking.email = norm_email
                        filled.append("email")
                        break

        if "phone" not in skip and not booking.phone:
            for cand_phone in (phone, profile.get("phone")):
                if isinstance(cand_phone, str) and cand_phone.strip():
                    if (
                        not self._is_blocked_entity("phone", cand_phone)
                        and self._is_grounded_in_transcript("phone", cand_phone)
                    ):
                        try:
                            self.service._set_valid_phone(booking, cand_phone)
                            filled.append("phone")
                            break
                        except InvalidPhoneNumber:
                            pass

        return filled

    async def _start_booking(
        self,
        booking: Optional[AppointmentModel],
        state: Optional[BookingState],
        raw_args: dict[str, Any],
    ) -> ToolResult:
        args = _StartBookingInput.model_validate(raw_args)
        target_state = next_state(BookingState.BOOKING_REQUESTED, Event.START)
        norm_issue = self._normalize_issue_safe(args.issue) if self.issue_allowed else None
        if not norm_issue and self.fallback_issue:
            norm_issue = self._normalize_issue_safe(self.fallback_issue)

        new_booking = AppointmentModel(
            id=uuid.uuid4(),
            conversation_id=self.conversation_id,
            contact_id=self.contact_id,
            status=BookingStatus.PENDING.value,
            state=target_state.value,
            issue=norm_issue,
        )
        prefilled_contact = self._prefill_known_profile(
            new_booking,
            name=args.name,
            email=args.email,
            company_name=args.company_name,
            phone=args.phone,
        )
        self.session.add(new_booking)
        await self.session.commit()
        if prefilled_contact or norm_issue:
            await self.service._sync_user_memory(new_booking, self.conversation_id)

        self.fields_saved_count += (1 if norm_issue else 0) + len(prefilled_contact)
        self.offer_pending = False

        missing = self.service._missing_fields(new_booking)
        if not missing:
            ready_state = next_state(target_state, Event.DETAILS_COMPLETE, email_verified=True)
            new_booking.state = ready_state.value
            await self.session.commit()
            return await self._fetch_and_cache_availability(new_booking, ready_state, requested_date=None)

        return ToolResult(
            ok=True,
            state=target_state,
            missing=missing,
            data={
                **self._booking_snapshot(new_booking),
                "prefilled_fields": prefilled_contact,
            },
        )

    async def _decline_offer(
        self,
        booking: Optional[AppointmentModel],
        state: Optional[BookingState],
        raw_args: dict[str, Any],
    ) -> ToolResult:
        _EmptyInput.model_validate(raw_args)
        self.offer_pending = False
        return ToolResult(
            ok=True,
            state=BookingState.CANCELLED,
            data={"offer_declined": True, "direct_email": self.service.NAV_DIRECT_EMAIL},
        )

    async def _save_details(
        self,
        booking: Optional[AppointmentModel],
        state: Optional[BookingState],
        raw_args: dict[str, Any],
    ) -> ToolResult:
        if booking is None or state is None:
            return ToolResult(ok=False, state=BookingState.BOOKING_REQUESTED, reason=Reason.NOT_FOUND)

        args = SaveDetailsArgs.model_validate(raw_args)
        before = (booking.issue, booking.name, booking.email, booking.company_name, booking.phone)
        first_reason: Optional[Reason] = None
        errors: dict[str, str] = {}

        if args.issue is not None:
            if not self.issue_allowed:
                # Text supplied by the LLM is not trusted on this turn. A server-side validated
                # topic (fallback_issue, produced by the summarizer) may still be saved.
                trusted = self._normalize_issue_safe(self.fallback_issue) if self.fallback_issue else None
                if trusted and not booking.issue:
                    booking.issue = trusted
                else:
                    errors["issue"] = (
                        "This message is not an acceptable meeting topic and was not saved. "
                        "Ask for a business topic to discuss with Nav."
                    )
                    first_reason = first_reason or Reason.INVALID_ISSUE
            else:
                norm_issue = self._normalize_issue_safe(args.issue)
                if norm_issue:
                    booking.issue = norm_issue
                else:
                    errors["issue"] = "Provide a specific business topic or reason for the meeting."
                    first_reason = first_reason or Reason.INVALID_ISSUE

        if args.name is not None:
            clean_name = " ".join(args.name.split()).strip()
            if self._is_blocked_entity("name", clean_name):
                errors["name"] = "That name appears to refer to another person rather than the user; do not save it without confirmation."
                first_reason = first_reason or Reason.INVALID_NAME
            elif self.service.is_valid_person_name(clean_name):
                booking.name = clean_name
            else:
                errors["name"] = "Provide a valid name (first name or full name)."
                first_reason = first_reason or Reason.INVALID_NAME

        if args.company_name is not None:
            clean_company = args.company_name.strip()
            if self._is_blocked_entity("company_name", clean_company):
                errors["company_name"] = "That company appears to refer to TNT4/Nav or a third party rather than the user's organization."
                first_reason = first_reason or Reason.INVALID_COMPANY
            elif self.service.is_valid_company_name(clean_company, issue=booking.issue):
                booking.company_name = clean_company
            else:
                errors["company_name"] = "Provide a valid company or organization name."
                first_reason = first_reason or Reason.INVALID_COMPANY

        email_changed = False
        if args.email is not None:
            if not self.service.is_valid_booking_email(args.email):
                errors["email"] = "Provide a real, valid email address (placeholder domains like example.com are not allowed)."
                first_reason = first_reason or Reason.INVALID_EMAIL
            else:
                normalized_email = validate_email(args.email.strip(), check_deliverability=False).normalized.lower()
                if self._is_blocked_entity("email", normalized_email):
                    errors["email"] = "That email appears to belong to a third party or TNT4/Nav rather than the user; ask the user to confirm their own email."
                    first_reason = first_reason or Reason.INVALID_EMAIL
                elif not self._is_grounded_in_transcript("email", normalized_email):
                    errors["email"] = "Do not invent an email address; ask the user to share their own email address."
                    first_reason = first_reason or Reason.INVALID_EMAIL
                else:
                    if booking.email and booking.email.lower() != normalized_email:
                        await self.service._invalidate_email_verification(booking)
                    email_changed = (booking.email or "").lower() != normalized_email
                    booking.email = normalized_email

        if args.phone is not None:
            if self._is_blocked_entity("phone", args.phone):
                errors["phone"] = "That phone number appears to refer to a third party rather than the user; ask the user for their own phone number."
                first_reason = first_reason or Reason.INVALID_PHONE
            elif not self._is_grounded_in_transcript("phone", args.phone):
                errors["phone"] = "Do not invent a phone number; ask the user for their phone number with country/ISD code."
                first_reason = first_reason or Reason.INVALID_PHONE
            else:
                try:
                    self.service._set_valid_phone(booking, args.phone)
                except InvalidPhoneNumber as exc:
                    errors["phone"] = self.service.phone_validation_message(exc.reason)
                    first_reason = first_reason or Reason.INVALID_PHONE

        # Backfill any still-empty fields already verified in prior conversation turns
        # without overriding fields explicitly supplied (or errored) on this turn.
        explicitly_supplied = {
            field_name
            for field_name, val in (
                ("name", args.name),
                ("email", args.email),
                ("company_name", args.company_name),
                ("phone", args.phone),
            )
            if val is not None
        }
        self._prefill_known_profile(booking, skip_fields=explicitly_supplied)

        after = (booking.issue, booking.name, booking.email, booking.company_name, booking.phone)
        saved_now = sum(1 for a, b in zip(before, after) if b and a != b)
        saved_fields = [
            field_name
            for field_name, a, b in zip(
                ("issue", "name", "email", "company_name", "phone"), before, after
            )
            if b and a != b
        ]
        self.fields_saved_count += saved_now

        await self.session.commit()
        await self.service._sync_user_memory(booking, self.conversation_id)

        missing = self.service._missing_fields(booking)
        if errors:
            target = next_state(state, Event.DETAILS_INCOMPLETE)
            booking.state = target.value
            await self.session.commit()
            return ToolResult(
                ok=False,
                state=target,
                reason=first_reason or Reason.UNKNOWN,
                missing=missing,
                data={"errors": errors, "saved_fields": saved_fields, **self._booking_snapshot(booking)},
            )

        if missing:
            target = next_state(state, Event.DETAILS_INCOMPLETE)
            booking.state = target.value
            await self.session.commit()
            return ToolResult(
                ok=True,
                state=target,
                missing=missing,
                data={"saved_fields": saved_fields, **self._booking_snapshot(booking)},
            )

        # All 5 required fields are captured.
        # Match service.py flow (Rules 20 & 21):
        #   - If no slot is selected yet -> show 4 calendar slots FIRST (before OTP).
        #   - If a slot was already selected (e.g. inactivity timeout flow) -> trigger email OTP now.
        email_verified = await self.service._email_is_verified(booking)

        if booking.start_time is not None:
            if not email_verified and booking.email:
                if state in (BookingState.BOOKING_REQUESTED, BookingState.COLLECTING_DETAILS):
                    verifying_state = next_state(state, Event.DETAILS_COMPLETE, email_verified=False)
                else:
                    verifying_state = next_state(state, Event.VERIFICATION_REQUIRED)
                slot_selected_state = BookingState.SLOT_SELECTED
                extra: dict[str, Any] = {}
                try:
                    await EmailOTPService(self.session).send_for_appointment(
                        self.session_id, booking.id, booking.email, resend=email_changed
                    )
                    extra["otp_sent"] = True
                    extra["email"] = booking.email
                except EmailOTPError as exc:
                    if exc.code != "resend_cooldown":
                        booking.state = slot_selected_state.value
                        await self.session.commit()
                        return ToolResult(
                            ok=False,
                            state=slot_selected_state,
                            reason=Reason.UNKNOWN,
                            data={**self._booking_snapshot(booking), "otp_error": exc.code},
                        )
                    extra["otp_error"] = exc.code
                booking.state = verifying_state.value
                await self.session.commit()
                return ToolResult(
                    ok=True,
                    state=verifying_state,
                    missing=[],
                    data={**self._booking_snapshot(booking), **extra},
                )
            target = BookingState.SLOT_SELECTED
            booking.state = target.value
            await self.session.commit()
            return ToolResult(
                ok=True,
                state=target,
                missing=[],
                data=self._booking_snapshot(booking),
            )

        # No slot selected yet -> move to READY_FOR_AVAILABILITY and immediately fetch 4 responsive slots
        if state in (BookingState.BOOKING_REQUESTED, BookingState.COLLECTING_DETAILS):
            ready_state = next_state(state, Event.DETAILS_COMPLETE, email_verified=True)
        else:
            ready_state = BookingState.READY_FOR_AVAILABILITY

        booking.state = ready_state.value
        await self.session.commit()
        return await self._fetch_and_cache_availability(booking, ready_state, requested_date=None)

    async def _resend_otp(
        self,
        booking: Optional[AppointmentModel],
        state: Optional[BookingState],
        raw_args: dict[str, Any],
    ) -> ToolResult:
        _EmptyInput.model_validate(raw_args)
        if booking is None or state is None or not booking.email:
            return ToolResult(ok=False, state=BookingState.BOOKING_REQUESTED, reason=Reason.NOT_FOUND)
        try:
            await EmailOTPService(self.session).send_for_appointment(
                self.session_id, booking.id, booking.email, resend=True
            )
        except EmailOTPError as exc:
            return ToolResult(
                ok=False,
                state=state,
                reason=Reason.UNKNOWN,
                data={"otp_error": exc.code, "email": booking.email},
            )
        return ToolResult(
            ok=True,
            state=state,
            data={"otp_resent": True, "email": booking.email},
        )

    async def _fetch_and_cache_availability(
        self,
        booking: AppointmentModel,
        state: BookingState,
        requested_date=None,
    ) -> ToolResult:
        """Fetch live calendar slots, cache them in conv_metadata, and transition to SLOTS_SHOWN."""
        try:
            availability = await self.service.get_availability(
                booking.id,
                self.conversation_id,
                requested_date=requested_date,
                session_id=self.session_id,
                variant="responsive" if requested_date is None else None,
            )
        except (CalendarNotConfigured, CalendarError, InvalidBookingRequest) as exc:
            return ToolResult(
                ok=False,
                state=state,
                reason=reason_from_exception(exc) if isinstance(exc, CalendarError) else Reason.CALENDAR_UNAVAILABLE,
                data={"message": str(exc), "direct_email": self.service.NAV_DIRECT_EMAIL},
            )

        ev = Event.RETRY if state == BookingState.BOOKING_FAILED else Event.SLOTS_SHOWN
        target = next_state(state, ev)
        booking.state = target.value
        booking.status = BookingStatus.PENDING.value
        await self.session.commit()

        local_zone = ZoneInfo(availability.timezone)
        is_pacific = "Los_Angeles" in availability.timezone or "Pacific" in availability.timezone
        slots_payload = []
        for idx, slot in enumerate(availability.slots, start=1):
            local_start = slot.start.astimezone(local_zone)
            tz_label = "PT" if is_pacific else local_start.strftime("%Z")
            slots_payload.append({
                "slot_index": idx,
                "start_iso": slot.start.isoformat(),
                "end_iso": slot.end.isoformat(),
                "display": f"{local_start:%a, %b %d at %I:%M %p} {tz_label}",
                "duration_minutes": int((slot.end - slot.start).total_seconds() // 60),
            })

        conv = await self.session.get(ConversationModel, self.conversation_id)
        if conv is not None:
            meta = dict(conv.conv_metadata or {})
            meta["slots"] = [s.model_dump(mode="json") for s in availability.slots]
            meta["slots_variant"] = "responsive" if requested_date is None else "custom"
            conv.conv_metadata = meta
            await self.session.commit()

        if not slots_payload:
            return ToolResult(
                ok=False,
                state=target,
                reason=Reason.NO_SLOTS,
                data={"timezone": availability.timezone, "slots": [], **self._booking_snapshot(booking)},
            )

        return ToolResult(
            ok=True,
            state=target,
            data={
                "timezone": availability.timezone,
                "slots": slots_payload,
                **self._booking_snapshot(booking),
            },
        )

    async def _get_availability(
        self,
        booking: Optional[AppointmentModel],
        state: Optional[BookingState],
        raw_args: dict[str, Any],
    ) -> ToolResult:
        if booking is None or state is None:
            return ToolResult(ok=False, state=BookingState.BOOKING_REQUESTED, reason=Reason.NOT_FOUND)
        args = GetAvailabilityArgs.model_validate(raw_args)
        return await self._fetch_and_cache_availability(booking, state, requested_date=args.date)

    async def _select_slot(
        self,
        booking: Optional[AppointmentModel],
        state: Optional[BookingState],
        raw_args: dict[str, Any],
    ) -> ToolResult:
        if booking is None or state is None:
            return ToolResult(ok=False, state=BookingState.BOOKING_REQUESTED, reason=Reason.NOT_FOUND)

        args = SelectSlotArgs.model_validate(raw_args)
        conv = await self.session.get(ConversationModel, self.conversation_id)
        conv_meta = dict(getattr(conv, "conv_metadata", None) or {})
        cached_slots = conv_meta.get("slots") or []

        if not cached_slots:
            slots_variant = conv_meta.get("slots_variant", "responsive")
            try:
                avail = await self.service.get_availability(
                    booking.id,
                    self.conversation_id,
                    session_id=self.session_id,
                    variant=slots_variant,
                )
                cached_slots = [s.model_dump(mode="json") for s in avail.slots]
                if conv is not None:
                    conv_meta["slots"] = cached_slots
                    conv.conv_metadata = conv_meta
                    await self.session.commit()
            except (CalendarNotConfigured, CalendarError, InvalidBookingRequest) as exc:
                return ToolResult(
                    ok=False,
                    state=state,
                    reason=Reason.CALENDAR_UNAVAILABLE,
                    data={"message": str(exc)},
                )

        if not (1 <= args.slot_index <= len(cached_slots)):
            return ToolResult(
                ok=False,
                state=state,
                reason=Reason.NOT_FOUND,
                data={"available_count": len(cached_slots), "requested_index": args.slot_index},
            )

        chosen = cached_slots[args.slot_index - 1]
        start_dt = datetime.fromisoformat(chosen["start"])
        end_dt = datetime.fromisoformat(chosen["end"])
        tz_name = booking.timezone or await self.service._get_operating_timezone()

        if self.service._reservations_available():
            try:
                await reserve_slot(
                    self.session,
                    booking.id,
                    start_dt,
                    end_dt,
                    tz_name,
                    expires_in_seconds=self.service.config.APPOINTMENT_RESERVATION_EXPIRY_SECONDS,
                )
            except SlotReservationConflict:
                return ToolResult(
                    ok=False,
                    state=state,
                    reason=Reason.SLOT_TAKEN,
                    data={"slot_index": args.slot_index},
                )

        target = next_state(state, Event.SLOT_SELECTED)
        booking.start_time = start_dt
        booking.end_time = end_dt
        booking.timezone = tz_name
        missing = self.service._missing_fields(booking)

        # Inactivity flow: user picked a slot before providing contact details
        if missing:
            collect_state = next_state(target, Event.DETAILS_INCOMPLETE)
            booking.state = collect_state.value
            await self.session.commit()
            return ToolResult(
                ok=True,
                state=collect_state,
                missing=missing,
                data=self._booking_snapshot(booking),
            )

        # Rule 21: All details present + slot reserved -> trigger email OTP verification now
        if not await self.service._email_is_verified(booking) and booking.email:
            verifying_state = next_state(target, Event.VERIFICATION_REQUIRED)
            extra: dict[str, Any] = {}
            try:
                await EmailOTPService(self.session).send_for_appointment(
                    self.session_id, booking.id, booking.email, resend=False
                )
                extra["otp_sent"] = True
                extra["email"] = booking.email
            except EmailOTPError as exc:
                if exc.code != "resend_cooldown":
                    booking.state = target.value
                    await self.session.commit()
                    return ToolResult(
                        ok=False,
                        state=target,
                        reason=Reason.UNKNOWN,
                        data={**self._booking_snapshot(booking), "otp_error": exc.code},
                    )
                extra["otp_error"] = exc.code
            booking.state = verifying_state.value
            await self.session.commit()
            return ToolResult(
                ok=True,
                state=verifying_state,
                missing=[],
                data={**self._booking_snapshot(booking), **extra},
            )

        booking.state = target.value
        await self.session.commit()
        return ToolResult(
            ok=True,
            state=target,
            missing=[],
            data=self._booking_snapshot(booking),
        )

    async def _confirm(
        self,
        booking: Optional[AppointmentModel],
        state: Optional[BookingState],
        raw_args: dict[str, Any],
    ) -> ToolResult:
        _EmptyInput.model_validate(raw_args)
        if booking is None or state is None or booking.start_time is None:
            return ToolResult(
                ok=False,
                state=state or BookingState.BOOKING_REQUESTED,
                reason=Reason.NOT_FOUND,
            )

        in_progress = next_state(state, Event.CONFIRM)
        tz_name = booking.timezone or await self.service._get_operating_timezone()
        try:
            booked = await self.service.book_selected_slot(
                booking.id,
                self.conversation_id,
                self.session_id,
                booking.start_time,
                tz_name,
            )
        except SlotUnavailable:
            failed_state = next_state(in_progress, Event.BOOKING_FAILED)
            booking.state = failed_state.value
            booking.status = BookingStatus.FAILED.value
            booking.start_time = None
            booking.end_time = None
            await self.session.commit()
            return ToolResult(
                ok=False,
                state=failed_state,
                reason=Reason.SLOT_TAKEN,
                data=self._booking_snapshot(booking),
            )
        except Exception as exc:
            return ToolResult(
                ok=False,
                state=BookingState(booking.state),
                reason=reason_from_exception(exc),
                data={"message": str(exc)},
            )

        final_state = next_state(in_progress, Event.BOOKING_SUCCEEDED)
        return ToolResult(
            ok=True,
            state=final_state,
            data=self._booking_snapshot(booked),
        )

    async def _reschedule(
        self,
        booking: Optional[AppointmentModel],
        state: Optional[BookingState],
        raw_args: dict[str, Any],
    ) -> ToolResult:
        if booking is None or state is None:
            return ToolResult(ok=False, state=BookingState.BOOKING_REQUESTED, reason=Reason.NOT_FOUND)
        args = RescheduleArgs.model_validate(raw_args)
        try:
            updated = await self.service.reschedule_booking(
                booking.id, self.conversation_id, self.session_id, args.start_time
            )
        except Exception as exc:
            return ToolResult(
                ok=False,
                state=state,
                reason=reason_from_exception(exc),
                data={"message": str(exc)},
            )
        target = next_state(state, Event.RESCHEDULED)
        return ToolResult(ok=True, state=target, data=self._booking_snapshot(updated))

    async def _cancel(
        self,
        booking: Optional[AppointmentModel],
        state: Optional[BookingState],
        raw_args: dict[str, Any],
    ) -> ToolResult:
        _EmptyInput.model_validate(raw_args)
        if booking is None or state is None:
            return ToolResult(ok=False, state=BookingState.BOOKING_REQUESTED, reason=Reason.NOT_FOUND)

        if state == BookingState.BOOKING_IN_PROGRESS:
            return ToolResult(
                ok=False,
                state=state,
                reason=Reason.CALENDAR_IN_PROGRESS,
                data=self._booking_snapshot(booking),
            )

        target = next_state(state, Event.CANCEL)
        if booking.status == BookingStatus.CONFIRMED.value:
            try:
                cancelled = await self.service.cancel_booking(
                    booking.id, self.conversation_id, self.session_id
                )
            except Exception as exc:
                return ToolResult(
                    ok=False,
                    state=state,
                    reason=reason_from_exception(exc),
                    data={"message": str(exc)},
                )
            return ToolResult(
                ok=True,
                state=target,
                data={"direct_email": self.service.NAV_DIRECT_EMAIL, **self._booking_snapshot(cancelled)},
            )

        booking.status = BookingStatus.CANCELLED.value
        booking.state = target.value
        if self.service._reservations_available():
            await release_reservations(self.session, booking.id)
        await self.session.commit()
        return ToolResult(
            ok=True,
            state=target,
            data={"direct_email": self.service.NAV_DIRECT_EMAIL, **self._booking_snapshot(booking)},
        )
