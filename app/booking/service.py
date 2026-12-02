"""Persistent booking state, real availability, and idempotent confirmation."""

import asyncio
import re
import uuid
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    import phonenumbers
except ImportError:
    phonenumbers = None
try:
    from email_validator import EmailNotValidError, validate_email
except ImportError:
    class EmailNotValidError(ValueError):
        pass

    class _ValidatedEmail:
        def __init__(self, email: str):
            self.normalized = email.strip().lower()

    def validate_email(email: str, check_deliverability: bool = False):
        if "@" not in email or "." not in email:
            raise EmailNotValidError("Invalid email address")
        return _ValidatedEmail(email)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.booking.calendar import (
    CalendarError,
    CalendarEventNotFound,
    CalendarNotConfigured,
    CalendarRateLimitError,
    CalendarUnavailableError,
    CalendarProvider,
    GoogleCalendarProvider,
)
from app.booking.schemas import (
    AppointmentAvailability,
    AppointmentDetails,
    AppointmentSlot,
    BookingResponseCategory,
    BookingState,
    BookingStatus,
)
from app.conversation.guest_sessions import hash_session_token
from app.booking.reservations import (
    SlotReservationConflict,
    confirm_reservation,
    get_consumable_reservation,
    mark_reservation_processing,
    release_reservations,
    reserve_slot,
    reserved_ranges,
    intervals_overlap,
    sweep_expired_reservations,
)
from app.booking.topic_normalizer import LLMTopicNormalizer
from app.core.config import Settings, settings
from app.core.logging import logger
from app.db.models import AppointmentModel, ConversationModel, EmailOTPVerificationModel, GuestSessionModel, MessageModel


class BookingNotFound(Exception):
    """Booking is not owned by this active conversation/session."""


class InvalidBookingRequest(Exception):
    """Selected appointment data is invalid."""


class InvalidPhoneNumber(InvalidBookingRequest):
    """Phone number failed validation for a specific reason."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(AppointmentBookingService.phone_validation_message(reason))


class EmailVerificationRequired(InvalidBookingRequest):
    """Availability or booking needs a persisted email verification record."""


EMAIL_VERIFICATION_REQUIRED_MESSAGE = "Verify the appointment email address before continuing."


class SlotUnavailable(Exception):
    """The selected slot is no longer available."""

    def __init__(self, availability: AppointmentAvailability):
        super().__init__("Selected appointment slot is unavailable.")
        self.availability = availability


class AppointmentBookingService:
    REQUIRED_FIELDS = ("issue", "name", "email", "company_name", "phone")
    FIELD_QUESTIONS = {
        "issue": "What would you like to discuss with Nav?",
        "name": "May I have your name?",
        "email": "What email address should I use for the calendar invitation?",
        "company_name": "What is your company or organization called?",
        "phone": "What phone number can Nav use to reach you? Please include the number with its country/ISD code (e.g. +1 for US or +44 for UK).",
    }
    FIELD_RETRY = {
        "email": "That doesn't look like an email address. Please send one like contact@navthethi.com.",
        "phone": "I couldn't read a valid phone number there. Please include the number with its country/ISD code (e.g. +1 415 555 2671).",
        "name": "I didn't catch a name. Please send your name, e.g. Hemant or Priya Sharma.",
        "company_name": "I didn't catch your company or organization name. What is your company or organization called?",
    }
    FIELD_QUERY_COMPANY_PATTERN = re.compile(
        r"\b(?:"
        r"what(?:'s|\s+is)\s+(?:the\s+)?(?:name\s+of\s+my|my)\s+(?:company|organization|organisation|firm|workplace)|"
        r"what\s+(?:company|organization|organisation)\s+(?:do\s+you\s+have|did\s+i\s+(?:say|give|tell)|am\s+i\s+from|do\s+i\s+work\s+(?:for|at))|"
        r"which\s+company\s+(?:do\s+i\s+work\s+for|did\s+i\s+give|is\s+mine)|"
        r"(?:do\s+you\s+know|tell\s+me)\s+(?:the\s+name\s+of\s+my|my)\s+(?:company|organization|organisation)|"
        r"who\s+do\s+i\s+work\s+for|"
        r"name\s+of\s+my\s+company"
        r")\b",
        re.IGNORECASE
    )
    FIELD_QUERY_NAME_PATTERN = re.compile(
        r"\b(?:"
        r"what(?:'s|\s+is)\s+my\s+name|"
        r"what\s+name\s+(?:do\s+you\s+have|did\s+i\s+give)|"
        r"who\s+am\s+i|"
        r"(?:do\s+you\s+know|tell\s+me)\s+my\s+name"
        r")\b",
        re.IGNORECASE
    )
    FIELD_QUERY_EMAIL_PATTERN = re.compile(
        r"\b(?:"
        r"what(?:'s|\s+is)\s+my\s+(?:email|email\s+address|mail)|"
        r"what\s+email\s+(?:do\s+you\s+have|did\s+i\s+give|address\s+did\s+i\s+give)|"
        r"which\s+email\s+did\s+i\s+provide|"
        r"(?:do\s+you\s+know|tell\s+me)\s+my\s+email"
        r")\b",
        re.IGNORECASE
    )
    FIELD_QUERY_PHONE_PATTERN = re.compile(
        r"\b(?:"
        r"what(?:'s|\s+is)\s+my\s+(?:phone|phone\s+number|mobile|mobile\s+number|number)|"
        r"what\s+(?:phone|number)\s+(?:do\s+you\s+have|did\s+i\s+give)|"
        r"(?:do\s+you\s+know|tell\s+me)\s+my\s+(?:phone|number)"
        r")\b",
        re.IGNORECASE
    )
    FIELD_QUERY_ISSUE_PATTERN = re.compile(
        r"\b(?:"
        r"what(?:'s|\s+is)\s+(?:the\s+reason\s+for\s+(?:our|the|my)\s+meeting|my\s+meeting\s+reason|the\s+topic|my\s+issue|my\s+problem)|"
        r"what\s+are\s+we\s+(?:meeting\s+about|discussing)|"
        r"what\s+(?:reason|topic|issue)\s+did\s+i\s+give|"
        r"why\s+are\s+we\s+meeting"
        r")\b",
        re.IGNORECASE
    )
    # Rule 22: Intended wording when phone callback verification is enabled
    PHONE_CALLBACK_PREFERENCE_PROMPT = (
        "The meeting will take place over Google Meet, but if you'd prefer to receive a phone call from Nav, "
        "I can set it up that way too. Please let me know if a callback works for you."
    )
    WHY_REQUIRED_PATTERN = re.compile(
        r"\b(?:why\s+(?:do\s+you\s+need|is\s+it\s+necessary|are\s+these\s+needed|is\s+this\s+needed|do\s+we\s+need|"
        r"must\s+i\s+provide|should\s+i\s+give|do\s+i\s+have\s+to\s+provide|are\s+you\s+asking\s+for)|"
        r"why\s+(?:the\s+)?(?:details|information|info|email|phone|number|name|company|reason)|"
        r"what\s+(?:do\s+you\s+need|will\s+you\s+do\s+with)\s+(?:this|these|the|my)\s+(?:details|information|info|email|phone|number|name)|"
        r"why\s+(?:is\s+that|do\s+you\s+ask))\b",
        re.IGNORECASE
    )
    OTP_VERIFICATION_PATTERN = re.compile(
        r"\b(?:\d{4,6}|code\s*(?:is\s*)?[:\s]*\d{4,6}|verify\s*(?:code)?\s*[:\s]*\d{4,6}|verified)\b",
        re.IGNORECASE
    )
    EXPLICIT_BOOKING_PATTERN = re.compile(
        r"\b(?:(?:book|schedule|set\s+up|arrange)\s+(?:(?:me|us)\s+)?(?:an?|another|a\s+follow[- ]up)?\s*(?:appointment|consultation|meeting|call|session|slot|(?:quick\s+)?sync)|"
        r"(?:book|schedule|set\s+up)\s+(?:(?:me|us)\s+)?(?:a\s+)?(?:quick\s+)?(?:meeting|call|time|sync)\s+with\s+(?:the\s+)?(?:nav|him)|"
        r"(?:book|schedule)\s+(?:with\s+)?(?:the\s+)?(?:nav|him)|"
        r"^(?:please\s+)?(?:an?\s+)?(?:appointment|consultation)\s+with\s+(?:the\s+)?(?:nav|him)\s*(?:please)?[.!?]*$|"
        r"(?:let's|can\s+we|could\s+we|i'd\s+like\s+to|want\s+to)\s+(?:arrange|schedule|set\s+up|book)\s+(?:that|the|a|another|a\s+follow[- ]up)?\s*(?:meeting|appointment|call|session)|"
        r"(?:book|schedule)\s+now|"
        r"(?:get|put)\s+(?:a|the)\s+meeting\s+on\s+(?:the\s+)?calendar|"
        r"(?:go\s+ahead\s+and\s+)?(?:schedule|book)\s+it|"
        r"(?:i'd|i\s+would|can\s+i|could\s+i|want\s+to|like\s+to|need\s+to)\s+(?:book|schedule|set\s+up)\s+(?:(?:me|us)\s+)?(?:an?|another|a\s+follow[- ]up)?\s*(?:appointment|meeting|consultation|call|session|time|(?:quick\s+)?sync))\b",
        re.IGNORECASE
    )
    IMPLICIT_TALK_NAV_PATTERN = re.compile(
        r"\b(?:"
        r"(?:want(?:\s+to)?|like\s+to|would\s+like\s+to|hope\s+to|wish\s+to|can\s+i|could\s+i|need(?:\s+to)?|have\s+to|how\s+can\s+i|how\s+do\s+i)\s+"
        r"(?:discuss\s+(?:.+?\s+)?with\s+(?:the\s+)?(?:nav|him)|"
        r"speak\s+(?:directly\s+)?(?:with|to)\s+(?:the\s+)?(?:nav|him)|"
        r"communicate\s+(?:directly\s+)?(?:with|to)\s+(?:the\s+)?(?:nav|him)|"
        r"talk\s+(?:directly\s+)?(?:with|to)\s+(?:the\s+)?(?:nav|him)|"
        r"meet\s+(?:with\s+)?(?:the\s+)?(?:nav|him)|"
        r"(?:have|get\s+on)\s+a\s+(?:quick\s+)?(?:chat|call|conversation|meeting|sync)\s+with\s+(?:the\s+)?(?:nav|him)|"
        r"connect\s+(?:directly\s+)?with\s+(?:the\s+)?(?:nav|him)|"
        r"call\s+(?:up\s+)?(?:the\s+)?(?:nav|him)|"
        r"phone\s+(?:the\s+)?(?:nav|him)|"
        r"reach\s+(?:out\s+to\s+)?(?:the\s+)?(?:nav|him)|"
        r"contact\s+(?:the\s+)?(?:nav|him)|"
        r"invite\s+(?:the\s+)?(?:nav|him)\b|"
        r"have\s+(?:the\s+)?(?:nav|him)\s+(?:on|as\s+(?:a|an|our)|at|for)\b|"
        r"get\s+in\s+touch\s+with\s+(?:the\s+)?(?:nav|him))|"
        r"(?:please\s+)?invite\s+(?:the\s+)?(?:nav|him)\b|"
        r"(?:want|would\s+like|need|wish)\s+(?:the\s+)?(?:nav|him)\s+to\s+(?:personally\s+|directly\s+)?(?:review|advise|guide|evaluate|look\s+at|assess)(?:\s+(?:our|the|my))?|"
        r"(?:can|could)\s+(?:the\s+)?(?:nav|him)\s+(?:personally\s+|directly\s+)?(?:advise|review|guide|evaluate|help)(?:\s+(?:our|the|my|us))?|"
        r"(?:want|would\s+like|need)\s+(?:the\s+)?(?:nav(?:'s)?|his)\s+(?:direct\s+|personal\s+)?(?:guidance|advisory|advice|involvement|review)|"
        r"(?:can|could)\s+(?:nav|him)\s+call\s+me|"
        r"arrange\s+(?:some\s+)?time\s+with\s+(?:the\s+)?(?:nav|him)|"
        r"(?:need|want|would\s+like)\s+a\s+discussion\s+with\s+(?:the\s+)?(?:nav|him)"
        r")\b",
        re.IGNORECASE
    )
    NAV_DIRECT_EMAIL = "contact@navthethi.com"
    BOOKING_INTENT_PATTERN = EXPLICIT_BOOKING_PATTERN
    CANCEL_PATTERN = re.compile(
        r"\b(?:cancel|stop|abort|abandon)\s+(?:(?:my|the|this|current|existing)\s+)?"
        r"(?:booking|appointment|meeting|call|session|workflow)\b|"
        r"\b(?:changed?\s+(?:my|our)\s+mind|change\s+mind)(?!\s*[,.;:\-]?\s*(?:(?:actually|now|instead|i\'d|i\s+would|i|we|please|let\'s|can\s+(?:you|we)?|could\s+(?:you|we)?|may\s+(?:i|we)?)\s+)*(?:like\s+to\s+|want\s+to\s+|need\s+to\s+)?(?:book|schedule|set\s+up|meet|have\s+an?\s+appointment|send|share|give|provide|show|email|get|access|link|url|assessment|smaf|dma7t))\b|"
        r"\b(?:don't|do\s+not|won't|will\s+not)\s+(?:want\s+(?:to\s+)?)?(?:continue|proceed)\s+(?:with\s+)?(?:the\s+)?(?:booking|appointment|meeting|call|session|workflow|setup)\b|"
        r"\b(?:don't|do\s+not)\s+want\s+(?:to\s+)?(?:book|meet|schedule|invite|an?\s+appointment|a\s+meeting|a\s+call)\b|"
        r"\b(?:no\s+longer\s+want|forget\s+it|never\s*mind|nevermind|cancel\s+it|drop\s+it)\b|"
        r"^(?:cancel|stop|abort)(?:\s+(?:it|this|that|now|here|please))?[.!?]*$|"
        r"^(?:cancel\s+it|never\s*mind|nevermind|no|nope|no\s+thanks|no\s+thank\s+you|not\s+now|not\s+right\s+now|not\s+interested)\b|"
        r"\b(?:withdraw|cancel)\s+(?:my\s+)?(?:request|booking|appointment|meeting)\b",
        re.IGNORECASE
    )
    # Rule 21. Evaluates the phone-call preference. Answers that NEGATE a call
    # are matched first at the call site: several of them contain affirmative
    # tokens ("please don't call", "sure, but no call") and must never resolve
    # to a wanted call.
    CALL_PREFERENCE_NEGATIVE_PATTERN = re.compile(
        r"\b(?:no|nope|not\s+really|not\s+needed|not\s+necessary|no\s+thanks|no\s+thank\s+you|"
        r"prefer\s+email|email\s+only|rather\s+not)\b"
        r"|\b(?:don'?t|dont|do\s+not|never|won'?t|will\s+not)\s+call\b"
        r"|\bcall\b(?:\s+\w+){0,4}?\s+(?:don'?t|dont|do\s+not|not|never)\b"
        r"|\bno\s+call\b|\bskip\s+the\s+call\b|\bwithout\s+a\s+call\b",
        re.IGNORECASE
    )
    CALL_PREFERENCE_AFFIRMATIVE_PATTERN = re.compile(
        r"\b(?:yes|yed|yess|ues|tes|yea|ya|yup|yeah|yep|sure|please|call\s+me|i\s+would|definitely|absolutely|of\s+course)\b",
        re.IGNORECASE
    )
    ASSESSMENT_ACCESS_PATTERN = re.compile(
        r"\b(?:"
        r"(?:send|share|give|provide|show|email|get|drop|post|paste)\s+(?:me\s+|us\s+)?(?:the\s+|a\s+)?(?:(?:strategic\s+maturity\s+)?assessment|smaf|dma7t)\s+(?:link|url)\b|"
        r"(?:send|share|give|provide|show|email|get|drop|post|paste)\s+(?:me\s+|us\s+)?(?:the\s+|a\s+)?(?:link|url)\s+(?:to|for)\s+(?:the\s+)?(?:(?:strategic\s+maturity\s+)?assessment|smaf|dma7t)\b|"
        r"(?:can\s+(?:you\s+)?|could\s+(?:you\s+)?|please\s+)?(?:share|send|give|provide)\s+(?:me\s+|us\s+)?(?:the\s+)?(?:assessment|smaf|dma7t)\s+(?:link|url)\b|"
        r"(?:what\s+is|what's)\s+(?:the\s+)?(?:link|url)\s+(?:to|for)\s+(?:the\s+)?(?:(?:strategic\s+maturity\s+)?assessment|smaf|dma7t)\b|"
        r"\b(?:link|url)\s+(?:to|for)\s+(?:the\s+)?(?:(?:strategic\s+maturity\s+)?assessment|smaf|dma7t)\b|"
        r"\b(?:the\s+)?(?:(?:strategic\s+maturity\s+)?assessment|smaf|dma7t)\s+(?:link|url)\b|"
        r"(?:give|grant|get|provide)\s+(?:me\s+|us\s+)?access\s+to\s+(?:the\s+)?(?:(?:strategic\s+maturity\s+)?assessment|smaf|dma7t)\b|"
        r"\baccess\s+to\s+(?:the\s+)?(?:(?:strategic\s+maturity\s+)?assessment|smaf|dma7t)\b|"
        r"(?:where|how)\s+(?:can|do|to|should)\s+(?:i|we|one|someone)?\s*(?:take|fill|complete|access|find|start|do)\s+(?:the\s+)?(?:(?:strategic\s+maturity\s+)?assessment|smaf|dma7t)\b|"
        r"(?:where|how)\s+(?:is|to\s+find|to\s+get|to\s+access)\s+(?:the\s+)?(?:(?:strategic\s+maturity\s+)?assessment|smaf|dma7t)\b|"
        r"(?:i'd\s+like\s+to|i\s+(?:want|need|would\s+like|am\s+ready)\s+to)\s+(?:take|fill|complete|start|do)\s+(?:the\s+)?(?:(?:strategic\s+maturity\s+)?assessment|smaf|dma7t)\b|"
        r"\b(?:dma7t\s+(?:link|url)|(?:link|url)\s+(?:to|for)\s+dma7t)\b"
        r")",
        re.IGNORECASE
    )

    CONTEXTUAL_LINK_REQUEST_PATTERN = re.compile(
        r"\b(?:send|share|give|provide|show|email|get|drop|paste)\s+(?:me\s+|us\s+)?(?:the\s+|that\s+|a\s+)?(?:link|url)\b|"
        r"^\W*(?:the\s+|that\s+)?(?:link|url)(?:\s+please)?\W*$|"
        r"\bwhere(?:'s|\s+is)\s+(?:the\s+|that\s+)?(?:link|url)\b",
        re.IGNORECASE,
    )
    NON_ASSESSMENT_LINK_CONTEXT_PATTERN = re.compile(
        r"\b(?:book|booking|appointment|meeting|call|schedule|calendar|slot|nav|him|webinar|register|registration|recording|episode|podcast)\b",
        re.IGNORECASE,
    )

    @classmethod
    def is_contextual_assessment_link_request(
        cls, text: Optional[str], recent_assistant_messages: Optional[List[str]]
    ) -> bool:
        """A bare 'send me the link' counts as an assessment-link request when the
        assessment/SMAF was recently recommended and the message is not about booking or events."""
        if not text or not isinstance(text, str):
            return False
        if not cls.CONTEXTUAL_LINK_REQUEST_PATTERN.search(text):
            return False
        if cls.NON_ASSESSMENT_LINK_CONTEXT_PATTERN.search(text):
            return False
        recent = [(m or "") for m in (recent_assistant_messages or [])][-6:]
        return any(
            re.search(r"nav\.ac/dma7t|strategic maturity assessment|\bsmaf\b", m, re.IGNORECASE)
            for m in recent
        )

    @classmethod
    def is_assessment_access_request(cls, text: Optional[str]) -> bool:
        """Check if message is an explicit assessment or SMAF access/link request."""
        if not text or not isinstance(text, str):
            return False
        return bool(cls.ASSESSMENT_ACCESS_PATTERN.search(text.strip()))

    AVAILABILITY_CONFIRMATION_PATTERN = re.compile(
        r"^(?:"
        r"yes(?:\s+please)?|yed|yess|ues|tes|yea|ya|yup|yeah|yep|sure|okay|ok|certainly|definitely|"
        r"sounds\s+good|that\s+works\s+for\s+me|that\s+would\s+be\s+great|"
        r"let's\s+proceed|let's\s+do\s+it|go\s+ahead|all\s+set|"
        r"i\s+would|i\s+am\s+good\s+with\s+that|please\s+do|book\s+it|please\s+book\s+it"
        r")"
        r"(?:\s*(?:[,;:!?-]?\s*(?:please|let's\s+(?:proceed|do\s+it)|go\s+ahead|book\s+it))?)?"
        r"[.!?]?$",
        re.IGNORECASE,
    )

    @classmethod
    def is_availability_confirmation_message(cls, text: Optional[str]) -> bool:
        """Detect clear affirmative replies to a booking offer or availability prompt."""
        if not text or not isinstance(text, str):
            return False

        normalized = " ".join(text.strip().split())
        if not normalized:
            return False

        lowered = normalized.lower()
        if re.search(r"\b(?:not\s+yet|maybe|perhaps|not\s+sure|depends|i\s+have\s+a\s+question|i\s+need\s+to\s+think|later)\b", lowered):
            return False
        if re.search(r"\b(?:question|clarify|more\s+info|need\s+details|details?)\b", lowered):
            return False

        return bool(cls.AVAILABILITY_CONFIRMATION_PATTERN.fullmatch(normalized))

    CANCELLATION_STATUS_PATTERN = re.compile(
        r"\b(?:"
        r"(?:is|was|has)\s+(?:my|the|this|that)?\s*(?:appointment|booking|meeting|call|session|workflow)\s+(?:been\s+)?cancelled(?:\s+now)?|"
        r"did\s+(?:you|we)\s+cancel\s+(?:my|the|this|that)?\s*(?:appointment|booking|meeting|call|session|workflow|it)|"
        r"is\s+it\s+cancelled(?:\s+now)?|"
        r"has\s+it\s+been\s+cancelled(?:\s+now)?|"
        r"did\s+the\s+cancellation\s+(?:go\s+through|succeed|work)|"
        r"(?:confirm|verify|check)\s+(?:if\s+)?(?:my|the)?\s*(?:appointment|booking|meeting)\s+is\s+cancelled"
        r")\b",
        re.IGNORECASE
    )
    BOOKING_STATUS_PATTERN = re.compile(
        r"\b(?:"
        r"(?:is|was|has|do\s+i\s+have|did\s+we)\s+(?:my|an?|the)?\s*(?:appointment|booking|meeting|call|session)\s+(?:been\s+)?(?:booked|confirmed|scheduled)\b|"
        r"did\s+(?:we|you)\s+finish\s+booking|"
        r"is\s+(?:it|everything)\s+booked|"
        r"is\s+my\s+meeting\s+set\s+up|"
        r"do\s+i\s+have\s+an?\s+appointment\s+scheduled"
        r")\b",
        re.IGNORECASE
    )
    RESUME_BOOKING_PATTERN = re.compile(
        r"\b(?:"
        r"(?:return|go\s+back|get\s+back|back|resume|continue|finish|proceed)\s+(?:to|with|on)?\s*(?:the\s+)?(?:booking|scheduling|arranging|appointment|meeting|setup)\b|"
        r"(?:can\s+we|could\s+we|let's|i'd\s+like\s+to|i\s+want\s+to)\s+(?:return|go\s+back|get\s+back|resume|continue|finish|proceed)\s+(?:to|with)?\s*(?:the\s+)?(?:booking|scheduling|arranging|appointment|meeting)\b|"
        r"(?:let's|can\s+we|could\s+we|i'd\s+like\s+to|want\s+to)\s+(?:book|schedule)\s+(?:the\s+)?(?:meeting|appointment|call)\s+now\b|"
        r"back\s+to\s+(?:the\s+)?(?:meeting|appointment|booking)\b"
        r")",
        re.IGNORECASE
    )
    CAN_PROCEED_WITHOUT_PATTERN = re.compile(
        r"\b(?:"
        r"(?:can\s+(?:i|we)|could\s+(?:i|we)|is\s+it\s+possible\s+to|do\s+i\s+have\s+to|may\s+i)\s+"
        r"(?:proceed|continue|book|schedule|set\s+up|do\s+this|arrange)\s+"
        r"without\s+(?:an?\s+)?(?:email|mail|e-mail|phone|number|mobile|details?|info)?|"
        r"(?:can\s+(?:i|we)|could\s+(?:i|we))\s+skip\s+(?:the\s+)?(?:email|mail|e-mail|phone|number|mobile|details?|step)|"
        r"without\s+(?:an?\s+)?(?:email|mail|e-mail|phone|number|mobile)\b|"
        r"(?:don't|do\s+not|have\s+no)\s+(?:have\s+)?(?:an?\s+)?(?:email|mail|e-mail|phone|number|mobile)\b|"
        r"(?:(?:still\s+)?(?:don't|do\s+not|won't|prefer\s+not\s+to|rather\s+not)\s+(?:want\s+to\s+)?(?:share|give|provide)\s+(?:my\s+)?(?:email|mail|e-mail|phone|number|mobile)[^.?!]*?[.?!]?\s*can\s+(?:i|we)\s+(?:proceed|continue|book|schedule|do\s+this))|"
        r"(?:can\s+(?:i|we)\s+(?:proceed|continue|book|schedule|do\s+this)[^.?!]*?[.?!]?\s*(?:(?:i|we)\s+)?(?:still\s+)?(?:don't|do\s+not|won't|prefer\s+not\s+to|rather\s+not)\s+(?:want\s+to\s+)?(?:share|give|provide)\s+(?:my\s+)?(?:email|mail|e-mail|phone|number|mobile))"
        r")",
        re.IGNORECASE
    )
    EXPLICIT_CONTACT_REQUEST_PATTERN = re.compile(
        r"\b(?:"
        r"(?:what(?:'s|\s+is)|give\s+me|share|provide|tell\s+me)\s+(?:nav(?:'s)?|his|the)?\s*(?:direct\s+)?(?:email|e-mail|mail|contact|phone|number|address)|"
        r"how\s+(?:can|do)\s+i\s+(?:contact|reach|email|message|write\s+to)\s+(?:nav|him)|"
        r"can\s+i\s+(?:have\s+)?(?:his|nav's|an?)\s*(?:email|contact)|"
        r"(?:his|nav's)\s+email\s+address"
        r")\b",
        re.IGNORECASE
    )
    PRIVACY_REFUSAL_PATTERN = re.compile(
        r"\b(?:"
        r"(?:that'?s|that\s+is|it'?s|it\s+is|this\s+is)\s+(?:private|confidential|sensitive|personal|none\s+of\s+your\s+business)\b|"
        r"^(?:that'?s|that\s+is|it'?s|it\s+is|this\s+is)?\s*(?:private|confidential|sensitive|none\s+of\s+your\s+business)[.!?]*$|"
        r"(?:prefer|want|need|keep\s+(?:it|my\s+details)?|due\s+to|for)\s+privacy\b|"
        r"(?:prefer\s+not\s+to\s+say|rather\s+not\s+say|won'?t\s+say|not\s+saying)\b|"
        r"(?:not|un|don'?t\s+feel|do\s+not\s+feel)\s*comfortable\s+(?:providing|sharing|giving|with\s+(?:giving|sharing|providing|that|this))"
        r"(?:\s+(?:about|my|our|any|a|the|these|this|that)?\s*(?:personal|private|confidential|sensitive|contact)?\s*(?:name|email|mail|e-mail|phone|number|mobile|contact|info|information|inforamtion|details|dteails|detials|company|anything|data|that|this))?|"
        r"(?:i|we|i'd|i\s+would|let's\s+not|lets\s+not)?\s*"
        r"(?:don'?t|do\s+not|won'?t|will\s+not|refuse\s*(?:to)?|cannot|can'?t|prefer\s+not\s+to|rather\s+not|not\s+(?:willing|ready|going)\s+to|unwilling\s+to)"
        r"\s+(?:(?:want|wish|like|plan|intend|going|feel\s+like)\s+(?:to\s+)?)?"
        r"(?:give|giving|share|sharing|provide|providing|drop|disclose|disclosing|reveal|revealing|enter|send|tell)"
        r"(?:\s+(?:about|to\s+you|you|my|our|any|a|the|these|such|this|that|me|here))*"
        r"(?:\s+(?:personal|private|confidential|sensitive|contact|contacting|company))?"
        r"\s*(?:name|email|mail|e-mail|phone|number|mobile|contact|info|information|inforamtion|details|dteails|detials|company|data|anything|that|this)\b|"
        r"no\s+(?:personal|private|contact)?\s*(?:name|phone|number|mobile|email|mail|contact\s+info|details|dteails|detials|info|information|company)|"
        r"(?:not\s+(?:giving|sharing|providing|disclosing))"
        r"(?:\s+(?:about|my|our|any|a|the|these|this|that))*"
        r"(?:\s+(?:personal|private|contact))?"
        r"\s*(?:name|email|mail|e-mail|phone|number|mobile|details|dteails|detials|info|information|company|anything|that)\b|"
        r"(?:keep\s+(?:my|our|it)?\s*(?:details|info|information|data)?\s*private|for\s+privacy\s+reasons|due\s+to\s+privacy|prefer\s+privacy|privacy\s+reasons)\b|"
        r"(?:can\s+i|can\s+we|may\s+i)\s+(?:just\s+)?(?:contact|email|reach|message|write\s+to)\s+(?:nav|him)\s*(?:directly)?\s*(?:instead)?\b|"
        r"(?:what\s+is|give\s+me|share|provide)\s+(?:his|nav's|the)\s+(?:direct\s+)?(?:email|mail|contact)\b|"
        r"(?:contact|email)\s+(?:him|nav)\s+directly(?:\s+instead)?\b"
        r")",
        re.IGNORECASE
    )
    OBJECTION_PATTERN = re.compile(
        r"\b(?:"
        r"i(?:'m|\s+am)\s+(?:not\s+(?:satisfied|statisified|convinced|persuaded)|unconvinced|skeptical|unsatisfied|unhappy|disappointed|not\s+buying)|"
        r"(?:not|un)\s*(?:satisfied|statisified)\s+with\s+(?:your|this|the)\s+(?:answer|response|explanation)|"
        r"(?:this|that)\s+(?:doesn't|does\s+not|didn't|won't)\s+(?:solve|help|address|resolve|fix)\s+(?:my|our)?\s*(?:problem|issue|concern|situation)|"
        r"(?:this|that)\s+doesn't\s+help|(?:this|that)\s+is\s+not\s+helpful|"
        r"(?:that|it|this)\s+sounds?\s+too\s+(?:generic|vague|broad|high-level|basic|theoretical)|"
        r"too\s+(?:generic|boilerplate|high-level)\b|"
        r"you\s+(?:haven't|have\s+not|don't|do\s+not|didn't)\s+(?:understood|understand|get|address)\s+(?:my|our)\s+(?:situation|problem|issue|point|context)|"
        r"you\s+missed\s+(?:my|the)\s+point|"
        r"i\s+(?:disagree|don't\s+agree|do\s+not\s+agree)(?:\s+with\s+(?:your|that|the)\s+(?:conclusion|recommendation|point|answer|view))?|"
        r"why\s+should\s+(?:i|we)\s+(?:trust|believe)\s+(?:this|your)\s+(?:recommendation|advice|conclusion|answer)|"
        r"(?:you\s+are|you're)\s+just\s+(?:selling|pushing)\s+(?:me\s+)?(?:a\s+)?(?:framework|assessment|pitch|service)|"
        r"just\s+a\s+sales\s+pitch|sounds\s+like\s+a\s+sales\s+pitch|"
        r"what\s+evidence\s+(?:supports\s+that|do\s+you\s+have|is\s+there)|where(?:'s|\s+is)\s+(?:your|the)\s+evidence|prove\s+it|"
        r"(?:i\s+)?don't\s+think\s+an?\s+assessment\s+will\s+help|an?\s+assessment\s+won't\s+help|"
        r"(?:i|we)\s+already\s+spent\s+(?:a\s+lot\s+of\s+money|\$?\d+[\w,.]*)\s+and\s+got\s+no\s+results|"
        r"spent\s+(?:almost|nearly)?\s*\$?\d+[\w,.]*\s+with\s+no\s+(?:results|roi|improvement)|"
        r"still\s+(?:not\s+convinced|don't\s+buy)|don't\s+buy\s+it|"
        r"you\s+(?:still\s+)?haven't\s+(?:addressed|answered|resolved|explained)|you\s+didn't\s+answer|that's\s+not\s+what\s+i\s+asked"
        r")\b",
        re.IGNORECASE
    )
    QUESTION_STARTER_PATTERN = re.compile(
        r"^\s*(?:"
        r"who|what|where|when|why|how|which|whose|whom|"
        r"can|could|would|will|should|shall|may|might|must|"
        r"is|are|am|was|were|do|does|did|have|has|had|"
        r"tell\s+me|explain|describe|clarify|show\s+me"
        r")\b",
        re.IGNORECASE,
    )
    INQUIRY_QUESTION_PATTERN = re.compile(
        r"\b(?:what\s+is|what\s+are|what\s+does|what\s+can|what\s+would|what\s+will|what\s+was|what\s+were|"
        r"who\s+is|who\s+are|who\s+was|who\s+were|who\s+can|who\s+will|who\s+would|"
        r"where\s+is|where\s+are|where\s+can|where\s+do|where\s+does|where\s+will|where\s+would|"
        r"when\s+is|when\s+are|when\s+can|when\s+will|when\s+would|when\s+do|when\s+does|"
        r"why\s+is|why\s+do|why\s+does|why\s+would|why\s+should|why\s+are|"
        r"how\s+much|how\s+does|how\s+do|how\s+can|how\s+is|how\s+are|how\s+will|how\s+would|how\s+long|"
        r"can\s+(?:you|we|i|nav)|could\s+(?:you|we|i|nav)|would\s+(?:you|we|i|nav|this)|"
        r"should\s+(?:we|i|you)|will\s+(?:you|we|nav)|"
        r"tell\s+me|explain|"
        r"first\s+i\s+want\s+to|i\s+want\s+to\s+understand|i\s+want\s+to\s+know|let\s+me\s+understand|"
        r"understand\s+what\s+exactly|understand\s+the\s+cost|"
        r"cost\s+of\s+nav|expertise\s+of\s+nav|nav's\s+expertise|nav's\s+cost|"
        r"what\s+(?:exactly\s+)?(?:his|nav's)\s+expertise|what\s+(?:does\s+)?nav\s+charge)\b|"
        r"\?",
        re.IGNORECASE
    )
    RESCHEDULE_PATTERN = re.compile(
        r"\b(?:reschedule|change|move)\s+(?:(?:my|the|this|current|existing)\s+)?"
        r"(?:booking|appointment|meeting|call)\b",
        re.IGNORECASE
    )
    EMAIL_PATTERN = re.compile(
        r"\b[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        re.IGNORECASE
    )
    PHONE_PATTERN = re.compile(r"(?<!\w)\+?\d[\d\s().-]{5,}\d(?!\w)")
    NAME_PATTERN = re.compile(
        r"\b(?:my (?:full )?name is|full name is|i am|i'm|this is)\s+"
        r"([A-Z][A-Za-z'’-]*(?:\s+[A-Z][A-Za-z'’-]*){0,2}?)"
        r"(?=[,.!?]|$|\s+(?:from|at|and|my|i want|i work))",
        re.IGNORECASE
    )
    COMPANY_PATTERN = re.compile(
        r"\b(?:from|my company is|my organization is|my organisation is|"
        r"our company is|our organization is|i work at|company(?:\s+name)?\s*[:=])\s+"
        r"(.+?)(?=[,.!?]|\s+(?:my email|email is|and my|and i|i want|we want|my phone|phone number)\b|$)",
        re.IGNORECASE
    )
    ISSUE_PATTERN = re.compile(
        r"\b(?:discuss|talk about|regarding|meeting about|my issue is|i want to discuss|like to discuss|we want to discuss|help with)\s+"
        r"(.+?)(?=[.!?]|$)",
        re.IGNORECASE
    )
    REQUESTED_TIME_TEXT_PATTERN = re.compile(
        r"\b(?:(?:today|tomorrow|monday|tuesday|wednesday|thursday|friday|"
        r"saturday|sunday|20\d{2}-\d{2}-\d{2})"
        r"(?:\s+at\s+(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*[ap]m)?|"
        r"(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*[ap]m)\b",
        re.IGNORECASE
    )
    BOOKING_WRAPPER_PATTERN = re.compile(
        r"^(?:"
        r"(?:yes\s*,?\s*)?"
        r"(?:please\s+)?"
        r"(?:(?:i'd|i\s+would|we'd|we\s+would)\s+(?:like\s+to\s+)?)?"
        r"(?:(?:i|we)\s+(?:want|need|wish|hope)\s+(?:to\s+)?)?"
        r"(?:(?:can|could|may)\s+(?:i|we)\s+)?(?:(?:i'm|we're)\s+looking\s+to\s+)?"
        r"(?:(?:book|schedule|set\s+up|arrange|make|have|request|plan|organize|get)\s+(?:(?:me|us)\s+)?|(?:i|we)\s+need\s+)?"
        r"(?:an?\s+)?(?:quick\s+)?(?:appointment|meeting|call|session|consultation|sync|time|chat|(?:a\s+)?follow[- ]up)\s*"
        r"(?:with\s+(?:the\s+)?(?:nav(?:\s+thethi)?|him)\s*)?"
        r"(?:to\s+(?:discuss|talk\s+about)|discussing|talking\s+about|regarding|about|on|for)\s+"
        r")",
        re.IGNORECASE
    )
    INTENT_WRAPPER_PATTERN = re.compile(
        r"^(?:"
        r"(?:(?:i|we)\s+(?:want|need|would\s+like|have|had)\s+to\s+(?:discuss|talk\s+about)\s+(?:regarding\s+|about\s+)?)|"
        r"(?:(?:can|could|may)\s+(?:i|we)\s+(?:discuss|talk\s+about)\s+(?:regarding\s+|about\s+)?)|"
        r"(?:to\s+(?:discuss|talk\s+about)\s+(?:regarding\s+|about\s+)?)|"
        r"(?:(?:discussing|talking\s+about|regarding|about)\s+)|"
        r"(?:(?:i\s+want\s+to|we\s+want\s+to|i\s+would\s+like\s+to|we\s+would\s+like\s+to|i'd\s+like\s+to)\s+)|"
        r"(?:(?:i|we)\s+(?:am|are|have\s+been)\s+(?:struggling\s+with|facing|dealing\s+with|having\s+trouble\s+with)\s+)|"
        r"(?:(?:i|we)\s+need\s+help\s+(?:with|on)\s+)"
        r")",
        re.IGNORECASE
    )

    @classmethod
    def is_valid_company_name(cls, cand: Optional[str], issue: Optional[str] = None) -> bool:
        """Validate that candidate string is plausibly a company/organization name.

        Rejects questions, conversational phrases, meeting reasons, sentences,
        and strings overlapping with the appointment issue.
        """
        if not cand or not isinstance(cand, str):
            return False
        clean = cand.strip().rstrip(".?! \t\n\r")
        if len(clean) < 2 or len(clean) > 100:
            return False

        # Reject questions
        if "?" in cand or cls.INQUIRY_QUESTION_PATTERN.search(clean):
            return False
        if re.match(
            r"^(?:what|why|how|who|when|where|which|can|could|would|will|is|are|do|does|did|should|may)\b",
            clean,
            re.IGNORECASE
        ):
            return False

        # Reject conversational filler, acknowledgments, objections, refusals, cancellations
        if re.fullmatch(
            r"(?:yes|no|nope|sure|ok|okay|yep|yeah|thanks|thank\s+you|please|hello|hi|hey|bye|goodbye|definitely|certainly|none|n/a|na|nil)[.!]?",
            clean,
            re.IGNORECASE
        ):
            return False

        # Reject personal sentences / introductory clauses / meeting reason statements
        if re.match(
            r"^(?:i\s+am|i'm|we\s+are|we're|i\s+want|we\s+want|i\s+need|we\s+need|"
            r"i\s+would\s+like|we\s+would\s+like|i\s+have|we\s+have|i\s+don'?t|we\s+don'?t|"
            r"i\s+think|we\s+think|i\s+prefer|my\s+problem|my\s+issue|our\s+problem|our\s+issue|"
            r"my\s+name|the\s+reason\s+for|we\s+previously|as\s+we\s+discussed)\b",
            clean,
            re.IGNORECASE
        ):
            return False

        # Reject problem/issue-like descriptions
        if re.search(
            r"\b(?:problem|issue|challenge|struggling|facing|integrating\s+ai|business\s+operation|"
            r"operational|discuss|talk\s+about|regarding|meeting|consultation|transformation\s+roadmap|"
            r"schedule|appointment|book\s+(?:an?\s+)?appointment)\b",
            clean,
            re.IGNORECASE
        ):
            return False

        # Reject contact details (emails, phone numbers, urls)
        if cls.EMAIL_PATTERN.search(clean) or cls.PHONE_PATTERN.search(clean) or "http" in clean.lower():
            return False

        # Reject candidate matching the meeting issue exactly
        if issue:
            clean_issue = issue.strip().rstrip(".?! \t\n\r").lower()
            clean_cand = clean.lower()
            if clean_cand == clean_issue:
                return False

        # Diagnostic only (no effect on the result): record which code path accepted this company value.
        try:
            import sys

            logger.info(
                "company_candidate_accepted value=%r caller=%s via=%s",
                clean,
                sys._getframe(1).f_code.co_name,
                sys._getframe(2).f_code.co_name,
            )
        except Exception:
            pass

        return True

    @classmethod
    def is_valid_person_name(cls, cand: Optional[str]) -> bool:
        """Validate a user's name (1 to 4 tokens; single names like 'Hemant' and full names are both valid)."""
        if not cand or not isinstance(cand, str):
            return False
        if "?" in cand or cls.INQUIRY_QUESTION_PATTERN.search(cand) or cls.OBJECTION_PATTERN.search(cand):
            return False
        clean = " ".join(cand.strip().rstrip(".! \t\n\r").split())
        if len(clean) < 2 or len(clean) > 80:
            return False
        words = clean.split()
        if not (1 <= len(words) <= 4):
            return False
        if not re.fullmatch(r"[A-Za-z][A-Za-z'’ -]{1,78}", clean):
            return False
        if cls.EMAIL_PATTERN.search(clean) or cls.PHONE_PATTERN.search(clean) or "http" in clean.lower():
            return False
        first_w = words[0].lower()
        if first_w in (
            "not", "no", "never", "just", "so", "very", "really", "also", "still", "already", "none",
            "what", "who", "why", "how", "where", "when", "which", "whose", "whom",
            "is", "are", "am", "was", "were", "do", "does", "did", "can", "could", "would", "will", "should",
            "my", "your", "his", "her", "our", "their", "its", "this", "that", "these", "those",
        ):
            return False
        if re.search(
            r"\b(?:book|schedule|meeting|appointment|call|consultation|nav|ivan|thethi|company|corp|inc|ltd|"
            r"yes|no|sure|please|ok|okay|yep|yeah|definitely|certainly|hello|hi|hey|thanks|thank you|"
            r"satisfied|unsatisfied|statisified|convinced|disagree|disappointed|happy|skeptical|"
            r"facing|dealing|having|struggling|seeking|running|building|problem|issue|challenge|business|ai|agent|name)\b",
            clean,
            re.IGNORECASE,
        ):
            return False
        if any(w.lower().endswith("ing") for w in words):
            return False
        if any(
            w.lower() in (
                "a", "an", "the", "in", "on", "at", "for", "to", "of", "with", "so", "you", "me",
                "my", "your", "is", "am", "are", "was", "were", "what", "who", "why", "how",
            )
            for w in words
        ):
            return False
        return True

    _PLACEHOLDER_EMAIL_DOMAINS = frozenset({
        "example.com", "example.org", "example.net", "example.edu",
        "test.com", "test.org", "test.net",
        "domain.com", "email.com", "sample.com", "placeholder.com",
        "fake.com", "invalid.com", "localhost",
    })
    _PLACEHOLDER_EMAIL_TLDS = (".example", ".test", ".invalid", ".localhost")
    _PLACEHOLDER_EMAIL_EXACT = frozenset({
        "name@company.com", "email@company.com", "user@company.com",
        "you@company.com", "yourname@company.com", "john.doe@company.com",
        "jane.doe@company.com", "contact@company.com",
    })

    @classmethod
    def is_valid_booking_email(cls, cand: Optional[str]) -> bool:
        """Validate email syntax AND block RFC 2606 / LLM placeholder addresses (e.g. hemant@example.com)."""
        if not cand or not isinstance(cand, str):
            return False
        raw = cand.strip()
        if not raw or "@" not in raw:
            return False
        try:
            normalized = validate_email(raw, check_deliverability=False).normalized.lower()
        except EmailNotValidError:
            return False
        if normalized in cls._PLACEHOLDER_EMAIL_EXACT:
            return False
        local, _, domain = normalized.partition("@")
        if not local or not domain:
            return False
        if domain in cls._PLACEHOLDER_EMAIL_DOMAINS or domain.endswith(cls._PLACEHOLDER_EMAIL_TLDS):
            return False
        return True

    @classmethod
    def is_factual_media_lookup(cls, text: Optional[str]) -> bool:
        """
        Check if a text is a one-off factual media lookup, podcast episode search,
        profile query, contact-info request, or other non-business informational query.
        Such queries must NOT become persistent business objectives across turns.
        """
        if not text or not isinstance(text, str):
            return False
        clean = text.strip()
        if not clean:
            return False

        # 1. Media / podcast / video / episode search patterns
        if re.search(
            r"\b(?:"
            r"(?:share|give|send|provide|find|show|get|post)\s+(?:me\s+)?(?:the\s+)?(?:link|url|episode|video|recording|podcast)\b|"
            r"(?:link|url)\s+(?:to|for)\s+(?:the\s+)?(?:episode|podcast|video|webinar|show)\b|"
            r"(?:episode|podcast|video)\s+(?:featuring|with|about|titled|where|discussing)\b|"
            r"(?:where\s+can\s+i\s+(?:watch|listen|find|view))\b|"
            r"^(?:watch\s+)?episode\s+\d+\b|"
            r"(?:watch\s+on\s+youtube|episode\s+\d+\s+on\s+youtube)|"
            r"(?:latest|recent|next)\s+episode"
            r")",
            clean,
            re.IGNORECASE
        ):
            return True

        # 2. Profile / identity / background queries
        if re.search(
            r"\b(?:"
            r"who\s+is\s+nav(?:\s+thethi)?|"
            r"what\s+is\s+nav(?:'s)?\s+background|"
            r"where\s+does\s+nav\s+live|"
            r"where\s+is\s+nav\s+based|"
            r"tell\s+me\s+about\s+nav(?:\s+thethi)?|"
            r"whose\s+digital\s+twin\s+are\s+you"
            r")\b",
            clean,
            re.IGNORECASE
        ):
            return True

        # 3. Pure contact / social media requests
        if re.search(
            r"\b(?:"
            r"(?:give|share|send|provide)\s+(?:me\s+)?(?:nav(?:'s)?\s+)?(?:email|phone|contact|linkedin|social\s+media)\b|"
            r"(?:what\s+is\s+(?:nav(?:'s)?\s+)?(?:email|phone|linkedin|contact))\b|"
            r"(?:how\s+(?:can|do)\s+i\s+(?:contact|reach|email|call)\s+nav)\b"
            r")",
            clean,
            re.IGNORECASE
        ):
            return True

        return False

    # A topic clause ends where the user starts a new personal-intent clause
    # (e.g. "... in my business, I need to talk to Nav"). A captured reason must
    # never absorb that second clause.
    _TOPIC_CLAUSE_BOUNDARY_PATTERN = re.compile(
        r"(?:\s*[,;]\s*(?:(?:and|but|then|so|because|since|also)\s+)?"
        r"|\s+(?:and|but|then|so|because|since|also)\s+)"
        r"(?:i|we|he|she|they|you)\s+"
        r"(?:'d|'m|'re|'ll|am|is|are|was|were|have|has|had|need|needs|"
        r"want|wants|would|will|can|could|should|must|plan|plans|hope|"
        r"hopes|like|wish|intend|hear|hears|think|thinks|feel|feels|believe|believes|know|knows)\b",
        re.IGNORECASE,
    )

    # Full personal clauses (subject + finite verb) are not valid meeting topics.
    _TOPIC_CLAUSE_PATTERN = re.compile(
        r"(?:^|[,;]\s*|\s+(?:and|but|then)\s+)"
        r"(?:i|we|he|she|they|you)\s+"
        r"(?:'d|'m|'re|'ll|am|is|are|was|were|have|has|had|need|needs|"
        r"want|wants|would|will|can|could|should|must|plan|plans|hope|"
        r"hopes|like|wish|intend)\b",
        re.IGNORECASE,
    )

    # Deictic references carry no meeting topic on their own ("regarding this").
    _DEICTIC_TOPIC_PATTERN = re.compile(
        r"^(?:this|that|it|these|those|them|him|her|us|me|you|there)$",
        re.IGNORECASE,
    )

    # Bare abstract nouns need a determiner when composed into "regarding ...".
    _ARTICLE_NOUN_PATTERN = re.compile(
        r"^(?:problem|issue|challenge|need|difficulty|trouble|question|concern|"
        r"gap|opportunity|plan|strategy|idea|project|initiative|goal|request|"
        r"topic|area|matter)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _trim_topic_clause(cls, text: str) -> str:
        """Keep only the topic clause and drop a following personal-intent clause."""
        boundary = cls._TOPIC_CLAUSE_BOUNDARY_PATTERN.search(text)
        if boundary:
            text = text[:boundary.start()]
        return text.strip().rstrip(" ,;:-")

    @classmethod
    def _looks_like_clean_topic(cls, topic: str) -> bool:
        """Reject topics that are full clauses or too long to compose naturally."""
        if not topic or len(topic.split()) > 20:
            return False
        return not cls._TOPIC_CLAUSE_PATTERN.search(topic)

    @classmethod
    def _topic_display(cls, topic: str) -> str:
        """Prepare a normalized topic for natural sentence composition."""
        display = cls._as_gerund_phrase(topic)
        if cls._ARTICLE_NOUN_PATTERN.match(display) and not re.match(
            r"^(?:the|a|an|my|our|your|their|his|her|this|that)\b",
            display,
            re.IGNORECASE,
        ):
            display = f"the {display}"
        return display

    # ------------------------------------------------------------------ #
    # Hybrid topic extraction: deterministic rules first; a cheap LLM     #
    # proposal only when the rules fail, and any proposal is re-validated #
    # by the same deterministic rules before use.                         #
    # ------------------------------------------------------------------ #
    @classmethod
    def _topic_llm_fallback_eligible(cls, message: str) -> bool:
        """Only free-form descriptive text may reach the LLM proposal step.

        Messages the regex layer already classifies confidently (contact
        requests, inquiries, contact data, greetings, cancellations) never
        cost an LLM call.
        """
        text = (message or "").strip()
        if len(text) < 12 or not (5 <= len(text.split()) <= 80):
            return False
        if cls.EMAIL_PATTERN.search(text) or cls.PHONE_PATTERN.search(text):
            return False
        if (
            cls.is_pure_contact_request(text)
            or cls.is_factual_media_lookup(text)
            or cls.INQUIRY_QUESTION_PATTERN.search(text)
            or cls.NAME_PATTERN.search(text)
            or cls.CANCEL_PATTERN.search(text)
        ):
            return False
        return True

    async def _extract_issue_with_llm_fallback(self, message: str) -> Optional[str]:
        """Deterministic extraction first; LLM proposal only when it fails.

        Guarantees: the LLM can only *propose*; a proposal is accepted only
        after passing the deterministic validation pipeline
        (normalize_meeting_reason + clean-topic check). Any LLM unavailability
        or nonsense degrades to the deterministic result (None → generic intake).
        """
        candidate = self._extract_issue_from_user_message(message)
        if candidate is not None and self._looks_like_clean_topic(candidate):
            return candidate
        if not self.config.APPOINTMENT_TOPIC_LLM_FALLBACK:
            return None
        if not self._topic_llm_fallback_eligible(message):
            return None
        normalizer = self.topic_normalizer
        if normalizer is None:
            normalizer = LLMTopicNormalizer()
            self.topic_normalizer = normalizer
        try:
            proposal = await normalizer.extract_topic(message)
        except Exception:  # noqa: BLE001 - booking intake must never depend on the LLM
            logger.warning("LLM topic proposer raised unexpectedly")
            return None
        if not proposal:
            return None
        normalized = self.normalize_meeting_reason(proposal)
        if normalized and self._looks_like_clean_topic(normalized):
            logger.info(
                "LLM topic fallback produced a validated meeting topic (%d words)",
                len(normalized.split()),
            )
            return normalized
        logger.info("LLM topic fallback proposal was rejected by deterministic validation")
        return None

    @classmethod
    def normalize_meeting_reason(cls, text: Optional[str]) -> Optional[str]:
        """Normalize a meeting reason by stripping booking intent wrappers and conversational prefixes."""
        if not text or not isinstance(text, str):
            return None
        clean = text.strip()
        # ADDED: Reject internal system triggers
        if clean == "__booking_inactivity_timeout__":
            return None
        if (
            cls.is_assessment_access_request(clean)
            or cls.is_pure_contact_request(clean)
            or cls.is_factual_media_lookup(clean)
        ):
            return None
        # Rule 25: Podcast Guest Appearance normalization
        if re.search(
            r"\b(?:podcast\s+(?:guest|appearance)|guest\s+(?:appearance|on\s+(?:(?:the|nav's|his)\s+)?(?:podcast|show)|on\s+nav's)|"
            r"be\s+(?:a\s+)?guest|appear\s+on\s+(?:(?:the|nav's|his)\s+)?(?:podcast|show)|guest\s+speaker)\b",
            clean,
            re.IGNORECASE
        ):
            return "Podcast Guest Appearance"
        # Reject bare booking action commands
        if re.match(
            r"^(?:please\s+)?(?:book|schedule|set\s+up|arrange)\s+(?:an?\s+|a\s+)?(?:appointment|meeting|call|consultation|session|follow[- ]up)?[.?!]*$",
            clean,
            re.IGNORECASE
        ):
            return None
        # Strip conversational greetings/addressee prefixes (e.g. 'Nav, ', 'Hi Nav, ')
        clean = re.sub(
            r"^(?:(?:hi|hello|hey|dear)\s+)?(?:nav(?:\s+thethi)?|ivan)\s*[,:-]\s*",
            "",
            clean,
            flags=re.IGNORECASE
        ).strip()
        clean = re.sub(r"^(?:hi|hello|hey)\s*[,:-]?\s*", "", clean, flags=re.IGNORECASE).strip()
        # Strip booking wrapper prefix (e.g. 'I want to book a meeting with Nav to discuss...')
        clean = cls.BOOKING_WRAPPER_PATTERN.sub("", clean).strip()
        # Strip intent wrapper prefix (e.g. 'We want to discuss...')
        clean = cls.INTENT_WRAPPER_PATTERN.sub("", clean).strip()
        clean = clean.rstrip(".?! \t\n\r")
        # Reject long introductory context before clause trimming; this is the
        # existing fail-safe against storing a full self-introduction.
        if len(clean) > 100:
            return None
        clean = cls._trim_topic_clause(clean)
        if (
            not clean
            or cls.is_pure_contact_request(clean)
            or cls.is_factual_media_lookup(clean)
            or cls._DEICTIC_TOPIC_PATTERN.match(clean)
            or len(clean) < 3
        ):
            return None
        # Reject raw summary / informational commands at the start of string
        if re.search(
            r"^(?:summarize|recap|give\s+me\s+a\s+summary|summary\s+of|tell\s+me\s+about)\b",
            clean,
            re.IGNORECASE
        ):
            return None
        # Reject topic-switch or meta phrases
        if re.search(
            r"^(?:something\s+else|another\s+topic|a\s+different\s+topic|different\s+topic|"
            r"other\s+(?:things|topics)|something\s+different|another\s+thing|different\s+things|"
            r"new\s+topic|a\s+new\s+topic)\b",
            clean,
            re.IGNORECASE
        ):
            return None
        # Reject strings that are too long to be a concise meeting reason (introductory context bleed).
        # Legitimate meeting topics are rarely more than ~100 characters.
        if len(clean) > 100:
            return None
        return clean

    # Bare action verbs that may appear at the start of an extracted meeting reason
    _BARE_VERB_PATTERN = re.compile(
        r"^(integrate|implement|deploy|adopt|use|leverage|explore|build|develop|"
        r"improve|scale|optimise|optimize|transform|automate|streamline|"
        r"establish|create|design|migrate|modernise|modernize|restructure|"
        r"consolidate|align|evaluate|assess|review|reduce|increase|drive)(\b.*)",
        re.IGNORECASE
    )

    @classmethod
    def _as_gerund_phrase(cls, text: str) -> str:
        """Convert a bare-infinitive verb phrase to its gerund form for natural sentence composition.
        e.g. 'integrate AI into our CX department' → 'integrating AI into our CX department'
        If text does not start with a known bare verb, it is returned unchanged.
        """
        m = cls._BARE_VERB_PATTERN.match(text)
        if not m:
            return text
        verb = m.group(1)
        rest = m.group(2)  # everything after the verb (may be empty or start with space)
        # Build gerund: drop trailing 'e' before adding 'ing' (integrate→integrating, use→using)
        # but keep 'e' when verb ends in 'ee', 'oe', or 'ye' (none in our list, safe to ignore)
        if verb.endswith("e") and not verb.endswith("ee"):
            gerund = verb[:-1] + "ing"
        else:
            gerund = verb + "ing"
        # Preserve original casing of the first letter
        if verb[0].isupper():
            gerund = gerund[0].upper() + gerund[1:]
        return gerund + rest

    @classmethod
    def _format_meeting_intro(cls, reason: Optional[str], missing_fields: Optional[list[str]] = None) -> str:
        """Format the opening booking intro sentence naturally with the normalized meeting reason."""
        field_labels = {
            "issue": "the reason for your meeting",
            "name": "your name",
            "email": "email address",
            "company_name": "company name",
            "phone": "mobile number",
        }
        if missing_fields:
            needed_labels = [field_labels[f] for f in missing_fields if f in field_labels]
            if len(needed_labels) > 1:
                needed_str = ", ".join(needed_labels[:-1]) + f", and {needed_labels[-1]}"
            elif needed_labels:
                needed_str = needed_labels[0]
            else:
                needed_str = "a few details"
        else:
            needed_str = "the reason for your meeting, your name, email address, company name, and mobile number"

        if not reason:
            return f"Of course. To arrange a meeting with Nav, I'll need a few details first: {needed_str}. "
        norm = cls.normalize_meeting_reason(reason)
        if not norm:
            return f"Of course. To arrange a meeting with Nav, I'll need a few details first: {needed_str}. "
        clean = norm.strip().rstrip(".?!")
        if not cls._looks_like_clean_topic(clean):
            return f"Of course. To arrange a meeting with Nav, I'll need a few details first: {needed_str}. "
        if re.search(r"\bfollow[- ]up\s+(?:discussion|meeting|conversation|call)?\s*(?:with\s+nav)?\b", clean, re.IGNORECASE):
            return f"Of course. To arrange a follow-up meeting with Nav, I'll need a few details: {needed_str}. "
        elif re.match(r"^(?:to\s+discuss|discussing)\b", clean, re.IGNORECASE):
            prefix = "to discuss " if re.match(r"^to\s+discuss\b", clean, re.IGNORECASE) else "discussing "
            body = re.sub(r"^(?:to\s+discuss|discussing)\s+", "", clean, flags=re.IGNORECASE)
            return f"Of course. To arrange a meeting with Nav {prefix}{body}, I'll need a few details: {needed_str}. "
        elif re.match(r"^discuss\b", clean, re.IGNORECASE):
            body = re.sub(r"^discuss\s+", "", clean, flags=re.IGNORECASE)
            return f"Of course. To arrange a meeting with Nav to discuss {body}, I'll need a few details: {needed_str}. "
        else:
            display = cls._topic_display(clean)
            return f"Of course. To arrange a meeting with Nav regarding {display}, I'll need a few details: {needed_str}. "

    @classmethod
    def _format_meeting_context(cls, reason: Optional[str]) -> str:
        """Format the contextual meeting reason for privacy refusal or direct email alternatives."""
        if not reason:
            return ""
        norm = cls.normalize_meeting_reason(reason)
        if not norm:
            return ""
        clean = norm.strip().rstrip(".?!")
        if not cls._looks_like_clean_topic(clean):
            return ""
        if re.match(r"^(?:to\s+discuss|discussing)\b", clean, re.IGNORECASE):
            topic = re.sub(r'^(?:to\s+discuss|discussing)\s+', '', clean, flags=re.IGNORECASE)
            return f" to discuss {topic}"
        elif re.match(r"^discuss\b", clean, re.IGNORECASE):
            topic = re.sub(r'^discuss\s+', '', clean, flags=re.IGNORECASE)
            return f" to discuss {topic}"
        display = cls._topic_display(clean)
        return f" regarding {display}"

    _GENERIC_BOOKING_PLACEHOLDER_PATTERN = re.compile(
        r"^(?:"
        r"(?:general\s+)?(?:inquiry|enquiry|discussion|meeting|call|appointment|consultation|chat|sync|invitation|invite|booking|scheduling|connection|connect)"
        r"(?:\s+(?:with|for|to)\s+(?:the\s+)?(?:nav(?:\s+thethi)?|him))?|"
        r"(?:calling|phoning|connecting|talking|speaking|meeting|chatting|reaching(?:\s+out)?|contacting|inviting|booking|scheduling|getting\s+in\s+touch)"
        r"(?:\s+(?:with|to|out\s+to))?\s+(?:the\s+)?(?:nav(?:\s+thethi)?|him)|"
        r"(?:want(?:ing)?|would\s+like|looking)\s+to\s+(?:connect|meet|talk|speak|call|chat|invite)\s+(?:with\s+|to\s+)?(?:the\s+)?(?:nav(?:\s+thethi)?|him)"
        r")[.?!,\s]*$",
        re.IGNORECASE,
    )

    @classmethod
    def is_generic_booking_placeholder(cls, text: Optional[str]) -> bool:
        """Return True if text is a generic placeholder rather than a real meeting topic."""
        if not text or not isinstance(text, str):
            return False
        clean = " ".join(text.strip().split())
        if not clean:
            return False
        return bool(cls._GENERIC_BOOKING_PLACEHOLDER_PATTERN.fullmatch(clean))

    @classmethod
    def is_pure_contact_request(cls, message: str) -> bool:
        """Check if message is simply a request to contact/call/meet/book/invite Nav without a substantive topic."""
        if not message or not isinstance(message, str):
            return False
        msg_clean = message.strip()
        if cls.is_generic_booking_placeholder(msg_clean):
            return True
        is_contact = (
            bool(re.search(
                r"\b(?:call|phone|connect|connecting|talk|talking|speak|speaking|meet|meeting|chat|chatting|reach|reaching|contact|contacting|invite|inviting|get\s+in\s+touch)\s+(?:with\s+|to\s+|out\s+to\s+)?(?:the\s+)?(?:nav|him)\b",
                msg_clean,
                re.IGNORECASE
            ))
            or bool(cls.IMPLICIT_TALK_NAV_PATTERN.search(msg_clean))
            or bool(cls.BOOKING_INTENT_PATTERN.search(msg_clean))
            or bool(re.search(
                r"^(?:(?:yes|sure|okay|ok|please)\s*,?\s*)?"
                r"(?:(?:i'd|i\s+would|can\s+i|could\s+i|want\s+to|like\s+to|wish\s+to|hope\s+to|please)\s+)?"
                r"(?:book|schedule|set\s+up|make|arrange|have|get)\s+(?:(?:me|us)\s+)?(?:it|this|that|an?\s+)?(?:appointment|consultation|call|meeting|chat|time|slot|(?:a\s+)?follow[- ]up)?"
                r"(?:\s+(?:with\s+(?:the\s+)?(?:nav|him)|for\s+(?:me|us)))?[.?!,\s]*$",
                msg_clean,
                re.IGNORECASE
            ))
            or bool(re.search(
                r"\b(?:book|schedule|set\s+up|arrange)\s+(?:(?:me|us)\s+)?(?:it|this|that|an?\s+appointment|consultation|meeting|call|slot|(?:a\s+)?follow[- ]up)\b",
                msg_clean,
                re.IGNORECASE
            ))

        )
        if not is_contact:
            return False

        has_discuss_topic = bool(re.search(r"\bdiscuss\s+([A-Za-z0-9\s_-]+?)\s+with\s+(?:the\s+)?(?:nav|him)\b", msg_clean, re.IGNORECASE))
        has_substantive_topic = bool(re.search(
            r"\b(?:about|regarding|discussing|to\s+discuss|"
            r"to\s+(?:speak|present|join|attend|appear|keynote|my|our|a|an)|"
            r"for\s+(?:a|an|my|our)|as\s+(?:a|an|our)|on\s+(?:my|our|a|an))\s+([^.!?]+)",
            msg_clean,
            re.IGNORECASE
        )) or has_discuss_topic
        return not has_substantive_topic

    @classmethod
    def is_resume_booking_request(cls, text: Optional[str]) -> bool:
        """Check if message is an intent to resume booking, excluding explicit negations."""
        if not text or not isinstance(text, str):
            return False
        if not cls.RESUME_BOOKING_PATTERN.search(text):
            return False
        if re.search(
            r"\b(?:don'?t|do\s+not|won'?t|will\s+not|refuse\s+to|stop)\s+(?:want\s+to\s+)?(?:return|go\s+back|get\s+back|resume|continue|finish|proceed)\b",
            text,
            re.IGNORECASE,
        ):
            return False
        return True

    # Words that mean "this is a question/comment about the booking, not a value".
    _NOT_A_FIELD_VALUE = re.compile(
        r"\b(?:what|why|how|who|where|when|which|reason|topic|status|episode|podcast|appearance|"
        r"public|about|regarding|meeting|appointment|book|schedule|call|cancel|skip|nav|ivan|thethi|"
        r"yes|no|sure|please|ok|okay|hello|hi|hey|thanks|thank|help|problem|issue|challenge)\b",
        re.IGNORECASE,
    )

    @classmethod
    def message_fits_booking_field(cls, message: str, pending_field: Optional[str]) -> bool:
        """Does this message plausibly carry a value for the booking detail being collected?

        Used by the orchestrator to decide whether a turn belongs to the booking form or
        should go to the normal pipeline. A False means: do NOT answer with a canned retry.
        """
        msg = (message or "").strip()
        if not msg:
            return False
        # Any recognizable detail keeps the turn in the form (multi-field messages included).
        if cls.EMAIL_PATTERN.search(msg):
            return True
        if re.search(r"(?:\d[\s().-]*){7,}", msg):
            return True
        if cls.NAME_PATTERN.search(msg) or cls.COMPANY_PATTERN.search(msg) or cls.ISSUE_PATTERN.search(msg):
            return True
        if pending_field == "issue":
            return True  # free-form meeting reason
        clean = msg.rstrip(".?! \t\n\r")
        words = clean.split()
        if pending_field == "name":
            first_part = re.split(r"[,;\n]+", clean)[0].strip()
            parts = first_part.split()
            return bool(
                1 <= len(parts) <= 3
                and len(first_part) <= 40
                and re.fullmatch(r"[A-Za-z][A-Za-z'\\u2019 -]{1,78}", first_part)
                and not cls._NOT_A_FIELD_VALUE.search(first_part)
                and not any(w.lower().endswith("ing") for w in parts)
                and not any(w.lower() in ("a", "an", "the", "in", "on", "at", "for", "to", "of", "with", "so", "you", "me") for w in parts)
            )
        if pending_field == "company_name":
            return bool(
                1 <= len(words) <= 6
                and len(clean) <= 80
                and "?" not in msg
                and not cls._NOT_A_FIELD_VALUE.search(clean)
            )
        return False

    @classmethod
    def classify_booking_response(
        cls,
        user_message: str,
        current_field: Optional[str] = None,
        booking: Optional["AppointmentModel"] = None,
    ) -> BookingResponseCategory:
        """Context-aware classification of user message during booking workflow.

        Categories:
        - PROVIDED_DETAIL: User provided the requested field or contact detail.
        - PRIVACY_REFUSAL: User declines to share personal or sensitive details.
        - SKIP_REQUEST: User asks to skip or bypass the current field or step.
        - CLARIFICATION_REQUEST: User asks why information is needed or how it is used.
        - BOOKING_CANCELLATION: User explicitly wants to cancel or abandon booking.
        - UNRELATED_OR_AMBIGUOUS: Unrelated questions, off-topic chat, or ambiguous messages.
        """
        if not user_message or not isinstance(user_message, str):
            return BookingResponseCategory.UNRELATED_OR_AMBIGUOUS

        msg = user_message.strip()

        # If it's an assessment access request, it's not a booking detail / refusal
        if cls.is_assessment_access_request(msg):
            return BookingResponseCategory.UNRELATED_OR_AMBIGUOUS

        # 1. Clarification Request
        if (
            cls.WHY_REQUIRED_PATTERN.search(msg)
            or re.search(
                r"\bwhy\s+(?:is\s+(?:this|it|that|these)\s+(?:needed|required|necessary)|do\s+you\s+need|is\s+it\s+necessary|must\s+i|should\s+i|do\s+i\s+have\s+to|are\s+you\s+asking|ask|require|want)\b",
                msg,
                re.IGNORECASE,
            )
            or re.search(
                r"\bwhat\s+(?:do\s+you\s+need|will\s+you\s+do\s+with|is\s+it\s+for|are\s+these\s+for)\b",
                msg,
                re.IGNORECASE,
            )
        ):
            return BookingResponseCategory.CLARIFICATION_REQUEST

        # 2. Skip Request
        if cls.CAN_PROCEED_WITHOUT_PATTERN.search(msg) or re.search(
            r"\b(?:can\s+(?:i|we)|could\s+(?:i|we)|let'?s|please)?\s*(?:skip|bypass|omit|leave\s+blank|proceed\s+without|continue\s+without)\b",
            msg,
            re.IGNORECASE,
        ):
            return BookingResponseCategory.SKIP_REQUEST

        # 3. Privacy Refusal
        # Layer 1: Deterministic regex pattern matching
        if cls.PRIVACY_REFUSAL_PATTERN.search(msg):
            return BookingResponseCategory.PRIVACY_REFUSAL

        # Layer 2: Contextual privacy refusal when a specific field is being collected
        if current_field in ("email", "phone", "name", "company_name", "issue"):
            clean_short = msg.rstrip(".?! \t\n\r").lower()
            if re.fullmatch(
                r"(?:i'd\s+|i\s+would\s+)?rather\s+not|"
                r"(?:i\s+)?prefer\s+not\s+to(?:\s+say|\s+provide|\s+share)?|"
                r"(?:i'm\s+|i\s+am\s+)?not\s+comfortable(?:\s+with\s+that|\s+with\s+this)?|"
                r"(?:that'?s|it'?s|this\s+is)?\s*(?:private|confidential|sensitive)|"
                r"no\s+(?:email|phone|number|mobile|company|name|details|info)|"
                r"(?:i\s+)?(?:don'?t|do\s+not)\s+have\s+(?:an?\s+)?(?:email|phone|company|number)|"
                r"(?:i\s+)?(?:won'?t|will\s+not|refuse\s+to)\s+(?:share|give|provide)(?:\s+(?:that|it|this))?|"
                r"let's\s+not\s+share\b.*",
                clean_short,
                re.IGNORECASE,
            ):
                return BookingResponseCategory.PRIVACY_REFUSAL

        # 4. Booking Cancellation (explicit cancel/stop/abandon intent or mind change)
        if cls.CANCEL_PATTERN.search(msg) and not cls.is_resume_booking_request(msg):
            if booking is not None or re.search(r"\b(?:book|appointment|meeting|call|session|workflow|mind)\b", msg, re.IGNORECASE):
                return BookingResponseCategory.BOOKING_CANCELLATION

        # 5. Provided Detail detection
        if current_field == "email":
            if cls.EMAIL_PATTERN.search(msg) or ("@" in msg and "." in msg.split("@")[-1]):
                return BookingResponseCategory.PROVIDED_DETAIL
        elif current_field == "phone":
            phone_match = cls.PHONE_PATTERN.search(msg)
            if (phone_match and len(phone_match.group(0).strip()) >= 7) or (re.search(r"\d", msg) and len(re.findall(r"\d", msg)) >= 7):
                return BookingResponseCategory.PROVIDED_DETAIL
        elif current_field == "name":
            if cls.NAME_PATTERN.search(msg):
                return BookingResponseCategory.PROVIDED_DETAIL
            clean_cand = msg.rstrip(".?! \t\n\r")
            if (
                re.fullmatch(r"[A-Za-z][A-Za-z'’ -]{1,50}", clean_cand)
                and len(clean_cand.split()) <= 4
                and not cls.INQUIRY_QUESTION_PATTERN.search(clean_cand)
                and not cls.OBJECTION_PATTERN.search(clean_cand)
                and not re.search(r"\b(?:why|what|how|cancel|stop|no|skip)\b", clean_cand, re.IGNORECASE)
            ):
                return BookingResponseCategory.PROVIDED_DETAIL
        elif current_field == "company_name":
            if cls.COMPANY_PATTERN.search(msg):
                return BookingResponseCategory.PROVIDED_DETAIL
            clean_cand = msg.rstrip(".?! \t\n\r")
            if (
                len(clean_cand) <= 80
                and not cls.INQUIRY_QUESTION_PATTERN.search(clean_cand)
                and not cls.OBJECTION_PATTERN.search(clean_cand)
                and not re.search(r"\b(?:why|what|how|cancel|stop|no|skip)\b", clean_cand, re.IGNORECASE)
            ):
                return BookingResponseCategory.PROVIDED_DETAIL
        elif current_field == "issue":
            if cls.ISSUE_PATTERN.search(msg):
                return BookingResponseCategory.PROVIDED_DETAIL
            if cls.normalize_meeting_reason(msg):
                return BookingResponseCategory.PROVIDED_DETAIL

        # General detail check if current_field is None or across fields
        if cls.EMAIL_PATTERN.search(msg) or cls.PHONE_PATTERN.search(msg):
            return BookingResponseCategory.PROVIDED_DETAIL

        # 6. Unrelated or Ambiguous Fallback
        return BookingResponseCategory.UNRELATED_OR_AMBIGUOUS


    def __init__(
        self,
        session: AsyncSession,
        calendar_provider: Optional[CalendarProvider] = None,
        config: Settings = settings,
        topic_normalizer: Optional[LLMTopicNormalizer] = None,
    ):
        self.session = session
        self.calendar = calendar_provider or GoogleCalendarProvider(config)
        self.config = config
        # Lazily constructed so no LLM client is created unless the fallback fires.
        self.topic_normalizer = topic_normalizer

    async def start_booking(
        self,
        conversation_id: uuid.UUID,
        details: AppointmentDetails
    ) -> AppointmentModel:
        result = await self.session.execute(
            select(AppointmentModel)
            .where(
                AppointmentModel.conversation_id == conversation_id,
                AppointmentModel.status == BookingStatus.PENDING.value
            )
            .order_by(AppointmentModel.created_at.desc())
            .with_for_update()
        )
        booking = result.scalars().first()
        if booking is None:
            booking = AppointmentModel(
                id=uuid.uuid4(),
                conversation_id=conversation_id,
                status=BookingStatus.PENDING.value,
                state=BookingState.BOOKING_REQUESTED.value
            )
            self.session.add(booking)

        booking.name = details.name.strip()
        previous_email = booking.email
        try:
            booking.email = validate_email(
                details.email,
                check_deliverability=False
            ).normalized.lower()
        except EmailNotValidError as exc:
            raise InvalidBookingRequest("Please provide a valid email address.") from exc
        if previous_email and previous_email.lower() != booking.email.lower():
            await self._invalidate_email_verification(booking)
        self._set_valid_phone(booking, details.phone)
        booking.company_name = details.company_name.strip()
        booking.issue = details.issue.strip()
        booking.state = BookingState.EMAIL_VERIFICATION_PENDING.value
        await self.session.commit()
        await self._sync_user_memory(booking, conversation_id)
        return booking

    def _handle_field_query(
        self, booking: AppointmentModel, user_message: str
    ) -> Optional[tuple[str, dict]]:
        """Answer questions about collected or missing booking fields directly from structured state."""
        q = user_message.strip()
        matched_field = None
        if self.FIELD_QUERY_COMPANY_PATTERN.search(q):
            matched_field = "company_name"
        elif self.FIELD_QUERY_NAME_PATTERN.search(q):
            matched_field = "name"
        elif self.FIELD_QUERY_EMAIL_PATTERN.search(q):
            matched_field = "email"
        elif self.FIELD_QUERY_PHONE_PATTERN.search(q):
            matched_field = "phone"
        elif self.FIELD_QUERY_ISSUE_PATTERN.search(q):
            matched_field = "issue"

        if matched_field is None:
            return None

        val = getattr(booking, matched_field, None)
        missing = self._missing_fields(booking)
        is_missing = not val

        if matched_field == "company_name":
            if val:
                response = f"Your company name is {val}."
            else:
                response = "You haven't provided your company or organization name yet."
        elif matched_field == "name":
            if val:
                response = f"Your name is {val}."
            else:
                response = "You haven't provided your name yet."
        elif matched_field == "email":
            if val:
                response = f"Your email address is {val}."
            else:
                response = "You haven't provided your email address yet."
        elif matched_field == "phone":
            if val:
                response = f"Your phone number is {val}."
            else:
                response = "You haven't provided your phone number yet."
        elif matched_field == "issue":
            if val:
                response = f"The reason for your meeting with Nav is {val}."
            else:
                response = "You haven't specified the topic for your meeting yet."

        if missing:
            first_missing = missing[0]
            # Use the dynamic, context-aware intro from the booking service
            intro = self._format_meeting_intro(booking.issue, missing)
            if is_missing and first_missing == matched_field:
                response += f" {self.FIELD_QUESTIONS[first_missing]}"
            else:
                response += f" Let's continue: {self.FIELD_QUESTIONS[first_missing]}"
            return (
                response,
                self._chat_metadata(booking, "collecting_details", missing, awaiting_personal_info=True)
            )

        return (
            response,
            self._chat_metadata(booking, "field_query_answered")
        )

    ALREADY_PROVIDED_PATTERN = re.compile(
        r"\balready\s+(?:gave|given|give|provided|sent|shared|told|entered|mentioned|typed)\b",
        re.IGNORECASE,
    )
    _ALREADY_PROVIDED_FIELDS = (
        ("name", "name", re.compile(r"\bname\b", re.IGNORECASE)),
        ("email", "email address", re.compile(r"\b(?:e-?mail|mail)\b", re.IGNORECASE)),
        ("phone", "phone number", re.compile(r"\b(?:phone|mobile|number)\b", re.IGNORECASE)),
        (
            "company_name",
            "company name",
            re.compile(r"\b(?:company|organi[sz]ation|firm)\b", re.IGNORECASE),
        ),
    )

    def _handle_already_provided(
        self, booking: AppointmentModel, user_message: str
    ) -> Optional[tuple[str, dict]]:
        """Answer 'I already gave you my name' from the saved booking record."""
        if not self.ALREADY_PROVIDED_PATTERN.search(user_message):
            return None
        # A message that carries the data itself is an answer, not a complaint.
        if self.EMAIL_PATTERN.search(user_message) or self.PHONE_PATTERN.search(user_message):
            return None
        missing = self._missing_fields(booking)
        match = next((f for f in self._ALREADY_PROVIDED_FIELDS if f[2].search(user_message)), None)
        if match is None:
            first = next((f for f in missing if f != "issue"), None)
            match = next((f for f in self._ALREADY_PROVIDED_FIELDS if f[0] == first), None)
        if match is None:
            return None
        field, label, _ = match
        value = getattr(booking, field, None)
        if value:
            reply = f"You're right, I have your {label} as {value}."
            if missing:
                reply += f" Let's continue: {self.FIELD_QUESTIONS[missing[0]]}"
                return (
                    reply,
                    self._chat_metadata(booking, "collecting_details", missing, awaiting_personal_info=True),
                )
            return reply, self._chat_metadata(booking, "field_query_answered")
        return (
            f"Sorry about that, I don't have your {label} saved yet. {self.FIELD_QUESTIONS[field]}",
            self._chat_metadata(booking, "collecting_details", missing, awaiting_personal_info=True),
        )

    async def handle_chat_turn(
        self,
        conversation_id: uuid.UUID,
        contact_id: Optional[str],
        user_message: str,
        initial_details: Optional[dict[str, Optional[str]]] = None,
        force_booking_intent: bool = False,
        phone_verified: Optional[bool] = None,
        confirmation_context: Optional[dict] = None,
    ) -> Optional[tuple[str, dict]]:
        """Handle booking requests and active detail collection without calling the LLM.

        Note: message-level topic extraction (including the LLM topic fallback)
        runs before the row lock below; no network call is ever made while
        holding SELECT ... FOR UPDATE on the booking row.
        """
        # Extraction depends only on the user message, so compute it before
        # acquiring the booking row lock. The deterministic layer is a handful
        # of regexes; the LLM proposal fires only when the regex layer fails
        # and the cheap eligibility gate accepts the message. The result is
        # consumed at the same guarded capture point as before.
        issue_resolved_externally = bool(
            isinstance(confirmation_context, dict)
            and confirmation_context.get("booking_issue_resolved_by_llm")
        )
        prelock_issue = await self._extract_issue_with_llm_fallback(user_message)
        result = await self.session.execute(
            select(AppointmentModel)
            .where(
                AppointmentModel.conversation_id == conversation_id,
                AppointmentModel.status.in_([BookingStatus.PENDING.value, BookingStatus.CONFIRMED.value])
            )
            .order_by(
                (AppointmentModel.status == BookingStatus.PENDING.value).desc(),
                AppointmentModel.created_at.desc()
            )
            .with_for_update()
        )
        booking = result.scalars().first()
        is_new_booking = False

        if self.CANCELLATION_STATUS_PATTERN.search(user_message):
            if booking is None:
                past_res = await self.session.execute(
                    select(AppointmentModel)
                    .where(AppointmentModel.conversation_id == conversation_id)
                    .order_by(AppointmentModel.created_at.desc())
                )
                past_booking = past_res.scalars().first()
                if past_booking is not None and past_booking.status == BookingStatus.CANCELLED.value:
                    return (
                        "Yes, your appointment has been cancelled. No active appointment is currently scheduled.",
                        {"state": "cancellation_status", "is_cancelled": True}
                    )
                return (
                    "I couldn't find an active appointment to cancel, so no cancellation took place.",
                    {"state": "cancellation_status", "is_cancelled": False, "no_appointment": True}
                )
            elif booking.status == BookingStatus.CONFIRMED.value:
                return (
                    "No, your appointment has not been cancelled yet. Would you like me to cancel it?",
                    self._chat_metadata(booking, "cancellation_status")
                )
            elif booking.status == BookingStatus.PENDING.value:
                return (
                    "No, your appointment booking is currently in progress and has not been cancelled yet. Would you like me to cancel it?",
                    self._chat_metadata(booking, "cancellation_status")
                )

        if self.BOOKING_STATUS_PATTERN.search(user_message):
            if booking is None:
                past_res = await self.session.execute(
                    select(AppointmentModel)
                    .where(AppointmentModel.conversation_id == conversation_id)
                    .order_by(AppointmentModel.created_at.desc())
                )
                past_booking = past_res.scalars().first()
                if past_booking is not None and past_booking.status == BookingStatus.CONFIRMED.value:
                    time_str = past_booking.start_time.strftime("%a, %b %d at %I:%M %p") if past_booking.start_time else "your scheduled time"
                    return (
                        f"Yes, you have an appointment scheduled for {time_str}.",
                        {"state": "booking_status", "is_confirmed": True}
                    )
                return (
                    "You don't currently have an active appointment scheduled or booking in progress. How else can I assist you?",
                    {"state": "booking_status", "is_confirmed": False}
                )
            elif booking.status == BookingStatus.CONFIRMED.value:
                time_str = booking.start_time.strftime("%a, %b %d at %I:%M %p") if booking.start_time else "your scheduled time"
                return (
                    f"Yes, your appointment is confirmed for {time_str}.",
                    self._chat_metadata(booking, "booking_status")
                )
            elif booking.status == BookingStatus.PENDING.value:
                missing_fields = self._missing_fields(booking)
                fields_str = ", ".join(missing_fields) if missing_fields else "confirmation"
                return (
                    f"Your appointment is not yet confirmed. We are currently setting it up (we still need: {fields_str}). Would you like to finish booking it now?",
                    self._chat_metadata(booking, "booking_status")
                )

        if self.EXPLICIT_CONTACT_REQUEST_PATTERN.search(user_message):
            return (
                f"You can reach Nav directly by email at **{self.NAV_DIRECT_EMAIL}** or connect with him on LinkedIn at [LinkedIn](https://www.linkedin.com/in/navthethi/).",
                {"state": "direct_email_provided"}
            )

        if booking is not None:
            field_query_reply = self._handle_field_query(booking, user_message)
            if field_query_reply is not None:
                await self.session.commit()
                return field_query_reply

            if booking.status == BookingStatus.PENDING.value:
                already_reply = self._handle_already_provided(booking, user_message)
                if already_reply is not None:
                    return already_reply

        if booking is None:
            if not force_booking_intent:
                response_cat = self.classify_booking_response(user_message, current_field=None, booking=None)
                if response_cat == BookingResponseCategory.BOOKING_CANCELLATION:
                    return (
                        "You don't currently have an active appointment scheduled or booking in progress. "
                        "How else can I assist you?",
                        {"state": "no_active_booking"}
                    )
                if response_cat == BookingResponseCategory.SKIP_REQUEST:
                    is_phone = bool(re.search(r"\b(?:phone|mobile|number)\b", user_message, re.IGNORECASE))
                    if is_phone:
                        return (
                            f"A phone number is required so Nav can reach you for the appointment. We cannot complete the booking without it. If you prefer not to share your phone number, you can reach out to Nav directly at **{self.NAV_DIRECT_EMAIL}**.",
                            {"state": "booking_requirement_explained", "field": "phone"}
                        )
                    else:
                        return (
                            f"An email address is required so we can send your calendar invitation and appointment confirmation. We cannot complete the booking without it. If you prefer not to share your email, you can reach out to Nav directly at **{self.NAV_DIRECT_EMAIL}**.",
                            {"state": "booking_requirement_explained", "field": "email"}
                        )
                if response_cat == BookingResponseCategory.PRIVACY_REFUSAL:
                    is_email_refusal = bool(re.search(r"\b(?:email|mail|e-mail)\b", user_message, re.IGNORECASE))
                    is_phone_refusal = bool(re.search(r"\b(?:phone|mobile|number)\b", user_message, re.IGNORECASE))
                    is_company_refusal = bool(re.search(r"\b(?:company|organization|organisation|workplace)\b", user_message, re.IGNORECASE))
                    if is_email_refusal and not is_phone_refusal and not is_company_refusal:
                        declined_detail = "your email address"
                    elif is_phone_refusal and not is_email_refusal and not is_company_refusal:
                        declined_detail = "your phone number"
                    elif is_company_refusal and not is_email_refusal and not is_phone_refusal:
                        declined_detail = "your company details"
                    else:
                        declined_detail = "your email or phone number"

                    prior_issue = None
                    try:
                        past_res = await self.session.execute(
                            select(AppointmentModel.issue)
                            .where(
                                AppointmentModel.conversation_id == conversation_id,
                                AppointmentModel.issue.isnot(None)
                            )
                            .order_by(AppointmentModel.created_at.desc())
                        )
                        past_item = past_res.scalars().first()
                        past_issue = getattr(past_item, "issue", past_item) if past_item else None
                        if past_issue and isinstance(past_issue, str) and not self.is_pure_contact_request(past_issue):
                            prior_issue = self.normalize_meeting_reason(past_issue)
                    except Exception:
                        pass
                    if not prior_issue:
                        prior_issue = await self._get_prior_issue_from_conversation(conversation_id)

                    issue_ctx = self._format_meeting_context(prior_issue)
                    return (
                        f"I completely understand. If you'd prefer not to share your personal details here, "
                        f"you can contact Nav directly at **{self.NAV_DIRECT_EMAIL}**{issue_ctx}. "
                        f"You can explain your requirements directly to him, and he'll be able to guide you on the next steps.",
                        {"state": "cancelled_privacy_refusal", "direct_email_provided": True}
                    )
                if not self.BOOKING_INTENT_PATTERN.search(user_message):
                    return None
            conversation_result = await self.session.execute(
                select(ConversationModel)
                .where(ConversationModel.id == conversation_id)
                .with_for_update()
            )
            if conversation_result.scalar_one_or_none() is None:
                raise BookingNotFound()
            result = await self.session.execute(
                select(AppointmentModel)
                .where(
                    AppointmentModel.conversation_id == conversation_id,
                    AppointmentModel.status == BookingStatus.PENDING.value
                )
                .order_by(AppointmentModel.created_at.desc())
                .with_for_update()
            )
            booking = result.scalars().first()
            if booking is None:
                booking = AppointmentModel(
                    id=uuid.uuid4(),
                    conversation_id=conversation_id,
                    contact_id=contact_id,
                    status=BookingStatus.PENDING.value,
                    state=BookingState.BOOKING_REQUESTED.value
                )
                self.session.add(booking)
                await self.session.flush()
                is_new_booking = True
        elif booking.status == BookingStatus.CONFIRMED.value:
            # Handle reschedule, cancel, or new booking for confirmed bookings
            if self.CANCEL_PATTERN.search(user_message):
                try:
                    conversation = await self.session.get(ConversationModel, conversation_id)
                    if conversation is None:
                        raise BookingNotFound()
                    session_id = conversation.session_id
                    cancelled = await self.cancel_booking(
                        booking.id,
                        conversation_id,
                        session_id
                    )
                    issue_ctx = f" regarding {booking.issue}" if booking.issue else ""
                    return (
                        f"I've cancelled your appointment scheduled for "
                        f"{cancelled.start_time.astimezone(ZoneInfo(cancelled.timezone)):%a, %b %d at %I:%M %p}. "
                        f"If you prefer to reach out directly, you can email Nav at **contact@navthethi.com**{issue_ctx}. "
                        f"Let me know if you'd like to reschedule.",
                        self._chat_metadata(cancelled, "cancelled")
                    )
                except Exception as exc:
                    logger.exception("Failed to cancel confirmed booking via chat")
                    return (
                        "I couldn't cancel that appointment. Please try again.",
                        self._chat_metadata(booking, "cancel_failed")
                    )
            elif self.RESCHEDULE_PATTERN.search(user_message):
                # Check if user provided a time in the same message
                time_match = self.REQUESTED_TIME_TEXT_PATTERN.search(user_message)
                if time_match:
                    return await self._handle_reschedule_with_time(
                        booking,
                        conversation_id,
                        user_message
                    )
                # User wants to reschedule but didn't provide time - prompt for it
                return (
                    "To reschedule, please tell me what new time you'd like. "
                    "For example: 'Reschedule to tomorrow at 10am' or 'Change to Friday afternoon'.",
                    self._chat_metadata(booking, "awaiting_reschedule_time")
                )
            # Check if user just provided a time (implicit reschedule without explicit reschedule keyword)
            time_match = self.REQUESTED_TIME_TEXT_PATTERN.search(user_message)
            if time_match:
                return await self._handle_reschedule_with_time(
                    booking,
                    conversation_id,
                    user_message
                )
            elif force_booking_intent:
                # User wants to start a new booking in the same conversation with explicit confirmation/consent
                booking = AppointmentModel(
                    id=uuid.uuid4(),
                    conversation_id=conversation_id,
                    contact_id=contact_id,
                    status=BookingStatus.PENDING.value,
                    state=BookingState.BOOKING_REQUESTED.value
                )
                self.session.add(booking)
                await self.session.flush()
                is_new_booking = True
            else:
                # Unrelated query on a conversation with a confirmed booking - route to RAG
                return None

        # Rule 19: Check for the client-side 90-second booking inactivity trigger.
        # Once a slot is already chosen (start_time set), the timeout must NOT
        # re-offer a fresh slot list over the user's selection.
        if user_message.strip() == "__booking_inactivity_timeout__":
            if (
                booking is not None
                and booking.status == BookingStatus.PENDING.value
                and booking.start_time is None
            ):
                return await self._show_inactivity_availability(booking, conversation_id)
            return None

        # Rule 21: Check if booking is in post-slot verification and call-preference phase
        if (
            booking is not None
            and booking.status == BookingStatus.PENDING.value
            and booking.start_time is not None
            and not self._missing_fields(booking)
            and booking.state in (BookingState.EMAIL_VERIFICATION_PENDING.value, BookingState.SLOT_SELECTED.value)
        ):
            # Check for call preference in user message first (so "no", "no thanks"
            # answers the phone inquiry, not a cancellation). Negated answers
            # ("please don't call", "I would rather not") must be evaluated before
            # affirmative tokens such as "yes" / "please" in the same sentence.
            wants_call = None
            if self.CALL_PREFERENCE_NEGATIVE_PATTERN.search(user_message):
                wants_call = False
            elif self.CALL_PREFERENCE_AFFIRMATIVE_PATTERN.search(user_message):
                wants_call = True

            if wants_call is None and self.CANCEL_PATTERN.search(user_message):
                if booking.state == BookingState.BOOKING_IN_PROGRESS.value:
                    return self._defer_cancel_until_calendar_reconciles(booking)
                booking.status = BookingStatus.CANCELLED.value
                booking.state = BookingState.CANCELLED.value
                if self._reservations_available():
                    await release_reservations(self.session, booking.id)
                await self.session.commit()
                return (
                    "I've cancelled this appointment request as requested. How else can I assist you?",
                    self._chat_metadata(booking, "cancelled")
                )

            if wants_call is not None:
                conversation = await self.session.get(ConversationModel, conversation_id)
                if conversation:
                    metadata = dict(conversation.conv_metadata or {})
                    metadata["wants_phone_call"] = wants_call
                    conversation.conv_metadata = metadata
                    await self.session.commit()

            # Check for OTP code in user message
            otp_match = re.search(r"\b(\d{6})\b", user_message)
            if otp_match:
                code = otp_match.group(1)
                from app.booking.email_otp import EmailOTPService, EmailOTPError
                conversation = await self.session.get(ConversationModel, conversation_id)
                session_id = conversation.session_id if conversation else None
                try:
                    await EmailOTPService(self.session).verify_for_appointment(
                        session_id, booking.id, booking.email, code
                    )
                except EmailOTPError as exc:
                    return (
                        "That verification code is incorrect or expired. Please check your email and try again.",
                        self._chat_metadata(booking, "email_verification_failed")
                    )

            # Check if email is now verified
            conversation = await self.session.get(ConversationModel, conversation_id)
            conv_metadata = dict(conversation.conv_metadata or {}) if conversation else {}
            has_wants_call = conv_metadata.get("wants_phone_call") is not None
            is_email_verified = await self._email_is_verified(booking)

            if is_email_verified:
                # Rule 22: Until phone OTP is implemented, do not ask phone preference question.
                # If slot is already selected, finalize booking directly with Google Meet.
                if booking.start_time is not None:
                    session_id = conversation.session_id if conversation else None
                    operating_tz = await self._get_operating_timezone()
                    try:
                        booked = await self.book_selected_slot(
                            booking.id,
                            conversation_id,
                            session_id,
                            booking.start_time,
                            booking.timezone or operating_tz,
                        )
                    except SlotUnavailable as exc:
                        return self._slot_taken_response(
                            booking,
                            exc.availability,
                            prefix="Sorry, that appointment time was just booked by someone else.",
                        )
                    local_zone = ZoneInfo(booked.timezone or operating_tz)
                    dur = int((booked.end_time - booked.start_time).total_seconds() // 60)
                    is_pacific = "Los_Angeles" in (booked.timezone or "") or "Pacific" in (booked.timezone or "")
                    tz_label = "PT" if is_pacific else booked.start_time.astimezone(local_zone).strftime("%Z")
                    call_note = ""
                    if conv_metadata.get("wants_phone_call") is True:
                        call_note = " Nav will also give you a phone call."
                    return (
                        f"Great! I've booked your appointment for "
                        f"{booked.start_time.astimezone(local_zone):%a, %b %d at %I:%M %p} {tz_label} ({dur} min). "
                        f"You'll receive a calendar invitation at {booked.email}.{call_note}",
                        self._chat_metadata(booked, "booked")
                    )
                # Slot not selected yet -> proceed with appointment intake or show availability
                missing = self._missing_fields(booking)
                if missing:
                    booking.state = BookingState.COLLECTING_DETAILS.value
                    await self.session.commit()
                    return (
                        f"Email verified ✓ {self.FIELD_QUESTIONS[missing[0]]}",
                        self._chat_metadata(booking, "collecting_details", missing),
                    )
                return await self._show_availability(booking, conversation_id)
            elif wants_call is not None:
                return (
                    "Thank you, I've noted your preference! Please enter the 6-digit verification code sent to your email so I can confirm your appointment.",
                    self._chat_metadata(booking, "awaiting_email_verification")
                )

        # Sanitize booking.company_name if invalid
        if booking.company_name and not self.is_valid_company_name(booking.company_name, issue=booking.issue):
            booking.company_name = None

        # Capture authoritative booking details present before this turn's processing
        details_before = (booking.name, booking.email, booking.phone, booking.company_name, booking.issue)
        pre_missing = [] if is_new_booking else self._missing_fields(booking)
        asked_field = pre_missing[0] if pre_missing else None
        current_message = user_message.strip().rstrip(".?! \t\n\r")
        looks_like_plain_name = self.is_valid_person_name(current_message)

        # Hydrate pre-existing user facts from session memory and initial_details
        combined_details = dict(initial_details or {})
        if (
            looks_like_plain_name
            and str(combined_details.get("issue") or "").strip().rstrip(".?!").casefold()
            == current_message.casefold()
        ):
            # The memory extractor may describe a bare person name as the
            # current issue. Do not let that prefill survive regardless of
            # which field is being asked this turn.
            combined_details.pop("issue", None)
        company_was_just_entered_for_another_field = bool(
            asked_field != "company_name"
            and not self.COMPANY_PATTERN.search(user_message)
            and any(
                str(combined_details.get(key) or "").strip().rstrip(".,").casefold()
                == user_message.strip().rstrip(".,!? ").casefold()
                for key in ("company_name", "company")
            )
        )
        if company_was_just_entered_for_another_field:
            combined_details.pop("company_name", None)
            combined_details.pop("company", None)
        conversation = await self.session.get(ConversationModel, conversation_id)
        if conversation and getattr(conversation, "owner_session_hash", None) and isinstance(conversation.owner_session_hash, str):
            try:
                from app.conversation.user_memory import UserMemoryService
                mem_facts = await UserMemoryService(self.session).get_memory(
                    conversation.owner_session_hash,
                    user_id=getattr(conversation, "user_id", None)
                )
                if isinstance(mem_facts, dict):
                    for k in ("name", "email", "phone", "company", "company_name", "issue"):
                        if k == "issue" and issue_resolved_externally:
                            continue
                        if k in mem_facts and k not in combined_details:
                            if (
                                k == "issue"
                                and looks_like_plain_name
                                and str(mem_facts[k] or "").strip().rstrip(".?!").casefold()
                                == current_message.casefold()
                            ):
                                continue
                            if (
                                k in ("company", "company_name")
                                and (
                                    not self.is_valid_company_name(mem_facts[k], issue=combined_details.get("issue"))
                                    or (
                                        asked_field != "company_name"
                                        and not self.COMPANY_PATTERN.search(user_message)
                                        and str(mem_facts[k] or "").strip().rstrip(".,").casefold()
                                        == user_message.strip().rstrip(".,!? ").casefold()
                                    )
                                )
                            ):
                                continue
                            combined_details[k] = mem_facts[k]
            except Exception:
                logger.exception("Failed to load user memory for booking")

        # Hydrate pre-existing details from prior appointments in this conversation
        try:
            past_appts_res = await self.session.execute(
                select(AppointmentModel)
                .where(
                    AppointmentModel.conversation_id == conversation_id,
                    AppointmentModel.id != booking.id,
                )
                .order_by(AppointmentModel.created_at.desc())
            )
            for past_appt in past_appts_res.scalars().all():
                for k in ("name", "company_name", "phone", "issue"):
                    if k == "issue" and issue_resolved_externally:
                        continue
                    val = getattr(past_appt, k, None)
                    if val and not combined_details.get(k):
                        if k == "company_name" and not self.is_valid_company_name(val, issue=combined_details.get("issue")):
                            continue
                        if k == "issue":
                            if isinstance(val, str) and not self.is_pure_contact_request(val):
                                combined_details["issue"] = self.normalize_meeting_reason(val)
                        else:
                            combined_details[k] = val
        except Exception:
            logger.exception("Failed to load prior appointment details for conversation")

        # If issue is not yet known, extract from user message, prior appointment in this conversation, user memory, or conversation history
        issue_provided_in_turn = False
        if not combined_details.get("issue") and not booking.issue:
            current_issue = None
            if not (is_new_booking and issue_resolved_externally):
                if asked_field in (None, "issue") or self.ISSUE_PATTERN.search(user_message):
                    current_issue = prelock_issue
            if (
                current_issue
                and looks_like_plain_name
                and str(current_issue or "").strip().rstrip(".?!").casefold()
                == current_message.casefold()
                and asked_field != "issue"
            ):
                # A bare person name is never the meeting reason: when the user
                # is just answering the name prompt (or replying with only their
                # name), the extracted "topic" is that name — discard it.
                current_issue = None
            if current_issue and not self.is_pure_contact_request(current_issue):
                combined_details["issue"] = current_issue
                issue_provided_in_turn = True

            if not combined_details.get("issue") and not issue_resolved_externally:
                if (
                    conversation
                    and isinstance(getattr(conversation, "current_topic", None), str)
                    and conversation.current_topic.strip()
                    and not self.is_pure_contact_request(conversation.current_topic.strip())
                ):
                    combined_details["issue"] = self.normalize_meeting_reason(conversation.current_topic.strip())
                else:
                    prior_issue = await self._get_prior_issue_from_conversation(conversation_id)
                    if prior_issue and not self.is_pure_contact_request(prior_issue):
                        combined_details["issue"] = prior_issue

        if combined_details.get("issue"):
            combined_details["issue"] = self.normalize_meeting_reason(combined_details["issue"])
            booking.issue = combined_details["issue"]

        phone_validation_error = self._apply_contact_details(booking, combined_details)

        missing_before = self._missing_fields(booking)
        current_field = asked_field or (missing_before[0] if missing_before else None)
        response_cat = self.classify_booking_response(user_message, current_field=current_field, booking=booking)

        # Check for user cancellation across all active booking states
        if response_cat == BookingResponseCategory.BOOKING_CANCELLATION:
            if booking.state == BookingState.BOOKING_IN_PROGRESS.value:
                return self._defer_cancel_until_calendar_reconciles(booking)
            booking.status = BookingStatus.CANCELLED.value
            booking.state = BookingState.CANCELLED.value
            if self._reservations_available():
                await release_reservations(self.session, booking.id)
            await self.session.commit()
            issue_ctx = self._format_meeting_context(booking.issue)
            return (
                f"I've cancelled this appointment request as requested. "
                f"If you change your mind or prefer not to provide contact details, you can email Nav directly at **{self.NAV_DIRECT_EMAIL}**{issue_ctx}. "
                f"You can email him regarding the issue you are facing, and he will be happy to connect with you. How else can I assist you?",
                self._chat_metadata(booking, "cancelled")
            )

        # Check for privacy refusal across all active booking states
        if response_cat == BookingResponseCategory.PRIVACY_REFUSAL:
            if booking.state == BookingState.BOOKING_IN_PROGRESS.value:
                return self._defer_cancel_until_calendar_reconciles(booking)
            booking.status = BookingStatus.CANCELLED.value
            booking.state = BookingState.CANCELLED.value
            if self._reservations_available():
                await release_reservations(self.session, booking.id)
            await self.session.commit()
            issue_ctx = self._format_meeting_context(booking.issue)

            is_email_refusal = bool(re.search(r"\b(?:email|mail|e-mail)\b", user_message, re.IGNORECASE)) or (current_field == "email")
            is_phone_refusal = bool(re.search(r"\b(?:phone|mobile|number)\b", user_message, re.IGNORECASE)) or (current_field == "phone")
            is_company_refusal = bool(re.search(r"\b(?:company|organization|organisation|workplace)\b", user_message, re.IGNORECASE)) or (current_field == "company_name")

            if is_email_refusal and not is_phone_refusal and not is_company_refusal:
                declined_detail = "your email address"
            elif is_phone_refusal and not is_email_refusal and not is_company_refusal:
                declined_detail = "your phone number"
            elif is_company_refusal and not is_email_refusal and not is_phone_refusal:
                declined_detail = "your company details"
            else:
                declined_detail = "your email or phone number"

            topic_ctx = issue_ctx  # already formatted by _format_meeting_context above
            return (
                f"I completely understand. If you'd prefer not to share your personal details here, "
                f"you can contact Nav directly at **{self.NAV_DIRECT_EMAIL}**{topic_ctx}. "
                f"You can explain your requirements directly to him, and he'll be able to guide you on the next steps.",
                self._chat_metadata(booking, "cancelled_privacy_refusal")
            )

        if response_cat == BookingResponseCategory.SKIP_REQUEST:
            booking.state = BookingState.COLLECTING_DETAILS.value
            await self.session.commit()
            is_phone = bool(re.search(r"\b(?:phone|mobile|number)\b", user_message, re.IGNORECASE)) or (current_field == "phone")
            if is_phone:
                return (
                    f"A phone number is required so Nav can reach you for the appointment. We cannot complete the booking without it. If you prefer not to share your phone number, you can reach out to Nav directly at **{self.NAV_DIRECT_EMAIL}**.",
                    self._chat_metadata(booking, "booking_requirement_explained", ["phone"])
                )
            else:
                return (
                    f"An email address is required so we can send your calendar invitation and appointment confirmation. We cannot complete the booking without it. If you prefer not to share your email, you can reach out to Nav directly at **{self.NAV_DIRECT_EMAIL}**.",
                    self._chat_metadata(booking, "booking_requirement_explained", ["email"])
                )

        if response_cat == BookingResponseCategory.CLARIFICATION_REQUEST:
            booking.state = BookingState.COLLECTING_DETAILS.value
            await self.session.commit()
            target_field = current_field or "email"
            if re.search(r"\b(?:details?|information|info|everything|these|this)\b", user_message, re.IGNORECASE) and not re.search(r"\b(?:company|phone|email)\b", user_message, re.IGNORECASE):
                explanation = "I need these details to arrange your appointment with Nav and contact you about the booking."
            elif re.search(r"\b(?:phone|mobile|number)\b", user_message, re.IGNORECASE):
                explanation = "I ask for a phone number so Nav can reach you directly for the scheduled meeting."
            elif re.search(r"\b(?:email|mail|e-mail)\b", user_message, re.IGNORECASE):
                explanation = "I need your email address so we can send your calendar invitation and appointment confirmation."
            elif re.search(r"\b(?:company|organization|organisation)\b", user_message, re.IGNORECASE):
                explanation = "Having your company or organization name helps Nav understand your business context before the call."
            else:
                explanation = "I need these details to arrange your appointment with Nav and contact you about the booking."
            prompt_q = self.FIELD_QUESTIONS.get(target_field, "Could you please share this detail?")
            return (
                f"{explanation} Let's continue: {prompt_q}",
                self._chat_metadata(booking, "collecting_details", missing_before)
            )

        if phone_validation_error is not None:
            booking.state = BookingState.COLLECTING_DETAILS.value
            await self.session.commit()
            return (
                self.phone_validation_message(phone_validation_error.reason, include_retry=True),
                self._chat_metadata(booking, "collecting_details", self._missing_fields(booking)),
            )

        if booking.state == BookingState.SLOTS_SHOWN.value:
            # Handle slot selection
            slot_selection = await self._handle_slot_selection(
                booking,
                conversation_id,
                user_message
            )
            if slot_selection is not None:
                return slot_selection

            # --- NEW TANGENT ESCAPE HATCH ---
            # If the user asks a question or makes a conversational remark, 
            # return None to bypass the calendar error and route it to the LLM.
            if (
                "?" in user_message
                or self.QUESTION_STARTER_PATTERN.search(user_message)
                or self.INQUIRY_QUESTION_PATTERN.search(user_message)
                or len(user_message.split()) >= 3
            ):
                return None
            # --------------------------------
            # Slot selection was unclear - ask user to be more specific
            return (
                "Please select a time by saying 'first', 'second', 'third', etc., or by the number (1-6). "
                "For example: 'the first one' or '2'.",
                self._chat_metadata(booking, "awaiting_slot_selection")
            )

        missing_before = self._missing_fields(booking)
        if missing_before:
            first_missing = missing_before[0]

            # Check if user explicitly wants to resume an existing pending booking
            if self.is_resume_booking_request(user_message):
                booking.state = BookingState.COLLECTING_DETAILS.value
                await self.session.commit()
                if booking.name and first_missing != "name":
                    greeting = f"Welcome back, {booking.name}! Let's continue setting up your meeting with Nav. "
                elif booking.issue:
                    greeting = f"Welcome back! Let's continue setting up your meeting with Nav regarding {booking.issue}. "
                else:
                    greeting = "Welcome back! Let's continue setting up your meeting with Nav. "
                return (
                    f"{greeting}{self.FIELD_QUESTIONS[first_missing]}",
                    self._chat_metadata(booking, "collecting_details", missing_before)
                )

            if self.WHY_REQUIRED_PATTERN.search(user_message):
                explanation = (
                    "I need these details to arrange your appointment with Nav and contact you about the booking. "
                    f"Let's continue: {self.FIELD_QUESTIONS[first_missing]}"
                )
                return (
                    explanation,
                    self._chat_metadata(booking, "collecting_details", missing_before)
                )

            # Preserve active booking workflow if user makes a playful joke request or off-topic detour
            is_joke = bool(re.search(r"\b(?:tell\s+(?:me\s+)?a\s+joke|make\s+me\s+laugh|say\s+something\s+funny|know\s+any\s+jokes)\b", user_message, re.IGNORECASE))
            is_off_topic = bool(re.search(r"\b(?:weather|recipe|cook|cookies|sports|movie|favorite\s+food|favorite\s+color)\b", user_message, re.IGNORECASE))
            if is_joke:
                reminder = f"Why do developers prefer dark mode? Because light attracts bugs! 😄 Before we get sidetracked though, let's finish setting up your appointment with Nav. {self.FIELD_QUESTIONS[first_missing]}"
                return (
                    reminder,
                    self._chat_metadata(booking, "collecting_details", missing_before)
                )
            if is_off_topic:
                reminder = f"Haha, nice detour! 😄 Let's finish setting up your appointment with Nav first though. {self.FIELD_QUESTIONS[first_missing]}"
                return (
                    reminder,
                    self._chat_metadata(booking, "collecting_details", missing_before)
                )

            # Check if user message is an objection or dissatisfaction with Ivan's previous response
            if self.OBJECTION_PATTERN.search(user_message):
                booking.state = BookingState.COLLECTING_DETAILS.value
                await self.session.commit()
                return None

        # Collect details from user message
        try:
            await self._collect_details(
                booking,
                user_message,
                is_new_booking=is_new_booking,
                asked_field=asked_field,
                skip_issue_extraction=bool(is_new_booking and issue_resolved_externally),
            )
        except InvalidBookingRequest as exc:
            await self.session.commit()
            await self._sync_user_memory(booking, conversation_id)
            reply_text = (
                self.phone_validation_message(exc.reason, include_retry=True)
                if isinstance(exc, InvalidPhoneNumber)
                else str(exc)
            )
            return (
                reply_text,
                self._chat_metadata(booking, "collecting_details", self._missing_fields(booking))
            )

        await self._sync_user_memory(booking, conversation_id)
        details_after = (booking.name, booking.email, booking.phone, booking.company_name, booking.issue)
        detail_provided = (details_before != details_after) or issue_provided_in_turn

        missing = self._missing_fields(booking)
        if (
            booking.status == BookingStatus.PENDING.value
            and not missing
            and detail_provided
        ):
            invalid = self._invalid_required_fields(booking)
            if invalid:
                return (
                    f"Please check your {invalid[0].replace('_', ' ')} and send a valid value.",
                    self._chat_metadata(booking, "collecting_details", invalid, awaiting_personal_info=True),
                )
            return await self._proceed_to_post_details_step(booking, conversation_id)

        # If the user did not provide a new detail on an existing booking,
        # preserve the active workflow unless contextual confirmation handled it above.
        if not is_new_booking and not detail_provided:
            missing = self._missing_fields(booking)

            # Accept an outstanding consent from older conversations while the
            # current flow shows slots as soon as verified details are complete.
            if not missing and self.is_availability_confirmation_message(user_message):
                return await self._proceed_to_post_details_step(booking, conversation_id)

            # If the user reiterated booking intent, prompt for missing details.
            if (
                self.BOOKING_INTENT_PATTERN.search(user_message)
                or self.IMPLICIT_TALK_NAV_PATTERN.search(user_message)
                or self.RESUME_BOOKING_PATTERN.search(user_message)
            ):
                if missing:
                    booking.state = BookingState.COLLECTING_DETAILS.value
                    await self.session.commit()
                    first_missing = missing[0]
                    intro = self._format_meeting_intro(booking.issue, missing)

                    if first_missing == "issue":
                        prompt_q = (
                            f"Let's start with the reason for your meeting. "
                            f"{self.FIELD_QUESTIONS['issue']}"
                        )
                    else:
                        prompt_q = self.FIELD_QUESTIONS[first_missing]

                    return (
                        f"{intro}{prompt_q}",
                        self._chat_metadata(
                            booking, "collecting_details", missing
                        )
                    )

            # Preserve normal RAG handling for unrelated messages.
            booking.state = BookingState.COLLECTING_DETAILS.value
            await self.session.commit()
            if (
                asked_field in self.FIELD_RETRY
                and not self.INQUIRY_QUESTION_PATTERN.search(user_message)
            ):
                return (
                    self.FIELD_RETRY[asked_field],
                    self._chat_metadata(booking, "collecting_details", missing),
                )
            return None

        missing = self._missing_fields(booking)
        if missing:
            booking.state = BookingState.COLLECTING_DETAILS.value
            await self.session.commit()
            first_missing = missing[0]
            if is_new_booking:
                intro = self._format_meeting_intro(booking.issue, missing)
                return (
                    intro,
                    self._chat_metadata(
                        booking,
                        "collecting_details",
                        missing,
                        awaiting_personal_info=True
                    )
                )

            greeting = f"Thanks, {booking.name}. " if (booking.name and first_missing != "name") else ("Thanks. " if first_missing != "name" else "")
            return (
                f"{greeting}{self.FIELD_QUESTIONS[first_missing]}",
                self._chat_metadata(booking, "collecting_details", missing, awaiting_personal_info=True)
            )

        # All fields are collected.
        return await self._proceed_to_post_details_step(booking, conversation_id)

    async def _proceed_to_post_details_step(
        self, booking: AppointmentModel, conversation_id: uuid.UUID
    ) -> tuple[str, dict]:
        """Once all details are complete, either proceed to slot presentation or verification if slot already selected."""
        if booking.start_time is not None:
            is_verified = await self._email_is_verified(booking)
            if not is_verified and booking.email:
                # Dispatch the verification email only on the first entry into
                # the verification phase. Re-profiling neutral turns
                # ("one moment...") must not re-send the email: each dispatch
                # rotates the OTP and would invalidate the previous one.
                if booking.state != BookingState.EMAIL_VERIFICATION_PENDING.value:
                    conversation = await self.session.get(ConversationModel, conversation_id)
                    session_id = conversation.session_id if conversation else None
                    try:
                        from app.booking.email_otp import EmailOTPService
                        await EmailOTPService(self.session).send_for_appointment(
                            session_id, booking.id, booking.email
                        )
                    except Exception:
                        logger.exception("Failed to dispatch verification email on completing details")

                    booking.state = BookingState.EMAIL_VERIFICATION_PENDING.value
                    await self.session.commit()

                return (
                    "Can you do me a favor? I sent you a verification email already; "
                    "once you open it, copy/paste the 6-digit verification code here.\n\n"
                    "Note: Do also check your spam folder just in case, and mark it not-spam for seamless future.",
                    self._chat_metadata(
                        booking,
                        "awaiting_verification_and_call_pref",
                    )
                )

        # Show live slots directly.
        return await self._show_availability(booking, conversation_id)

    async def _email_is_verified(self, booking: AppointmentModel) -> bool:
        """Check only persisted email verification for this appointment."""
        try:
            await self._require_email_verification(booking)
        except EmailVerificationRequired:
            return False
        return True

    async def _show_availability(
        self, booking: AppointmentModel, conversation_id: uuid.UUID
    ) -> tuple[str, dict]:
        """Load 4 responsive slots (Rule 20): all after 15 days, 45 min each, one per day."""
        booking.state = BookingState.READY_FOR_AVAILABILITY.value
        conversation = await self.session.get(ConversationModel, conversation_id)
        if conversation:
            meta = dict(conversation.conv_metadata or {})
            meta["slots_variant"] = "responsive"
            conversation.conv_metadata = meta
        await self.session.commit()
        try:
            availability = await self.get_availability(booking.id, conversation_id, variant="responsive")
        except (InvalidBookingRequest, CalendarNotConfigured, CalendarError) as exc:
            booking.state = BookingState.COLLECTING_DETAILS.value
            await self.session.commit()
            if isinstance(exc, InvalidBookingRequest):
                return str(exc), self._chat_metadata(booking, "invalid_request")
            if isinstance(exc, CalendarNotConfigured):
                return (
                    "I have all your details, but appointment scheduling is temporarily unavailable. "
                    "Please try again later.",
                    self._chat_metadata(booking, "calendar_not_configured"),
                )
            logger.exception("Calendar availability lookup failed for booking_id=%s", booking.id)
            return (
                f"I have recorded all your details, but I couldn't check the live calendar right now. "
                f"Nav will get in touch with you directly, or email him at **{self.NAV_DIRECT_EMAIL}**.",
                self._chat_metadata(booking, "calendar_unavailable"),
            )
        booking.state = BookingState.SLOTS_SHOWN.value
        await self.session.commit()
        slots_text = self._format_slots(availability)
        return (
            f"Thanks, I have all your details. Here are 4 available times on Nav's calendar (45 min each, one per day):\n\n"
            f"{slots_text}\n\n"
            "Please select a time to confirm it.",
            self._chat_metadata(
                booking,
                "slots_shown",
                slots=[slot.model_dump(mode="json") for slot in availability.slots],
                timezone=availability.timezone,
                variant="responsive",
            ),
        )

    async def _show_inactivity_availability(
        self, booking: AppointmentModel, conversation_id: uuid.UUID
    ) -> tuple[str, dict]:
        """Load 3 inactivity slots (Rule 19): 1 over next 5 biz days (30 min) + 2 after 15 days (45 min each, <= 3 biz days apart)."""
        booking.state = BookingState.READY_FOR_AVAILABILITY.value
        conversation = await self.session.get(ConversationModel, conversation_id)
        if conversation:
            meta = dict(conversation.conv_metadata or {})
            meta["slots_variant"] = "inactivity"
            conversation.conv_metadata = meta
        await self.session.commit()
        try:
            availability = await self.get_availability(booking.id, conversation_id, variant="inactivity")
        except (CalendarNotConfigured, CalendarError, InvalidBookingRequest) as exc:
            booking.state = BookingState.COLLECTING_DETAILS.value
            await self.session.commit()
            if isinstance(exc, InvalidBookingRequest):
                return (
                    str(exc),
                    self._chat_metadata(booking, "collecting_details", self._missing_fields(booking))
                )
            if isinstance(exc, CalendarNotConfigured):
                return (
                    "I have your appointment request, but appointment scheduling is temporarily unavailable. "
                    "Please try again later.",
                    self._chat_metadata(booking, "calendar_not_configured"),
                )
            logger.exception("Calendar availability lookup failed for booking_id=%s", booking.id)
            return (
                f"I couldn't check the live calendar right now. "
                f"Nav will get in touch with you directly, or email him at **{self.NAV_DIRECT_EMAIL}**.",
                self._chat_metadata(booking, "calendar_unavailable"),
            )
        booking.state = BookingState.SLOTS_SHOWN.value
        await self.session.commit()
        slots_text = self._format_slots(availability)
        return (
            "I noticed you might be away! To help you schedule, here are 3 available times on Nav's calendar:\n\n"
            f"{slots_text}\n\n"
            "Please select the time that works best for you.",
            self._chat_metadata(
                booking,
                "slots_shown",
                slots=[slot.model_dump(mode="json") for slot in availability.slots],
                timezone=availability.timezone,
                variant="inactivity",
            ),
        )

    async def continue_after_verification(
        self,
        booking_id: uuid.UUID,
        conversation_id: uuid.UUID,
        session_id: Optional[str] = None,
    ) -> tuple[str, dict]:
        """Resume intake or finalize booking for the verified appointment."""
        result = await self.session.execute(
            select(AppointmentModel).where(
                AppointmentModel.id == booking_id,
                AppointmentModel.conversation_id == conversation_id,
                AppointmentModel.status == BookingStatus.PENDING.value,
            ).with_for_update()
        )
        booking = result.scalars().first()
        if booking is None:
            raise BookingNotFound()
        if not await self._email_is_verified(booking):
            raise EmailVerificationRequired(EMAIL_VERIFICATION_REQUIRED_MESSAGE)

        if booking.start_time is not None:
            conversation = await self.session.get(ConversationModel, conversation_id)
            conv_meta = dict(conversation.conv_metadata or {}) if conversation else {}
            # Rule 22: Until phone OTP is implemented, do not ask phone preference question.
            effective_session_id = session_id or (conversation.session_id if conversation else None)
            operating_tz = await self._get_operating_timezone()
            try:
                booked = await self.book_selected_slot(
                    booking.id,
                    conversation_id,
                    effective_session_id,
                    booking.start_time,
                    booking.timezone or operating_tz,
                )
            except SlotUnavailable as exc:
                # Another user's reservation consumed the interval while this
                # booking awaited email verification (or the hold expired and
                # the slot was re-taken). Reject gracefully + refreshed times.
                return self._slot_taken_response(
                    booking,
                    exc.availability,
                    prefix="Sorry, that appointment time was just booked by someone else.",
                )
            local_zone = ZoneInfo(booked.timezone or operating_tz)
            dur = int((booked.end_time - booked.start_time).total_seconds() // 60)
            is_pacific = "Los_Angeles" in (booked.timezone or "") or "Pacific" in (booked.timezone or "")
            tz_label = "PT" if is_pacific else booked.start_time.astimezone(local_zone).strftime("%Z")
            call_note = ""
            if conv_meta.get("wants_phone_call") is True:
                call_note = " Nav will also give you a phone call."
            return (
                f"Great! I've booked your appointment for "
                f"{booked.start_time.astimezone(local_zone):%a, %b %d at %I:%M %p} {tz_label} ({dur} min). "
                f"You'll receive a calendar invitation at {booked.email}.{call_note}",
                self._chat_metadata(booked, "booked"),
            )

        missing = self._missing_fields(booking)
        if missing:
            booking.state = BookingState.COLLECTING_DETAILS.value
            await self.session.commit()
            return (
                f"Email verified ✓ {self.FIELD_QUESTIONS[missing[0]]}",
                self._chat_metadata(booking, "collecting_details", missing),
            )
        return await self._show_availability(booking, conversation_id)

    async def _handle_slot_selection(
        self,
        booking: AppointmentModel,
        conversation_id: uuid.UUID,
        user_message: str
    ) -> Optional[tuple[str, dict]]:
        """Handle slot selection when user chooses from displayed slots."""
        conversation = await self.session.get(ConversationModel, conversation_id)
        if conversation is None:
            raise BookingNotFound()
        session_id = conversation.session_id

        conv_meta = getattr(conversation, "conv_metadata", {}) or {}
        slots_variant = conv_meta.get("slots_variant", "responsive")

        # Get fresh availability to match against
        try:
            availability = await self.get_availability(
                booking.id,
                conversation_id,
                variant=slots_variant,
            )
        except CalendarNotConfigured:
            return (
                "I have all your details, but appointment scheduling is temporarily unavailable. Please try again later.",
                self._chat_metadata(booking, "calendar_not_configured")
            )
        except CalendarError:
            return (
                "I couldn't check the calendar right now. Please try again in a moment.",
                self._chat_metadata(booking, "calendar_unavailable")
            )

        selected_slot_obj = None

        # 1. Try parsing by index (catches "2", "2 slot", or pasted "2. Wed, Nov 25...")
        selected_index = self._parse_slot_selection(user_message)
        if selected_index is not None:
            slot_index = selected_index - 1
            if 0 <= slot_index < len(availability.slots):
                selected_slot_obj = availability.slots[slot_index]
                # Prefer cached slot exact match to prevent race conditions
                cached_slots = conv_meta.get("slots")
                if isinstance(cached_slots, list) and 0 <= slot_index < len(cached_slots):
                    try:
                        cached_slot = AppointmentSlot(**cached_slots[slot_index])
                        exact_match = next((s for s in availability.slots if s.start == cached_slot.start and s.end == cached_slot.end), None)
                        if exact_match is not None:
                            selected_slot_obj = exact_match
                    except Exception:
                        pass

        # 2. Try parsing a copy-pasted time string if no index was found
        if selected_slot_obj is None and self.REQUESTED_TIME_TEXT_PATTERN.search(user_message):
            try:
                zone = ZoneInfo(availability.timezone)
                now_local = datetime.now(zone)
                req_date, req_start = self._parse_requested_schedule(user_message, zone, now_local)
                if req_start:
                    exact_match = next((s for s in availability.slots if s.start == req_start), None)
                    if exact_match:
                        selected_slot_obj = exact_match
            except Exception:
                pass

        if selected_slot_obj is None:
            return None

        # Atomically reserve the interval before persisting the selection.
        # PostgreSQL's EXCLUDE constraint on slot_reservations guarantees only
        # one active/confirmed hold per overlapping interval.
        if self._reservations_available():
            try:
                await reserve_slot(
                    self.session,
                    booking.id,
                    selected_slot_obj.start,
                    selected_slot_obj.end,
                    availability.timezone,
                    expires_in_seconds=self.config.APPOINTMENT_RESERVATION_EXPIRY_SECONDS,
                )
            except SlotReservationConflict:
                try:
                    refreshed = await self.get_availability(
                        booking.id,
                        conversation_id,
                        variant=slots_variant,
                    )
                except (CalendarNotConfigured, CalendarError):
                    logger.exception(
                        "Refreshed availability lookup failed for booking_id=%s", booking.id
                    )
                    return (
                        "Sorry, that slot was just taken. I couldn't fetch the current "
                        "availability either — please try again in a moment.",
                        self._chat_metadata(booking, "slot_unavailable"),
                    )
                return self._slot_taken_response(booking, refreshed)

        booking.start_time = selected_slot_obj.start
        booking.end_time = selected_slot_obj.end
        booking.timezone = availability.timezone

        # Check if booking details are still incomplete (e.g. Inactivity flow where user selected slot before giving contact details)
        missing = self._missing_fields(booking)
        if missing:
            booking.state = BookingState.COLLECTING_DETAILS.value
            await self.session.commit()
            local_zone = ZoneInfo(availability.timezone)
            is_pacific = "Los_Angeles" in availability.timezone or "Pacific" in availability.timezone
            tz_label = "PT" if is_pacific else selected_slot_obj.start.astimezone(local_zone).strftime("%Z")
            slot_str = f"{selected_slot_obj.start.astimezone(local_zone):%a, %b %d at %I:%M %p} {tz_label}"
            dur = int((selected_slot_obj.end - selected_slot_obj.start).total_seconds() // 60)
            first_missing = missing[0]
            question = self.FIELD_QUESTIONS[first_missing]
            return (
                f"Great choice! I have reserved that time for you ({slot_str}, {dur} min). "
                f"To finalize your appointment and send the invitation, I just need "
                f"{self._describe_missing(missing)}. "
                f"{question}",
                self._chat_metadata(
                    booking,
                    "collecting_details",
                    missing,
                    awaiting_personal_info=True,
                    selected_slot=selected_slot_obj.model_dump(mode="json"),
                )
            )

        booking.state = BookingState.SLOT_SELECTED.value
        await self.session.commit()

        # Rule 21: Check if email is verified
        is_verified = await self._email_is_verified(booking)
        if not is_verified and booking.email:
            try:
                from app.booking.email_otp import EmailOTPService
                await EmailOTPService(self.session).send_for_appointment(
                    session_id, booking.id, booking.email
                )
            except Exception:
                logger.exception("Failed to dispatch verification email on slot selection")

            booking.state = BookingState.EMAIL_VERIFICATION_PENDING.value
            await self.session.commit()

            return (
                "Can you do me a favor? I sent you a verification email already; "
                "once you open it, copy/paste the 6-digit verification code here.\n\n"
                "Note: Do also check your spam folder just in case, and mark it not-spam for seamless future.",
                self._chat_metadata(
                    booking,
                    "awaiting_verification_and_call_pref",
                    slots=[s.model_dump(mode="json") for s in availability.slots],
                    selected_slot=selected_slot_obj.model_dump(mode="json"),
                )
            )

        try:
            booked = await self.book_selected_slot(
                booking.id,
                conversation_id,
                session_id,
                selected_slot_obj.start,
                availability.timezone
            )
            local_zone = ZoneInfo(availability.timezone)
            dur = int((booked.end_time - booked.start_time).total_seconds() // 60)
            is_pacific = "Los_Angeles" in (booked.timezone or "") or "Pacific" in (booked.timezone or "")
            tz_label = "PT" if is_pacific else booked.start_time.astimezone(local_zone).strftime("%Z")
            return (
                f"Great! I've booked your appointment for "
                f"{booked.start_time.astimezone(local_zone):%a, %b %d at %I:%M %p} {tz_label} ({dur} min). "
                f"You'll receive a calendar invitation at {booked.email}.",
                self._chat_metadata(booked, "booked")
            )
        except SlotUnavailable as exc:
            fresh_response = self._format_slots(exc.availability)
            return (
                f"Sorry, that slot was just taken. Here are the updated available times:\n\n{fresh_response}",
                self._chat_metadata(booking, "slot_unavailable", slots=[
                    slot.model_dump(mode="json") for slot in exc.availability.slots
                ], timezone=exc.availability.timezone)
            )
        except InvalidBookingRequest as exc:
            return (
                str(exc),
                self._chat_metadata(booking, "booking_failed")
            )
        except CalendarError:
            logger.exception("Calendar booking failed for booking_id=%s", booking.id)
            return (
                "I couldn't confirm the appointment due to a calendar error. Please try again.",
                self._chat_metadata(booking, "calendar_error")
            )

    def _parse_slot_selection(self, message: str) -> Optional[int]:
        """Parse slot selection index from user message.

        Returns:
            1-based index of selected slot (1-6), or None if no clear selection.
        """
        message_lower = message.lower()

        # Check for ordinal words
        ordinal_map = {
            "first": 1, "1st": 1,
            "second": 2, "2nd": 2,
            "third": 3, "3rd": 3,
            "fourth": 4, "4th": 4,
            "fifth": 5, "5th": 5,
            "sixth": 6, "6th": 6
        }

        for word, index in ordinal_map.items():
            if re.search(rf"\b{re.escape(word)}\b", message_lower):
                return index

        # Check for simple numbers 1-6
        number_match = re.search(r'^\s*([1-6])\s*$', message) or re.search(r'\b(?:option|slot|choice|number|#)\s*([1-6])\b', message_lower) or re.search(r'\b([1-6])\b', message)
        if number_match:
            return int(number_match.group(1))

        # No clear selection
        return None

    async def _handle_reschedule_with_time(
        self,
        booking: AppointmentModel,
        conversation_id: uuid.UUID,
        user_message: str
    ) -> tuple[str, dict]:
        """Handle reschedule when user provides a new time."""
        # Parse the requested time
        timezone_name = await self._get_operating_timezone()
        try:
            zone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise CalendarError("The configured calendar timezone is invalid.") from exc

        now_local = datetime.now(zone)
        requested_date, requested_start = self._parse_requested_schedule(
            user_message,
            zone,
            now_local
        )

        if requested_start is None:
            return (
                "I couldn't understand that time. Please provide a specific time like "
                "'tomorrow at 10am' or 'Friday at 2pm'.",
                self._chat_metadata(booking, "invalid_reschedule_time")
            )

        # Get conversation to extract session_id
        conversation = await self.session.get(ConversationModel, conversation_id)
        if conversation is None:
            raise BookingNotFound()
        session_id = conversation.session_id

        # Attempt to reschedule
        try:
            rescheduled = await self.reschedule_booking(
                booking.id,
                conversation_id,
                session_id,
                requested_start
            )
            local_zone = ZoneInfo(timezone_name)
            is_pacific = "Los_Angeles" in timezone_name or "Pacific" in timezone_name
            tz_label = "PT" if is_pacific else rescheduled.start_time.astimezone(local_zone).strftime("%Z")
            return (
                f"I've rescheduled your appointment to "
                f"{rescheduled.start_time.astimezone(local_zone):%a, %b %d at %I:%M %p} {tz_label}. "
                f"You'll receive an updated calendar invitation.",
                self._chat_metadata(rescheduled, "rescheduled")
            )
        except InvalidBookingRequest as exc:
            return (
                str(exc),
                self._chat_metadata(booking, "reschedule_failed")
            )
        except CalendarError:
            logger.exception("Calendar reschedule failed for booking_id=%s", booking.id)
            return (
                "I couldn't reschedule due to a calendar error. Please try again.",
                self._chat_metadata(booking, "calendar_error")
            )

    async def _get_operating_timezone(self) -> str:
        """Operating timezone for Nav's appointments (Rule 26). Defaults to Pacific Time."""
        default_tz = getattr(self.config, "APPOINTMENT_DEFAULT_TIMEZONE", None)
        if default_tz:
            return default_tz
        return await asyncio.to_thread(self.calendar.get_timezone)

    def _reservations_available(self) -> bool:
        """Whether DB-backed slot reservations apply in the current context.

        Reservation gating is only meaningful against a real database session;
        mocked sessions (unit tests) skip the reservation layer entirely and
        fall back to the previous availability-based behavior.
        """
        enabled = getattr(self.config, "APPOINTMENT_SLOT_RESERVATION_ENABLED", True)
        return bool(enabled) and isinstance(self.session, AsyncSession)

    def _defer_cancel_until_calendar_reconciles(
        self, booking: AppointmentModel
    ) -> tuple[str, dict]:
        logger.warning(
            "Cancellation deferred while Calendar create outcome is unresolved "
            "(booking_id=%s, event_id=%s)",
            booking.id,
            booking.calendar_event_id,
        )
        return (
            "Your appointment request is still being confirmed. Please ask me to cancel again shortly.",
            self._chat_metadata(booking, "booking_in_progress"),
        )

    def _slot_taken_response(
        self,
        booking: AppointmentModel,
        refreshed: AppointmentAvailability,
        prefix: str = "Sorry, that slot was just taken by someone else.",
    ) -> tuple[str, dict]:
        """Graceful rejection with refreshed availability (no 500s)."""
        fresh_response = self._format_slots(refreshed)
        return (
            f"{prefix} Here are the updated available times:\n\n{fresh_response}",
            self._chat_metadata(
                booking,
                "slot_unavailable",
                slots=[slot.model_dump(mode="json") for slot in refreshed.slots],
                timezone=refreshed.timezone,
            ),
        )

    async def get_availability(
        self,
        booking_id: uuid.UUID,
        conversation_id: uuid.UUID,
        requested_date: Optional[date] = None,
        session_id: Optional[str] = None,
        variant: Optional[str] = None,
        slot_duration: Optional[int] = None,
    ) -> AppointmentAvailability:
        booking = await self._get_owned_booking(
            booking_id,
            conversation_id,
            session_id,
            require_session=session_id is not None
        )
        if booking.status != BookingStatus.PENDING.value:
            raise InvalidBookingRequest("This booking is not awaiting a time selection.")

        timezone_name = await self._get_operating_timezone()
        try:
            zone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise CalendarError("The configured calendar timezone is invalid.") from exc

        now_local = datetime.now(zone)
        effective_requested_date = requested_date or booking.requested_date
        first_date = effective_requested_date or now_local.date()
        if first_date < now_local.date():
            raise InvalidBookingRequest("Appointment date must be today or later.")

        if variant == "inactivity":
            query_start_date = now_local.date()
            query_end_date = query_start_date + timedelta(days=40)
        elif variant == "responsive" or (requested_date is None and effective_requested_date is None and not booking.requested_time_text):
            query_start_date = now_local.date()
            query_end_date = query_start_date + timedelta(days=50)
        elif effective_requested_date is not None:
            query_start_date = effective_requested_date
            query_end_date = effective_requested_date
        else:
            query_start_date = first_date
            query_end_date = first_date + timedelta(days=self.config.APPOINTMENT_DAYS_AHEAD)

        if effective_requested_date is None and booking.requested_time_text and variant is None:
            parsed_date, parsed_start = self._parse_requested_schedule(
                booking.requested_time_text,
                zone,
                now_local
            )
            if parsed_date:
                if parsed_date < now_local.date():
                    raise InvalidBookingRequest("Appointment date must be today or later.")
                booking.requested_date = parsed_date
                booking.requested_start_time = parsed_start
                first_date = parsed_date
                final_date = parsed_date
                effective_requested_date = parsed_date
                query_start_date = parsed_date
                query_end_date = parsed_date

        if (
            self.config.APPOINTMENT_WORKDAY_START_HOUR
            >= self.config.APPOINTMENT_WORKDAY_END_HOUR
        ):
            raise CalendarError("Appointment workday hours are not configured correctly.")

        work_start = time(self.config.APPOINTMENT_WORKDAY_START_HOUR)
        work_end = time(self.config.APPOINTMENT_WORKDAY_END_HOUR)
        query_start = datetime.combine(query_start_date, work_start, tzinfo=zone)
        query_end = datetime.combine(query_end_date, work_end, tzinfo=zone)
        busy_periods = await asyncio.to_thread(
            self.calendar.get_busy_periods,
            query_start,
            query_end
        )

        if variant == "inactivity":
            slots = self._get_inactivity_slots(now_local, zone, busy_periods)
        elif variant == "responsive" or (requested_date is None and effective_requested_date is None and not booking.requested_time_text):
            slots = self._get_responsive_slots(now_local, zone, busy_periods)
        else:
            dur = slot_duration or (
                int((booking.end_time - booking.start_time).total_seconds() // 60)
                if (booking.start_time and booking.end_time)
                else self.config.APPOINTMENT_SLOT_DURATION_MINUTES
            )
            slots = self._available_slots(
                query_start_date,
                query_end_date,
                now_local,
                zone,
                busy_periods,
                slot_minutes=dur,
            )

        if booking.requested_start_time and effective_requested_date is not None:
            desired = booking.requested_start_time.astimezone(zone)
            matching = [slot for slot in slots if slot.start == desired]
            if matching:
                slots = matching

        # Exclude intervals already held by another user's active reservation
        # (or a confirmed appointment) so a reserved slot is never offered or
        # silently re-booked while the first user completes verification.
        if self._reservations_available():
            try:
                await sweep_expired_reservations(self.session)
                reserved = await reserved_ranges(
                    self.session,
                    query_start,
                    query_end,
                    exclude_booking_id=booking.id,
                )
                if reserved:
                    slots = [
                        slot for slot in slots
                        if not any(
                            intervals_overlap(slot.start, slot.end, r_start, r_end)
                            for r_start, r_end in reserved
                        )
                    ]
            except Exception:
                logger.exception(
                    "Reservation filtering failed for booking_id=%s; "
                    "falling back to calendar-only availability",
                    booking.id,
                )

        return AppointmentAvailability(
            booking_id=booking.id,
            date=effective_requested_date,
            timezone=timezone_name,
            slots=slots
        )

    async def book_selected_slot(
        self,
        booking_id: uuid.UUID,
        conversation_id: uuid.UUID,
        session_id: str,
        start_time: datetime,
        timezone_name: str
    ) -> AppointmentModel:
        booking = await self._get_owned_booking(
            booking_id,
            conversation_id,
            session_id,
            require_session=True,
            lock=True
        )
        if booking.status == BookingStatus.CONFIRMED.value:
            return booking
        if booking.status not in (
            BookingStatus.PENDING.value,
            BookingStatus.FAILED.value
        ):
            raise InvalidBookingRequest("This booking cannot be confirmed.")
        if self._missing_fields(booking):
            raise InvalidBookingRequest("Required booking details are incomplete.")
        await self._require_email_verification(booking, session_id=session_id)

        booking_id = booking.id
        event_id = booking.id.hex
        if booking.calendar_event_id == event_id:
            try:
                existing_event = await asyncio.to_thread(
                    self.calendar.get_event,
                    event_id
                )
            except CalendarEventNotFound:
                pass
            else:
                event_start = self._event_datetime(existing_event, "start")
                event_end = self._event_datetime(existing_event, "end")
                if self._reservations_available():
                    try:
                        reservation = await get_consumable_reservation(
                            self.session, booking.id, event_start, event_end
                        )
                        if reservation is None:
                            await reserve_slot(
                                self.session,
                                booking.id,
                                event_start,
                                event_end,
                                booking.timezone or await self._get_operating_timezone(),
                                expires_in_seconds=self.config.APPOINTMENT_RESERVATION_EXPIRY_SECONDS,
                            )
                        await confirm_reservation(self.session, booking.id, event_id)
                    except SlotReservationConflict as exc:
                        await self.session.rollback()
                        logger.exception(
                            "Google event exists but its interval conflicts with "
                            "another active reservation (booking_id=%s, event_id=%s)",
                            booking.id,
                            event_id,
                        )
                        raise CalendarError(
                            "The existing calendar event could not be reconciled safely."
                        ) from exc
                booking.start_time = event_start
                booking.end_time = event_end
                booking.status = BookingStatus.CONFIRMED.value
                booking.state = BookingState.BOOKED.value
                booking.timezone = await self._get_operating_timezone()
                try:
                    await self.session.commit()
                except Exception as exc:
                    logger.exception(
                        "Existing Google event was found but database reconciliation "
                        "failed (booking_id=%s, event_id=%s)",
                        booking.id,
                        event_id,
                    )
                    await self.session.rollback()
                    raise CalendarError(
                        "The existing calendar event needs confirmation retry."
                    ) from exc
                return booking

        operating_timezone = await self._get_operating_timezone()
        calendar_timezone = await asyncio.to_thread(self.calendar.get_timezone)
        if timezone_name not in (operating_timezone, calendar_timezone):
            raise InvalidBookingRequest(
                "The selected timezone does not match the connected calendar."
            )
        try:
            requested_zone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise InvalidBookingRequest("The selected timezone is invalid.") from exc
        if start_time.tzinfo is None or start_time.utcoffset() is None:
            raise InvalidBookingRequest("The selected time must include a timezone.")
        localized_start = start_time.astimezone(requested_zone)
        slot_dur = (
            int((booking.end_time - booking.start_time).total_seconds() // 60)
            if (booking.start_time and booking.end_time)
            else self.config.APPOINTMENT_SLOT_DURATION_MINUTES
        )
        localized_end = localized_start + timedelta(minutes=slot_dur)

        # The DB reservation (created when the user originally picked the slot)
        # is the transactional source of truth while email verification ran:
        # consume it directly instead of re-deriving availability from Google.
        hold = None
        if self._reservations_available():
            try:
                hold = await get_consumable_reservation(
                    self.session, booking.id, localized_start, localized_end
                )
            except Exception:
                logger.exception(
                    "Reservation lookup failed for booking_id=%s; "
                    "falling back to availability re-check",
                    booking.id,
                )
                hold = None

        if hold is not None:
            selected_start = localized_start
            selected_end = localized_end
            selected_timezone = timezone_name
        else:
            availability = await self.get_availability(
                booking_id,
                conversation_id,
                requested_date=localized_start.date(),
                session_id=session_id,
                slot_duration=slot_dur,
            )
            selected_slot = next(
                (
                    slot for slot in availability.slots
                    if slot.start == localized_start
                ),
                None
            )
            if selected_slot is None:
                refreshed = await self.get_availability(
                    booking_id,
                    conversation_id,
                    requested_date=localized_start.date(),
                    session_id=session_id,
                    slot_duration=slot_dur,
                )
                raise SlotUnavailable(refreshed)
            selected_start = selected_slot.start
            selected_end = selected_slot.end
            selected_timezone = availability.timezone

            # No prior hold (legacy row or API-driven booking): take one now so
            # the confirmed interval is also enforced at the database level.
            if self._reservations_available():
                try:
                    await reserve_slot(
                        self.session,
                        booking.id,
                        selected_start,
                        selected_end,
                        selected_timezone,
                        expires_in_seconds=self.config.APPOINTMENT_RESERVATION_EXPIRY_SECONDS,
                    )
                except SlotReservationConflict:
                    refreshed = await self.get_availability(
                        booking_id,
                        conversation_id,
                        requested_date=localized_start.date(),
                        session_id=session_id,
                        slot_duration=slot_dur,
                    )
                    raise SlotUnavailable(refreshed) from None

        booking.state = BookingState.BOOKING_IN_PROGRESS.value
        booking.status = BookingStatus.PENDING.value
        booking.start_time = selected_start
        booking.end_time = selected_end
        booking.timezone = selected_timezone
        booking.calendar_event_id = event_id
        if self._reservations_available():
            if not await mark_reservation_processing(
                self.session,
                booking.id,
                selected_start,
                selected_end,
                event_id,
            ):
                # A valid in-flight reservation is already non-expiring.
                if hold is None or getattr(hold, "status", None) != "processing":
                    logger.error(
                        "Cannot protect booking during Calendar creation: "
                        "reservation missing (booking_id=%s)",
                        booking.id,
                    )
                    raise CalendarError(
                        "The appointment slot could not be secured. Please retry."
                    )
        await self.session.commit()

        # Retrieve attendee call preference from conversation metadata if present
        conversation = await self.session.get(ConversationModel, conversation_id)
        wants_phone_call = None
        conv_meta = getattr(conversation, "conv_metadata", None)
        if isinstance(conv_meta, dict):
            wants_phone_call = conv_meta.get("wants_phone_call")

        # Recheck Google immediately before insertion to catch external calendar
        # changes made after availability was displayed. The DB exclusion
        # constraint remains the authority for concurrent Ivan bookings.
        busy_periods = await asyncio.to_thread(
            self.calendar.get_busy_periods, selected_start, selected_end
        )
        if any(
            intervals_overlap(selected_start, selected_end, busy_start, busy_end)
            for busy_start, busy_end in busy_periods
        ):
            refreshed = await self.get_availability(
                booking_id,
                conversation_id,
                requested_date=selected_start.astimezone(requested_zone).date(),
                session_id=session_id,
                slot_duration=slot_dur,
            )
            if self._reservations_available():
                await release_reservations(
                    self.session, booking.id, include_processing=True
                )
            booking.status = BookingStatus.FAILED.value
            booking.state = BookingState.BOOKING_FAILED.value
            await self.session.commit()
            raise SlotUnavailable(refreshed)

        try:
            event = await asyncio.to_thread(
                self.calendar.create_event,
                self._event_payload(booking, event_id, wants_phone_call=wants_phone_call, config=self.config)
            )
        except CalendarError as create_error:
            # A timeout can occur after Google has created the event. Look it
            # up by the stable ID before deciding whether the slot is free.
            try:
                event = await asyncio.to_thread(self.calendar.get_event, event_id)
            except CalendarEventNotFound:
                if self._calendar_error_is_ambiguous(create_error):
                    logger.warning(
                        "Calendar create outcome is uncertain; keeping the "
                        "processing reservation (booking_id=%s, event_id=%s)",
                        booking.id,
                        event_id,
                    )
                    raise create_error
                if self._reservations_available():
                    await release_reservations(
                        self.session, booking.id, include_processing=True
                    )
                booking.status = BookingStatus.FAILED.value
                booking.state = BookingState.BOOKING_FAILED.value
                await self.session.commit()
                raise
            except CalendarError:
                logger.exception(
                    "Unable to reconcile Calendar create failure; retaining "
                    "processing reservation (booking_id=%s, event_id=%s)",
                    booking.id,
                    event_id,
                )
                raise create_error

        booking.calendar_event_id = event.get("id", event_id)
        booking.status = BookingStatus.CONFIRMED.value
        booking.state = BookingState.BOOKED.value
        if self._reservations_available():
            await confirm_reservation(
                self.session, booking.id, event.get("id", event_id)
            )
        try:
            await self.session.commit()
        except Exception as exc:
            logger.exception(
                "Calendar event exists but booking confirmation commit failed; "
                "processing reservation retained for retry "
                "(booking_id=%s, event_id=%s)",
                booking.id,
                event_id,
            )
            await self.session.rollback()
            raise CalendarError(
                "The calendar event was created but confirmation needs retry."
            ) from exc
        return booking

    async def cancel_booking(
        self,
        booking_id: uuid.UUID,
        conversation_id: uuid.UUID,
        session_id: str
    ) -> AppointmentModel:
        booking = await self._get_owned_booking(
            booking_id,
            conversation_id,
            session_id,
            require_session=True,
            lock=True
        )
        return await self._cancel_booking_record(booking)

    async def _cancel_booking_record(
        self,
        booking: AppointmentModel
    ) -> AppointmentModel:
        if booking.status == BookingStatus.CANCELLED.value:
            return booking
        if booking.status != BookingStatus.CONFIRMED.value:
            raise InvalidBookingRequest("Only a confirmed booking can be cancelled.")
        if booking.calendar_event_id:
            await asyncio.to_thread(
                self.calendar.delete_event,
                booking.calendar_event_id
            )
        booking.status = BookingStatus.CANCELLED.value
        booking.state = BookingState.CANCELLED.value
        # Free the interval: released rows never conflict in slot_reservations.
        if self._reservations_available():
            await release_reservations(self.session, booking.id, include_confirmed=True)
        await self.session.commit()
        return booking

    async def reschedule_booking(
        self,
        booking_id: uuid.UUID,
        conversation_id: uuid.UUID,
        session_id: str,
        start_time: datetime
    ) -> AppointmentModel:
        booking = await self._get_owned_booking(
            booking_id,
            conversation_id,
            session_id,
            require_session=True,
            lock=True
        )
        return await self._reschedule_booking_record(booking, start_time)

    async def _reschedule_booking_record(
        self,
        booking: AppointmentModel,
        start_time: datetime
    ) -> AppointmentModel:
        if booking.status != BookingStatus.CONFIRMED.value or not booking.calendar_event_id:
            raise InvalidBookingRequest("Only a confirmed booking can be rescheduled.")
        if start_time.tzinfo is None or start_time.utcoffset() is None:
            raise InvalidBookingRequest("The selected time must include a timezone.")

        timezone_name = await self._get_operating_timezone()
        try:
            zone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise InvalidBookingRequest("The calendar timezone is invalid.") from exc
        localized_start = start_time.astimezone(zone)
        slot_minutes = self.config.APPOINTMENT_SLOT_DURATION_MINUTES
        localized_end = localized_start + timedelta(minutes=slot_minutes)
        work_start = time(self.config.APPOINTMENT_WORKDAY_START_HOUR)
        work_end = time(self.config.APPOINTMENT_WORKDAY_END_HOUR)
        start_minute = localized_start.hour * 60 + localized_start.minute
        work_start_minute = self.config.APPOINTMENT_WORKDAY_START_HOUR * 60
        if (
            localized_start.date() < datetime.now(zone).date()
            or localized_start.weekday() >= 5
            or localized_start.time() < work_start
            or localized_end.time() > work_end
            or (start_minute - work_start_minute) % slot_minutes != 0
            or localized_start.second != 0
            or localized_start.microsecond != 0
        ):
            raise InvalidBookingRequest("The requested time is outside the appointment schedule.")

        events = await asyncio.to_thread(
            self.calendar.list_events,
            localized_start,
            localized_end
        )
        conflicts = [
            event for event in events
            if event.get("id") != booking.calendar_event_id
            and event.get("status") != "cancelled"
            and event.get("transparency") != "transparent"
        ]
        if conflicts:
            raise InvalidBookingRequest("The selected time is no longer available.")

        # Reservation lifecycle: release the old hold, then take the new
        # interval under the EXCLUDE constraint before touching Google. Any
        # overlap (another user's hold or confirmed appointment) aborts here.
        # The old confirmed interval is replaced inside reserve_slot's
        # savepoint so a conflict restores it without rolling back this session.
        if self._reservations_available():
            try:
                await reserve_slot(
                    self.session,
                    booking.id,
                    localized_start,
                    localized_end,
                    timezone_name,
                    expires_in_seconds=self.config.APPOINTMENT_RESERVATION_EXPIRY_SECONDS,
                    replace_confirmed=True,
                )
            except SlotReservationConflict as exc:
                # reserve_slot already rolled back its own failed savepoint
                # plus surrounding transaction state.
                raise InvalidBookingRequest(
                    "The selected time is no longer available."
                ) from exc

        booking.start_time = localized_start
        booking.end_time = localized_end
        booking.timezone = timezone_name
        try:
            event = await asyncio.to_thread(
                self.calendar.update_event,
                booking.calendar_event_id,
                self._event_payload(booking, booking.calendar_event_id)
            )
        except CalendarError:
            await self.session.rollback()
            raise
        booking.start_time = self._event_datetime(event, "start")
        booking.end_time = self._event_datetime(event, "end")
        if self._reservations_available():
            await confirm_reservation(self.session, booking.id, booking.calendar_event_id)
        await self.session.commit()
        return booking

    @staticmethod
    def _event_datetime(event: dict, key: str) -> datetime:
        value = event.get(key, {}).get("dateTime")
        if not value:
            raise CalendarError("Google Calendar returned an invalid event.")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise CalendarError("Google Calendar returned an invalid event time.") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise CalendarError("Google Calendar returned a timezone-naive event.")
        return parsed

    @staticmethod
    def _calendar_error_is_ambiguous(error: CalendarError) -> bool:
        """Whether an event insert may have succeeded despite the error."""
        if isinstance(error, CalendarRateLimitError):
            return True
        if isinstance(error, CalendarUnavailableError):
            status = error.provider_status
            return status is None or status in (408, 429) or status >= 500
        return False

    async def get_owned_booking(
        self,
        booking_id: uuid.UUID,
        conversation_id: uuid.UUID,
        session_id: str
    ) -> AppointmentModel:
        return await self._get_owned_booking(
            booking_id,
            conversation_id,
            session_id,
            require_session=True
        )

    async def _get_owned_booking(
        self,
        booking_id: uuid.UUID,
        conversation_id: uuid.UUID,
        session_id: Optional[str],
        require_session: bool,
        lock: bool = False
    ) -> AppointmentModel:
        query = select(AppointmentModel).where(
            AppointmentModel.id == booking_id,
            AppointmentModel.conversation_id == conversation_id
        )
        if lock:
            query = query.with_for_update()
        result = await self.session.execute(query)
        booking = result.scalar_one_or_none()
        if booking is None:
            raise BookingNotFound()

        conversation = await self.session.get(ConversationModel, conversation_id)
        if conversation is None:
            raise BookingNotFound()
        if require_session:
            token_hash = hash_session_token(session_id or "")
            guest_session = await self.session.get(GuestSessionModel, token_hash)
            if (
                guest_session is None
                or guest_session.expires_at <= datetime.now(timezone.utc)
                or conversation.owner_session_hash != token_hash
            ):
                raise BookingNotFound()
        return booking

    async def _require_email_verification(
        self, booking: AppointmentModel, *, session_id: Optional[str] = None
    ) -> None:
        conversation = await self.session.get(ConversationModel, booking.conversation_id)
        if conversation is None:
            raise BookingNotFound()
        expected_session_hash = (
            hash_session_token(session_id) if session_id else conversation.owner_session_hash
        )
        if not expected_session_hash:
            raise EmailVerificationRequired(EMAIL_VERIFICATION_REQUIRED_MESSAGE)
        result = await self.session.execute(
            select(EmailOTPVerificationModel.id).where(
                EmailOTPVerificationModel.booking_id == booking.id,
                EmailOTPVerificationModel.email == (booking.email or "").lower(),
                EmailOTPVerificationModel.session_hash == expected_session_hash,
                EmailOTPVerificationModel.verified_at.is_not(None),
            )
        )
        if result.scalar_one_or_none() is None:
            raise EmailVerificationRequired(EMAIL_VERIFICATION_REQUIRED_MESSAGE)

    async def _invalidate_email_verification(self, booking: AppointmentModel) -> None:
        result = await self.session.execute(
            select(EmailOTPVerificationModel)
            .where(EmailOTPVerificationModel.booking_id == booking.id)
            .with_for_update()
        )
        verification = result.scalar_one_or_none()
        if isinstance(verification, EmailOTPVerificationModel):
            verification.verified_at = None
            verification.otp_hash = ""
            verification.otp_salt = ""
            verification.expires_at = datetime.now(timezone.utc)

    async def _collect_details(
        self,
        booking: AppointmentModel,
        message: str,
        is_new_booking: bool = False,
        asked_field: Optional[str] = None,
        skip_issue_extraction: bool = False,
    ) -> None:
        missing_before = self._missing_fields(booking)
        asked = lambda field: asked_field == field

        deferred_error: Optional[InvalidBookingRequest] = None

        # 1. Email extraction
        try:
            previous_email = booking.email
            email_match = self.EMAIL_PATTERN.search(message)
            if email_match:
                try:
                    booking.email = validate_email(
                        email_match.group(0),
                        check_deliverability=False
                    ).normalized.lower()
                except EmailNotValidError as exc:
                    raise InvalidBookingRequest(
                        "That email address doesn’t look valid. Please enter a valid email."
                    ) from exc
            if previous_email and booking.email and previous_email.lower() != booking.email.lower():
                await self._invalidate_email_verification(booking)
            elif booking.email is None and asked("email") and "@" in message:
                candidate = message.strip()
                try:
                    booking.email = validate_email(
                        candidate,
                        check_deliverability=False
                    ).normalized.lower()
                except EmailNotValidError as exc:
                    raise InvalidBookingRequest(
                        "That email address doesn’t look valid. Please enter a valid email."
                    ) from exc
        except InvalidBookingRequest as exc:
            # Keep going so valid fields in the same message are still saved.
            deferred_error = deferred_error or exc

        # 2. Phone extraction
        try:
            phone_match = self.PHONE_PATTERN.search(message)
            if phone_match and len(phone_match.group(0).strip()) >= 7:
                try:
                    self._set_valid_phone(booking, phone_match.group(0))
                except InvalidPhoneNumber:
                    # A clearly detected but invalid phone deserves targeted feedback
                    # even when the user included it alongside other details.
                    raise
                except InvalidBookingRequest:
                    if asked("phone"):
                        raise
            elif (
                booking.phone is None
                and asked("phone")
                and re.search(r"\d", message)
                and not self.INQUIRY_QUESTION_PATTERN.search(message)
            ):
                if re.fullmatch(r"\+?[\d\s().-]{7,20}", message.strip()):
                    self._set_valid_phone(booking, message.strip())
                else:
                    raise InvalidBookingRequest(
                        "That doesn't look like a phone number. Please include the number with its country/ISD code, e.g. +1 415 555 2671."
                    )
        except InvalidBookingRequest as exc:
            # Keep going so valid fields in the same message are still saved.
            deferred_error = deferred_error or exc

        # 3. Name extraction
        clean_name_msg = message.strip().rstrip(".?! \t\n\r")
        name_match = self.NAME_PATTERN.search(message)
        is_plain_name = self.is_valid_person_name(clean_name_msg)
        if name_match:
            cand_name = name_match.group(1).strip().rstrip(".?! \t\n\r")
            if self.is_valid_person_name(cand_name):
                booking.name = cand_name
        elif not is_new_booking and booking.name is None and asked("name"):
            name_parts = [p.strip() for p in re.split(r"[,;\n]+", clean_name_msg) if p.strip()]
            candidate = name_parts[0] if name_parts else clean_name_msg
            if self.is_valid_person_name(candidate):
                booking.name = candidate

        # 4. Issue extraction
        # Let a user revise an appointment's purpose explicitly while intake is
        # active. Ordinary answers such as a name or company never replace it.
        if booking.issue:
            revised_reason = re.match(
                r"^\s*(?:actually\s*[,:-]?\s*)?(?:instead\s*[,:-]?\s*)?"
                r"(?:i(?:'d|\s+would)\s+like\s+to\s+discuss|"
                r"i\s+want\s+to\s+discuss|the\s+(?:new\s+)?reason\s+is|"
                r"change\s+(?:the\s+)?reason\s+to|let's\s+change\s+it\s+to)\s+"
                r"(.+?)\s*[.!?]*\s*$",
                message,
                re.IGNORECASE,
            )
            if revised_reason:
                revised_text = re.sub(
                    r"\s+instead\s*$", "", revised_reason.group(1), flags=re.IGNORECASE
                )
                normalized_reason = self.normalize_meeting_reason(
                    revised_text
                )
                if normalized_reason:
                    booking.issue = normalized_reason

        if not booking.issue and not skip_issue_extraction:
            issue_match = self.ISSUE_PATTERN.search(message)
            if issue_match:
                extracted_issue = self.normalize_meeting_reason(issue_match.group(1).strip().rstrip(".,"))
                if extracted_issue:
                    booking.issue = extracted_issue
            elif asked("issue"):
                alt_match = re.search(r"\b(?:about|regarding)\s+([^.!?]+)", message, re.IGNORECASE)
                if alt_match:
                    extracted_issue = self.normalize_meeting_reason(alt_match.group(1).strip().rstrip(".,"))
                    if extracted_issue:
                        booking.issue = extracted_issue
                elif not is_new_booking and asked("issue") and not is_plain_name:
                    candidate = message.strip().rstrip(".?!")
                    is_pure_booking_request = bool(re.search(
                        r"^(?:(?:yes\s*,?\s*)?(?:i'd\s+like\s+to|i\s+would\s+like\s+to|i'd|i\s+would|i\s+want\s+to|can\s+i|could\s+i|please)\s+)?"
                        r"(?:book|schedule|set\s+up|make|arrange)\s+(?:(?:me\s+)?an?\s+)?(?:appointment|consultation|meeting|call|time|slot)\s*"
                        r"(?:(?:for\s+(?:me|us)\s+)?(?:with\s+(?:nav|him))?|(?:with\s+(?:nav|him)\s+)?(?:for\s+(?:me|us))?)?[.?!,\s]*$",
                        candidate.strip(),
                        re.IGNORECASE
                    ))
                    is_affirmative_or_ack = bool(re.search(
                        r"^(?:yes|yed|yess|ues|tes|yea|sure|ok|okay|yep|yeah|please|definitely|certainly|no|nope|thanks|thank\s+you)(?:[\s,]+(?:please|thanks|thank\s+you|nav|ivan))?[.!]?$",
                        candidate,
                        re.IGNORECASE
                    ))
                    if (
                        len(candidate) <= 300
                        and not is_pure_booking_request
                        and not is_affirmative_or_ack
                        and not self.is_pure_contact_request(candidate)
                        and not self.EMAIL_PATTERN.search(candidate)
                        and not self.PHONE_PATTERN.search(candidate)
                        and not self.INQUIRY_QUESTION_PATTERN.search(candidate)
                    ):
                        extracted_issue = self.normalize_meeting_reason(candidate)
                        if extracted_issue:
                            booking.issue = extracted_issue

        if booking.issue:
            booking.issue = self.normalize_meeting_reason(booking.issue)


        # 5. Company Name extraction
        company_match = self.COMPANY_PATTERN.search(message)
        if company_match:
            cand = company_match.group(1).strip().rstrip(".,")
            if self.is_valid_company_name(cand, issue=booking.issue):
                booking.company_name = cand
        elif booking.company_name is None:
            if asked("company_name"):
                alt_match = re.search(
                    r"\b(?:company|organization|organisation)\s+(?:is|called|named)\s+([^,.!?]+)",
                    message,
                    re.IGNORECASE
                )
                if alt_match:
                    cand = alt_match.group(1).strip().rstrip(".,")
                    if self.is_valid_company_name(cand, issue=booking.issue):
                        booking.company_name = cand
                elif not self.EMAIL_PATTERN.search(message) and not self.PHONE_PATTERN.search(message):
                    candidate = message.strip().rstrip(".")
                    if self.is_valid_company_name(candidate, issue=booking.issue):
                        booking.company_name = candidate
            elif re.search(r"[,;\n]", message):
                parts = [p.strip() for p in re.split(r"[,;\n]+", message) if p.strip()]
                for p in parts:
                    clean_p = p.rstrip(".")
                    if (
                        clean_p != booking.name
                        and not self.EMAIL_PATTERN.search(clean_p)
                        and not self.PHONE_PATTERN.search(clean_p)
                        and self.is_valid_company_name(clean_p, issue=booking.issue)
                    ):
                        booking.company_name = clean_p
                        break

        # 6. Requested Time Text
        requested_match = self.REQUESTED_TIME_TEXT_PATTERN.search(message)
        if requested_match:
            booking.requested_time_text = requested_match.group(0).strip()

        # Every field that could be read is now on the booking; report the
        # first problem (e.g. a phone number missing a digit) afterwards.
        if deferred_error is not None:
            raise deferred_error

    async def _sync_user_memory(self, booking: AppointmentModel, conversation_id: uuid.UUID) -> None:
        """Sync validated booking details into session-scoped UserMemory."""
        try:
            conversation = await self.session.get(ConversationModel, conversation_id)
            if (
                conversation
                and getattr(conversation, "owner_session_hash", None)
                and isinstance(conversation.owner_session_hash, str)
            ):
                facts = {}
                if booking.name:
                    facts["name"] = booking.name
                if booking.email and self.is_valid_booking_email(booking.email):
                    facts["email"] = booking.email
                if booking.phone:
                    facts["phone"] = booking.phone
                if booking.company_name and self.is_valid_company_name(booking.company_name, issue=booking.issue):
                    facts["company"] = booking.company_name
                    facts["company_name"] = booking.company_name
                if booking.issue:
                    norm_issue = self.normalize_meeting_reason(booking.issue)
                    if norm_issue:
                        facts["issue"] = norm_issue
                        facts["normalized_meeting_reason"] = norm_issue
                if facts:
                    from app.conversation.user_memory import UserMemoryService
                    await UserMemoryService(self.session).remember_facts(
                        conversation.owner_session_hash,
                        facts,
                        user_id=getattr(conversation, "user_id", None)
                    )
        except Exception:
            logger.exception("Failed to sync booking details to user memory")

    @staticmethod
    def phone_validation_message(reason: str, include_retry: bool = False) -> str:
        """Return clear, consistent guidance for a phone-number validation failure."""
        messages = {
            "missing_country_code": "Please include your country/ISD code, starting with + (for example, +1 415 555 2671).",
            "too_short": "That number seems too short for the country code you provided. Please check that you included all the digits.",
            "too_long": "That number seems too long for the country code you provided. Please check the digits.",
            "invalid_country_code": "That country/ISD code doesn't look valid. Please check it and include the number starting with +.",
            "invalid_length": "That number doesn't appear to have a valid length for its country code. Please check the digits.",
            "invalid_number": "That number doesn't appear valid for this country code. Please check whether a digit is missing or incorrect.",
            "invalid_format": "I couldn't read that as a phone number. Please check the country/ISD code and digits.",
        }
        message = messages.get(reason, messages["invalid_number"])
        if include_retry:
            message = f"{message} Please send your phone number again."
        return message

    @staticmethod
    def _phone_validation_reason(raw_phone: str) -> Optional[str]:
        """Classify invalid phone input without guessing at the exact typo."""
        clean_phone = raw_phone.strip()
        if not clean_phone.startswith("+"):
            return "missing_country_code"

        if phonenumbers is None:
            digit_count = sum(c.isdigit() for c in clean_phone)
            return "too_short" if digit_count < 8 else None

        try:
            parsed = phonenumbers.parse(clean_phone, None)
        except phonenumbers.NumberParseException as exc:
            if exc.error_type == phonenumbers.NumberParseException.INVALID_COUNTRY_CODE:
                return "invalid_country_code"
            if exc.error_type == phonenumbers.NumberParseException.TOO_SHORT_AFTER_IDD:
                return "too_short"
            return "invalid_format"

        possible_reason = phonenumbers.is_possible_number_with_reason(parsed)
        if possible_reason == phonenumbers.ValidationResult.TOO_SHORT:
            return "too_short"
        if possible_reason == phonenumbers.ValidationResult.TOO_LONG:
            return "too_long"
        if possible_reason == phonenumbers.ValidationResult.INVALID_COUNTRY_CODE:
            return "invalid_country_code"
        if possible_reason == phonenumbers.ValidationResult.INVALID_LENGTH:
            return "invalid_length"
        if not phonenumbers.is_valid_number(parsed):
            return "invalid_number"
        return None

    def _set_valid_phone(self, booking: AppointmentModel, raw_phone: str) -> None:
        previous_phone = booking.phone
        clean_phone = raw_phone.strip()
        reason = self._phone_validation_reason(clean_phone)
        if reason:
            raise InvalidPhoneNumber(reason)
        if phonenumbers is None:
            booking.phone = clean_phone
            if previous_phone and previous_phone != booking.phone:
                booking.phone_verified_at = None
            return
        parsed = phonenumbers.parse(clean_phone, None)
        booking.phone = phonenumbers.format_number(
            parsed,
            phonenumbers.PhoneNumberFormat.E164
        )
        if previous_phone and previous_phone != booking.phone:
            booking.phone_verified_at = None

    @staticmethod
    def _parse_requested_schedule(
        text: str,
        zone: ZoneInfo,
        now_local: datetime
    ) -> tuple[Optional[date], Optional[datetime]]:
        text_lower = text.lower()
        target_date = None
        if "tomorrow" in text_lower:
            target_date = (now_local + timedelta(days=1)).date()
        elif "today" in text_lower:
            target_date = now_local.date()
        else:
            iso_date = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", text_lower)
            if iso_date:
                try:
                    target_date = date.fromisoformat(iso_date.group(1))
                except ValueError as exc:
                    raise InvalidBookingRequest(
                        "That appointment date is invalid."
                    ) from exc
            else:
                weekday_match = re.search(
                    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
                    text_lower
                )
                if weekday_match:
                    weekdays = (
                        "monday", "tuesday", "wednesday", "thursday",
                        "friday", "saturday", "sunday"
                    )
                    target_weekday = weekdays.index(weekday_match.group(1))
                    days_ahead = (target_weekday - now_local.weekday()) % 7
                    target_date = (now_local + timedelta(days=days_ahead)).date()

        time_match = re.search(
            r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(am|pm)\b",
            text_lower
        )
        if target_date is None or not time_match:
            return target_date, None

        hour = int(time_match.group(1)) % 12
        if time_match.group(3) == "pm":
            hour += 12
        minute = int(time_match.group(2) or 0)
        local_start = datetime.combine(
            target_date,
            time(hour, minute),
            tzinfo=zone
        )
        return target_date, local_start

    @classmethod
    def extract_issue_from_user_message(cls, message: str) -> Optional[str]:
        return cls._extract_issue_from_user_message(message)

    _SELF_INTRO_PATTERN = re.compile(
        r"\b(?:i(?:'m|\s+am)\s+(?:the\s+)?(?:cto|ceo|coo|cfo|ciso|vp|director|head|manager|founder|co-founder|president|partner|lead|senior|principal|chief)\b|"
        r"(?:my|our)\s+(?:company|organization|org|firm|business|startup|team|department|dept)\s+(?:is|are|was|has)\b|"
        r"\b(?:our\s+budget|my\s+budget)\s+is\b)",
        re.IGNORECASE
    )

    # Pattern to extract a business intent clause from within a compound intro message
    _EMBEDDED_INTENT_PATTERN = re.compile(
        r"(?:i\s+want\s+to|we\s+want\s+to|i'd\s+like\s+to|we'd\s+like\s+to|i\s+need\s+to|we\s+need\s+to|i\s+am\s+looking\s+to|we\s+are\s+looking\s+to|i'm\s+looking\s+to|we're\s+looking\s+to)\s+"
        r"(?:integrate|implement|deploy|adopt|use|leverage|explore|build|develop|improve|scale|optimise|optimize|transform|automate|streamline)\s+"
        r"([^.!?]{5,120})",
        re.IGNORECASE
    )

    @staticmethod
    def _extract_issue_from_user_message(message: str) -> Optional[str]:
        """Extracts substantive business problem, challenge, or topic from a user message."""
        if not message or len(message.strip()) < 8:
            return None
        msg_clean = message.strip()
        # ADDED: Reject internal system triggers immediately
        if (
            msg_clean == "__booking_inactivity_timeout__"
            or AppointmentBookingService.is_assessment_access_request(msg_clean)
        ):
            return None

        # Skip messages that are pure contact requests, cancellations, refusals, contact info, or factual media lookups
        if (
            AppointmentBookingService.is_pure_contact_request(msg_clean)
            or AppointmentBookingService.is_factual_media_lookup(msg_clean)
            or AppointmentBookingService.CANCEL_PATTERN.search(msg_clean)
            or AppointmentBookingService.PRIVACY_REFUSAL_PATTERN.search(msg_clean)
            or AppointmentBookingService.EMAIL_PATTERN.search(msg_clean)
            or (AppointmentBookingService.PHONE_PATTERN.search(msg_clean) and len(AppointmentBookingService.PHONE_PATTERN.search(msg_clean).group(0)) >= 7)
            or AppointmentBookingService.NAME_PATTERN.search(msg_clean)
            or (
                len(msg_clean.split()) in (1, 2, 3)
                and AppointmentBookingService.is_valid_person_name(msg_clean)
                and not re.search(r"\b(?:ai|data|cloud|strategy|transformation|issue|problem|help|question|discuss|meeting|appointment|roadmap)\b", msg_clean, re.IGNORECASE)
            )
        ):
            return None

        # Skip short conversational acknowledgments or greetings
        if re.search(r"^(?:(?:hi|hello|hey|greetings|good\s+morning|good\s+afternoon|good\s+evening)\b[\s,!.]*)+$", msg_clean, re.IGNORECASE):
            return None
        if re.search(r"^(?:yes|no|sure|ok|okay|yep|nope|thanks|thank\s+you)[.!]?$", msg_clean, re.IGNORECASE):
            return None

        # Skip general FAQ or knowledge queries about Nav/podcasts/etc.
        if re.search(
            r"\b(?:who\s+is|what\s+is\s+(?:the\s+)?(?:latest\s+episode|ctmc|tnt|nav|the\s+thethi|maturity\s+code)|tell\s+me\s+about\s+(?:nav|podcast|ctmc)|where\s+does\s+nav)\b",
            msg_clean,
            re.IGNORECASE
        ):
            return None

        # Skip informational inquiries / questions about Nav/services/frameworks
        if AppointmentBookingService.INQUIRY_QUESTION_PATTERN.search(msg_clean):
            return None

        # Skip informational inquiries / summaries of past discussions, meetings, podcasts
        if re.search(
            r"\b(?:"
            r"(?:summarize|recap|outline|review|explain|give\s+me\s+a\s+summary\s+of|summary\s+of)\s+(?:the\s+|our\s+|their\s+|that\s+|my\s+|nav(?:'s)?\s+)?(?:recent\s+|latest\s+|last\s+|previous\s+|prior\s+|private\s+|confidential\s+|past\s+)*(?:discussion|conversation|meeting|interview|podcast|webinar|call)\b|"
            r"(?:summarize|tell\s+me|explain|recap|outline|review)\s+(?:what|everything\s+that)\b.{0,60}?\b(?:discuss|discussed|talk|talked|say|said|mention|mentioned|cover|covered)\b|"
            r"what\s+(?:did|was|were|has|have)\b.{0,60}?\b(?:discuss|discussed|talk|talked|say|said)\b"
            r")",
            msg_clean,
            re.IGNORECASE
        ):
            return None

        # Guard: multi-sentence introductory messages that contain role/company self-identification
        # may embed a business intent but should never be stored verbatim as the meeting reason.
        # Try to extract only the embedded business intent clause; if none is found, return None.
        is_self_intro = bool(AppointmentBookingService._SELF_INTRO_PATTERN.search(msg_clean))
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', msg_clean) if s.strip()]
        is_multi_sentence = len(sentences) > 1
        if is_self_intro or (is_multi_sentence and len(msg_clean) > 100):
            # First try: "discuss X with Nav"
            discuss_match = re.search(r"\bdiscuss\s+(.+?)\s+with\s+(?:the\s+)?(?:nav|him)\b", msg_clean, re.IGNORECASE)
            if discuss_match:
                norm = AppointmentBookingService.normalize_meeting_reason(discuss_match.group(1).strip().rstrip("?.!"))
                if norm:
                    return norm
            # Second try: embedded action intent ("I want to integrate AI into...")
            intent_match = AppointmentBookingService._EMBEDDED_INTENT_PATTERN.search(msg_clean)
            if intent_match:
                clause = intent_match.group(1).strip().rstrip(".,;")
                # Build natural reason: "integrate AI into our CX department"
                verb_match = re.search(
                    r"(?:i\s+want\s+to|we\s+want\s+to|i'd\s+like\s+to|we'd\s+like\s+to|i\s+need\s+to|we\s+need\s+to|i\s+am\s+looking\s+to|we\s+are\s+looking\s+to|i'm\s+looking\s+to|we're\s+looking\s+to)\s+"
                    r"((?:integrate|implement|deploy|adopt|use|leverage|explore|build|develop|improve|scale|optimise|optimize|transform|automate|streamline)\s+[^.!?]{5,120})",
                    msg_clean,
                    re.IGNORECASE
                )
                if verb_match:
                    candidate = verb_match.group(1).strip().rstrip(".,;")
                    norm = AppointmentBookingService.normalize_meeting_reason(candidate)
                    if norm:
                        return norm
            # Could not extract a clean clause from an intro message — do not use the full message
            return None

        # Rule 25: Podcast Guest Appearance detection
        if re.search(
            r"\b(?:podcast\s+(?:guest|appearance)|guest\s+(?:appearance|on\s+(?:the\s+)?(?:podcast|show)|on\s+nav's)|"
            r"be\s+(?:a\s+)?guest|appear\s+on\s+(?:the\s+)?(?:podcast|show)|guest\s+speaker)\b",
            msg_clean,
            re.IGNORECASE
        ):
            return "Podcast Guest Appearance"

        # Extract from phrases like "I want to discuss ... with Nav"
        discuss_match = re.search(r"\bdiscuss\s+(.+?)\s+with\s+(?:the\s+)?(?:nav|him)\b", msg_clean, re.IGNORECASE)
        if discuss_match:
            norm = AppointmentBookingService.normalize_meeting_reason(discuss_match.group(1).strip().rstrip("?.!"))
            if norm:
                return norm

        # Extract from phrases like "I want Nav to personally review our company's AI transformation roadmap"
        review_match = re.search(
            r"\b(?:review|advise\s+on|guide\s+on|look\s+at|evaluate)\s+(.+?)(?:\s+with\s+(?:the\s+)?(?:nav|him))?[.!?]*$",
            msg_clean,
            re.IGNORECASE
        )
        if review_match:
            candidate = review_match.group(1).strip().rstrip("?.!")
            norm = AppointmentBookingService.normalize_meeting_reason(candidate)
            if norm:
                return norm

        # Clean common introductory inquiry wrappers
        cleaned = re.sub(
            r"^(?:(?:we\s+are|we're|i\s+am|i'm)\s+(?:struggling\s+with|facing|dealing\s+with|having\s+(?:an?\s+issue|trouble|problems?)\s+with)\s+)",
            "",
            msg_clean,
            flags=re.IGNORECASE
        )
        cleaned = re.sub(
            r"^(?:(?:can\s+you\s+help\s+(?:us|me)\s+with|how\s+(?:can|do)\s+(?:we|i)|i\s+need\s+help\s+with|we\s+need\s+help\s+with|our\s+problem\s+is|my\s+problem\s+is|the\s+issue\s+is)\s+)",
            "",
            cleaned,
            flags=re.IGNORECASE
        )
        cleaned = re.sub(
            r"^(?:(?:tell\s+me\s+about|what\s+is|what\s+are|how\s+to)\s+)",
            "",
            cleaned,
            flags=re.IGNORECASE
        )
        cleaned = re.sub(r"^(?:an?\s+|the\s+)(?=(?:problem|issue|challenge)\b)", "", cleaned, flags=re.IGNORECASE)
        trimmed = AppointmentBookingService._trim_topic_clause(cleaned)
        norm = AppointmentBookingService.normalize_meeting_reason(trimmed)
        if norm and not AppointmentBookingService.is_pure_contact_request(norm) and not AppointmentBookingService.is_factual_media_lookup(norm):
            return norm

        return None


    async def _get_prior_issue_from_conversation(self, conversation_id: uuid.UUID) -> Optional[str]:
        """Look back through recent user messages in the conversation to find a stated issue."""
        try:
            stmt = (
                select(MessageModel.content)
                .where(
                    MessageModel.conversation_id == conversation_id,
                    MessageModel.role == "user"
                )
                .order_by(MessageModel.created_at.desc())
                .limit(10)
            )
            res = await self.session.execute(stmt)
            user_messages = res.scalars().all()
            for msg in user_messages:
                issue = self._extract_issue_from_user_message(msg)
                if issue and not self.is_pure_contact_request(issue):
                    return issue
        except Exception:
            logger.exception("Failed to query prior conversation messages for booking issue")
        return None

    @classmethod
    def _describe_missing(cls, missing: list[str]) -> str:
        """Human-readable list of the booking fields that are still missing."""
        phrases = {
            "issue": "the reason for your meeting",
            "name": "your name",
            "email": "your email address",
            "company_name": "your company name",
            "phone": "your mobile number",
        }
        items = [phrases[f] for f in missing if f in phrases]
        if not items:
            return "a few more details"
        if len(items) == 1:
            return items[0]
        return ", ".join(items[:-1]) + " and " + items[-1]

    @staticmethod
    def _saved_field_labels(before: tuple, after: tuple) -> str:
        """Labels of contact fields that went from empty to saved in this turn.

        Both tuples are ordered (name, email, phone, company_name, ...).
        """
        labels = ("name", "email address", "phone number", "company name")
        saved = [labels[i] for i in range(4) if not before[i] and after[i]]
        if not saved:
            return ""
        if len(saved) == 1:
            return saved[0]
        return ", ".join(saved[:-1]) + " and " + saved[-1]

    @staticmethod
    def _missing_fields(booking: AppointmentModel) -> list[str]:
        return [field for field in AppointmentBookingService.REQUIRED_FIELDS
                if not getattr(booking, field)]

    def _invalid_required_fields(self, booking: AppointmentModel) -> list[str]:
        invalid = []
        try:
            validate_email(booking.email, check_deliverability=False)
        except (EmailNotValidError, TypeError):
            invalid.append("email")

        if booking.phone and self._phone_validation_reason(booking.phone):
            invalid.append("phone")
        return invalid

    def _apply_contact_details(
        self,
        booking: AppointmentModel,
        details: Optional[dict[str, Optional[str]]]
    ) -> Optional[InvalidPhoneNumber]:
        if not details:
            return None
        phone_validation_error = None
        for field in self.REQUIRED_FIELDS:
            value = details.get(field)
            if not value and field == "company_name":
                value = details.get("company")
            if value and not getattr(booking, field):
                clean_val = str(value).strip()
                if field == "email":
                    if self.is_valid_booking_email(clean_val):
                        normalized = validate_email(clean_val, check_deliverability=False).normalized.lower()
                        setattr(booking, field, normalized)
                elif field == "phone":
                    try:
                        self._set_valid_phone(booking, clean_val)
                    except InvalidPhoneNumber as exc:
                        phone_validation_error = exc
                elif field == "company_name":
                    if self.is_valid_company_name(clean_val, issue=booking.issue):
                        setattr(booking, field, clean_val)
                elif field == "issue":
                    if not self.is_pure_contact_request(clean_val):
                        setattr(booking, field, self.normalize_meeting_reason(clean_val))
                elif field == "name":
                    if self.is_valid_person_name(clean_val):
                        setattr(booking, field, clean_val)
                else:
                    setattr(booking, field, clean_val)
        return phone_validation_error

    @staticmethod
    def _add_business_days(start_date: date, num_days: int) -> date:
        current = start_date
        added = 0
        while added < num_days:
            current += timedelta(days=1)
            if current.weekday() < 5:
                added += 1
        return current

    @staticmethod
    def _business_day_difference(date1: date, date2: date) -> int:
        if date1 > date2:
            date1, date2 = date2, date1
        current = date1
        diff = 0
        while current < date2:
            current += timedelta(days=1)
            if current.weekday() < 5:
                diff += 1
        return diff

    def _available_slots(
        self,
        first_date: date,
        final_date: date,
        now_local: datetime,
        zone: ZoneInfo,
        busy_periods: list[tuple[datetime, datetime]],
        slot_minutes: Optional[int] = None,
    ) -> list[AppointmentSlot]:
        work_start = time(self.config.APPOINTMENT_WORKDAY_START_HOUR)
        work_end = time(self.config.APPOINTMENT_WORKDAY_END_HOUR)
        slot_dur = slot_minutes or self.config.APPOINTMENT_SLOT_DURATION_MINUTES
        slots = []
        current_date = first_date
        while current_date <= final_date:
            if current_date.weekday() < 5:
                slot_start = datetime.combine(current_date, work_start, tzinfo=zone)
                day_end = datetime.combine(current_date, work_end, tzinfo=zone)
                while slot_start + timedelta(minutes=slot_dur) <= day_end:
                    slot_end = slot_start + timedelta(minutes=slot_dur)
                    if slot_start > now_local and not self._overlaps_busy(
                        slot_start,
                        slot_end,
                        busy_periods
                    ):
                        slots.append(AppointmentSlot(start=slot_start, end=slot_end))
                    slot_start = slot_end
            current_date += timedelta(days=1)
        return slots

    def _get_inactivity_slots(
        self,
        now_local: datetime,
        zone: ZoneInfo,
        busy_periods: list[tuple[datetime, datetime]],
    ) -> list[AppointmentSlot]:
        """Rule 19: 1 slot over next 5 business days (30 min) + 2 slots after 15 days (45 min each, <= 3 business days apart)."""
        slots = []
        today = now_local.date()
        # Window 1: Next 5 business days, 30-min duration
        window1_end = self._add_business_days(today, 5)
        near_slots = self._available_slots(
            today,
            window1_end,
            now_local,
            zone,
            busy_periods,
            slot_minutes=30,
        )
        if near_slots:
            slots.append(near_slots[0])

        # Window 2: After 15 days, 45-min duration
        window2_start = today + timedelta(days=15)
        window2_end = window2_start + timedelta(days=21)
        future_slots = self._available_slots(
            window2_start,
            window2_end,
            now_local,
            zone,
            busy_periods,
            slot_minutes=45,
        )
        if future_slots:
            slot2 = future_slots[0]
            slots.append(slot2)
            slot3 = None
            for cand in future_slots[1:]:
                diff = self._business_day_difference(slot2.start.date(), cand.start.date())
                if diff <= 3:
                    slot3 = cand
                    break
            if slot3:
                slots.append(slot3)
            elif len(future_slots) > 1:
                slots.append(future_slots[1])

        return slots

    def _get_responsive_slots(
        self,
        now_local: datetime,
        zone: ZoneInfo,
        busy_periods: list[tuple[datetime, datetime]],
    ) -> list[AppointmentSlot]:
        """Rule 20: 4 slots after 15 days, all 45 min each, strictly one per day across 4 distinct days."""
        today = now_local.date()
        window_start = today + timedelta(days=15)
        window_end = window_start + timedelta(days=30)
        candidate_slots = self._available_slots(
            window_start,
            window_end,
            now_local,
            zone,
            busy_periods,
            slot_minutes=45,
        )
        seen_dates = set()
        slots = []
        for slot in candidate_slots:
            d = slot.start.date()
            if d not in seen_dates:
                seen_dates.add(d)
                slots.append(slot)
                if len(slots) == 4:
                    break
        return slots

    @staticmethod
    def _overlaps_busy(
        start: datetime,
        end: datetime,
        busy_periods: list[tuple[datetime, datetime]]
    ) -> bool:
        return any(start < busy_end and end > busy_start for busy_start, busy_end in busy_periods)

    @staticmethod
    def _event_payload(
        booking: AppointmentModel,
        event_id: str,
        wants_phone_call: Optional[bool] = None,
        config: Optional[Any] = None,
    ) -> dict:
        cfg = config or settings
        organizer_email = getattr(cfg, "CALENDAR_ORGANIZER_EMAIL", "ivan@tnt4.us")
        organizer_name = getattr(cfg, "CALENDAR_ORGANIZER_NAME", "Ivan - Nav's Digi-twin")

        # Rule 25: Meeting invitation reason and summary
        issue_reason = booking.issue or "Podcast Guest Appearance"
        if not booking.issue or re.search(
            r"\b(?:podcast|guest\s+appearance|podcast\s+guest|be\s+(?:a\s+)?guest|nav(?:'s)?\s+show)\b",
            booking.issue,
            re.IGNORECASE,
        ):
            issue_reason = "Podcast Guest Appearance"
            summary = "Podcast Guest Appearance"
        else:
            summary = booking.issue

        # Rule 22: Meeting location and call preference
        if wants_phone_call is True and booking.phone:
            call_pref = f"Yes (Phone: {booking.phone})"
            location = booking.phone
        elif wants_phone_call is False:
            call_pref = "No (Email / Google Meet only)"
            location = "Google Meet"
        else:
            call_pref = "Not specified"
            location = "Google Meet"

        return {
            "id": event_id,
            "summary": summary,
            "description": (
                "Ivan appointment\n\n"
                f"Organizer: {organizer_name} <{organizer_email}>\n"
                f"Name: {booking.name}\n"
                f"Company: {booking.company_name}\n"
                f"Phone: {booking.phone}\n"
                f"Location: {location}\n"
                f"Phone Call Requested: {call_pref}\n"
                f"Reason: {issue_reason}"
            ),
            "location": location,
            "organizer": {
                "email": organizer_email,
                "displayName": organizer_name,
            },
            "start": {
                "dateTime": booking.start_time.isoformat(),
                "timeZone": booking.timezone
            },
            "end": {
                "dateTime": booking.end_time.isoformat(),
                "timeZone": booking.timezone
            },
            "attendees": [{"email": booking.email}],
        }

    @staticmethod
    def _format_slots(availability: AppointmentAvailability) -> str:
        if not availability.slots:
            return (
                "I couldn’t find an open appointment slot in the available schedule. "
                "Would you like me to check another date?"
            )
        local_zone = ZoneInfo(availability.timezone)
        is_pacific = "Los_Angeles" in availability.timezone or "Pacific" in availability.timezone
        formatted = []
        for i, slot in enumerate(availability.slots, start=1):
            dur = int((slot.end - slot.start).total_seconds() // 60)
            slot_pacific = slot.start.astimezone(local_zone)
            tz_label = "PT" if is_pacific else slot_pacific.strftime("%Z")
            formatted.append(f"{i}. {slot_pacific:%a, %b %d at %I:%M %p} {tz_label} ({dur} min)")
        return "\n".join(formatted)

    @staticmethod
    def _chat_metadata(
        booking: AppointmentModel,
        state: str,
        missing_fields: Optional[list[str]] = None,
        **extra
    ) -> dict:
        data = {
            "booking_id": str(booking.id),
            "state": state,
            "missing_fields": missing_fields or [],
            **extra
        }
        if booking.issue:
            data["issue"] = booking.issue
            data["normalized_meeting_reason"] = booking.issue
        return data
