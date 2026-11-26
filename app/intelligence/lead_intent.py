"""Lead intent classification and consultative selling state management."""

import re
from typing import Any, Dict, List, Optional

from app.intelligence.schemas import LeadIntentState


class LeadIntentClassifier:
    """
    Evaluates commercial lead intent from conversation context and user signals.

    Lead-intent states:
    - EXPLORING: The user is learning about Nav, his work, or AI adoption.
    - QUALIFIED_INTEREST: The user has described a relevant business need and a plausible fit.
    - HIGH_INTENT: The user explicitly expresses a strong desire to engage Nav, requests next steps,
                   or supplies clear engagement requirements.
    - NOT_INTERESTED: The user declines an offered next step or asks to stop being prompted.
    - UNKNOWN: Evidence is insufficient to classify the user's commercial intent.

    Guiding rules:
    - Never classify a user as HIGH_INTENT solely because they mention a large budget,
      complain about business performance, or ask about Nav's expertise.
    - Dissatisfaction or objections take priority over advancing the sale.
    - Declinations must transition to NOT_INTERESTED and clear pending sales offers.
    - HIGH_INTENT alone NEVER authorizes booking.
    """

    _DECLINATION_PATTERNS = re.compile(
        r"\b(?:"
        r"no\s+thanks|no\s+thank\s+you|not\s+interested|not\s+now|not\s+right\s+now|"
        r"don't\s+want\s+(?:to\s+)?(?:book|meet|schedule|talk|invite)|"
        r"do\s+not\s+want\s+(?:to\s+)?(?:book|meet|schedule|talk|invite)|"
        r"don't\s+think\s+an?\s+assessment\s+will\s+help|"
        r"stop\s+(?:pitching|selling|pushing)|don't\s+pitch|don't\s+sell\s+me|"
        r"just\s+(?:want\s+)?(?:information|info)|only\s+(?:want\s+)?(?:information|info)|"
        r"just\s+looking|just\s+curious|never\s+mind|"
        r"don't\s+book|do\s+not\s+book|cancel\s+(?:booking|appointment)"
        r")\b",
        re.IGNORECASE
    )

    _HIGH_INTENT_EXPLICIT_PATTERNS = re.compile(
        r"\b(?:"
        r"(?:want\s+to|like\s+to|ready\s+to|hoping\s+to|looking\s+to)\s+"
        r"(?:hire|retain|engage|bring\s+in|bring\s+onboard|contract\s+with)\s+nav\b|"
        r"(?:hire|retain|contract\s+with)\s+nav\b|"
        r"how\s+(?:do|can|would)\s+(?:we|i)\s+(?:hire|retain|engage)\s+nav\b|"
        r"what\s+are\s+(?:the\s+)?next\s+steps\s+to\s+(?:work\s+with|hire|engage|retain)\s+nav\b|"
        r"we\s+want\s+nav\s+to\s+(?:consult|lead|advise|guide|help\s+our\s+board|work\s+with\s+us)\b|"
        r"can\s+we\s+(?:retain|hire|engage)\s+nav\b|"
        r"want\s+to\s+set\s+up\s+a\s+consulting\s+engagement\b|"
        r"speak\s+with\s+nav\s+about\s+(?:hiring|retaining|engaging|a\s+contract)\b"
        r")",
        re.IGNORECASE
    )

    _QUALIFIED_BUSINESS_NEED_PATTERNS = re.compile(
        r"\b(?:"
        r"we\s+(?:invested|spent|are\s+spending|allocated|put)\s+(?:\$?\d+|nearly|almost|around|about)|"
        r"(?:allocated\s+)?budget\s+(?:of\s+)?\$?\d+|"
        r"costs?\s+(?:are\s+)?(?:up|increasing|rising|doubled|growing)|"
        r"complaints?\s+(?:are\s+)?(?:up|increasing|rising|doubled|growing)|"
        r"our\s+(?:board|ceo|leadership|team)\s+(?:is\s+asking|wants|needs|expects)|"
        r"(?:ai|bot|agent)\s+(?:rollout|implementation|adoption|pilot|initiative|system)|"
        r"customer\s+experience|cx\s+(?:setup|bot|workflow|costs|complaints)|"
        r"pipeline\s+(?:yield|conversion|leak|problems?)|"
        r"sales\s+handoff|marketing\s+to\s+sales|"
        r"digital\s+transformation\s+(?:initiative|project|effort|budget)|"
        r"training\s+(?:our|the)\s+team|team\s+enablement|corporate\s+training"
        r")\b",
        re.IGNORECASE
    )

    _EXPLORING_PATTERNS = re.compile(
        r"\b(?:"
        r"who\s+is\s+nav|what\s+is\s+smaf|what\s+is\s+the\s+veto\s+protocol|what\s+is\s+roi|"
        r"tell\s+me\s+about|what\s+does\s+nav\s+charge|what\s+are\s+(?:his|nav's)\s+rates|"
        r"how\s+does\s+the\s+assessment\s+work|what\s+podcast|latest\s+episode|"
        r"what\s+services\s+does\s+nav|what\s+can\s+nav\s+do|what\s+is\s+nav's\s+background"
        r")\b",
        re.IGNORECASE
    )

    _OBJECTION_PATTERNS = re.compile(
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
        r"not\s+convinced|unconvinced|skeptical|don't\s+buy\s+it|don't\s+believe\s+that"
        r")\b",
        re.IGNORECASE
    )

    def is_objection(self, message: str) -> bool:
        """Check if message represents dissatisfaction or an objection."""
        if not message:
            return False
        return bool(self._OBJECTION_PATTERNS.search(message))

    @classmethod
    def _is_booking_request(cls, text: str) -> bool:
        if not text:
            return False
        try:
            from app.booking.service import AppointmentBookingService
            if AppointmentBookingService.EXPLICIT_CONTACT_REQUEST_PATTERN.search(text):
                return False
            return bool(
                AppointmentBookingService.BOOKING_INTENT_PATTERN.search(text)
                or AppointmentBookingService.IMPLICIT_TALK_NAV_PATTERN.search(text)
                or AppointmentBookingService.RESUME_BOOKING_PATTERN.search(text)
            )
        except Exception:
            return False

    def evaluate(
        self,
        current_message: str,
        recent_messages: Any = None,
        current_lead_state: Optional[Any] = None,
        current_state: Optional[Any] = None,
        is_objection: bool = False,
    ) -> LeadIntentState:
        """
        Evaluate and update the lead intent state.

        Args:
            current_message: Current message from the user.
            recent_messages: List of recent conversation messages or ConversationContext object.
            current_lead_state: Existing lead state from conversation metadata (enum or string).
            current_state: Alias for current_lead_state.
            is_objection: True if the current message represents dissatisfaction or an objection.

        Returns:
            Updated LeadIntentState.
        """
        clean_msg = (current_message or "").strip().lower()

        # Resolve state argument alias and normalize string to LeadIntentState
        raw_state = current_state if current_state is not None else current_lead_state
        resolved_lead_state: Optional[LeadIntentState] = None
        if isinstance(raw_state, LeadIntentState):
            resolved_lead_state = raw_state
        elif isinstance(raw_state, str):
            try:
                resolved_lead_state = LeadIntentState(raw_state)
            except ValueError:
                resolved_lead_state = None

        # Resolve messages list from ConversationContext if supplied
        msg_list: List[Any] = []
        if recent_messages:
            if hasattr(recent_messages, "recent_messages"):
                msg_list = recent_messages.recent_messages or []
            elif isinstance(recent_messages, list):
                msg_list = recent_messages

        # Detect objection
        msg_is_objection = is_objection or self.is_objection(clean_msg)

        # 1. Declination or refusal signals transition to NOT_INTERESTED
        if self._DECLINATION_PATTERNS.search(clean_msg):
            return LeadIntentState.NOT_INTERESTED

        # If already NOT_INTERESTED, do not transition out unless explicit request to hire/engage or book/meet with Nav
        if resolved_lead_state == LeadIntentState.NOT_INTERESTED:
            if self._HIGH_INTENT_EXPLICIT_PATTERNS.search(clean_msg) or self._is_booking_request(clean_msg):
                return LeadIntentState.HIGH_INTENT
            return LeadIntentState.NOT_INTERESTED

        # 2. Check for explicit HIGH_INTENT
        # Must have an explicit desire to engage/hire/retain Nav or book a meeting with Nav.
        # Budget alone or business frustration alone MUST NOT trigger HIGH_INTENT.
        if self._HIGH_INTENT_EXPLICIT_PATTERNS.search(clean_msg) or self._is_booking_request(clean_msg):
            return LeadIntentState.HIGH_INTENT

        # Check history for explicit engagement requests if user is following up
        context_text = ""
        if msg_list:
            context_text = " ".join(
                str(getattr(m, "content", "") if not isinstance(m, dict) else m.get("content", ""))
                for m in msg_list[-6:]
            ).lower()

        # If an objection is active, preserve current qualified/exploring state without elevating
        if msg_is_objection:
            if resolved_lead_state and resolved_lead_state != LeadIntentState.UNKNOWN:
                return resolved_lead_state
            return LeadIntentState.QUALIFIED_INTEREST

        # 3. Check for QUALIFIED_INTEREST (business need + plausible fit)
        # Check current message or context
        combined_text = f"{context_text} {clean_msg}"
        has_business_need = bool(
            self._QUALIFIED_BUSINESS_NEED_PATTERNS.search(clean_msg)
            or self._QUALIFIED_BUSINESS_NEED_PATTERNS.search(combined_text)
        )

        if has_business_need:
            # If current state was already HIGH_INTENT, keep it unless declined
            if resolved_lead_state == LeadIntentState.HIGH_INTENT:
                return LeadIntentState.HIGH_INTENT
            return LeadIntentState.QUALIFIED_INTEREST

        # 4. Check for EXPLORING
        if self._EXPLORING_PATTERNS.search(clean_msg):
            # If already qualified, keep qualified interest unless this is an isolated initial query
            if resolved_lead_state in (LeadIntentState.QUALIFIED_INTEREST, LeadIntentState.HIGH_INTENT):
                return resolved_lead_state
            return LeadIntentState.EXPLORING

        # 5. Fallback to existing state or UNKNOWN
        if resolved_lead_state and resolved_lead_state != LeadIntentState.UNKNOWN:
            return resolved_lead_state

        return LeadIntentState.UNKNOWN

    @staticmethod
    def can_propose_meeting(
        lead_state: LeadIntentState,
        is_dissatisfied_or_objection: bool = False,
        pending_offer_active: bool = False,
        recent_offer_count: int = 0
    ) -> bool:
        """
        Check whether Ivan is ethically permitted to offer a meeting.

        Rules:
        - Commercial interest is NOT booking consent.
        - When dissatisfied or objecting: NEVER offer a meeting. Dissatisfaction takes priority!
        - When NOT_INTERESTED: NEVER offer a meeting.
        - When already pending confirmation: DO NOT offer again.
        - Do not spam meeting offers if already declined or offered recently.
        """
        if is_dissatisfied_or_objection:
            return False

        if lead_state == LeadIntentState.NOT_INTERESTED:
            return False

        if pending_offer_active:
            return False

        if recent_offer_count >= 2:
            return False

        # Only appropriate for QUALIFIED_INTEREST or HIGH_INTENT
        return lead_state in (LeadIntentState.QUALIFIED_INTEREST, LeadIntentState.HIGH_INTENT)
