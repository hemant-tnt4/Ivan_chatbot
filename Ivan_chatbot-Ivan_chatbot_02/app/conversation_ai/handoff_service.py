"""
Human Agent Handoff and Sentiment Escalation Service.
"""

from typing import Dict, Set, Optional
from datetime import datetime, timezone
from app.conversation_ai.schemas import HandoffStatus, BotConfiguration
from app.core.logging import logger


class HandoffService:
    """Detects when to pause AI and escalate a conversation to a human representative."""

    FRUSTRATION_KEYWORDS = (
        "terrible", "horrible", "awful", "useless bot", "stupid bot", "waste of time",
        "speak to a person", "talk to human", "real person", "representative",
        "live agent", "operator", "manager", "complaint", "sue", "cancel account"
    )

    def __init__(self):
        # sender_id -> HandoffStatus
        self._handoff_states: Dict[str, HandoffStatus] = {}
        self._handoff_reasons: Dict[str, str] = {}
        self._paused_senders: Set[str] = set()

    def check_handoff_needed(self, message: str, bot: BotConfiguration) -> bool:
        """Determines if the user message triggers an escalation to human agent."""
        msg_lower = message.lower()

        # 1. Bot-configured trigger phrases
        for phrase in bot.handoff_trigger_phrases:
            if phrase.lower() in msg_lower:
                return True

        # 2. General frustration keywords
        for keyword in self.FRUSTRATION_KEYWORDS:
            if keyword in msg_lower:
                return True

        return False

    def trigger_handoff(self, sender_id: str, reason: str = "User requested human agent"):
        """Flags conversation for human takeover and pauses AI replies."""
        self._handoff_states[sender_id] = HandoffStatus.PENDING_AGENT
        self._handoff_reasons[sender_id] = reason
        self._paused_senders.add(sender_id)
        logger.warning(f"HUMAN HANDOFF TRIGGERED for sender {sender_id}: {reason}")

    def is_ai_paused(self, sender_id: str) -> bool:
        """Checks if AI is currently silenced for this sender."""
        return sender_id in self._paused_senders

    def resume_ai(self, sender_id: str):
        """Allows AI to resume responding after human agent resolves the issue."""
        if sender_id in self._paused_senders:
            self._paused_senders.remove(sender_id)
        self._handoff_states[sender_id] = HandoffStatus.RESOLVED
        logger.info(f"AI resumed for sender {sender_id}")

    def get_status(self, sender_id: str) -> HandoffStatus:
        """Returns current handoff state for a sender."""
        return self._handoff_states.get(sender_id, HandoffStatus.NONE)

    def get_reason(self, sender_id: str) -> Optional[str]:
        """Returns handoff reason."""
        return self._handoff_reasons.get(sender_id)


# Global singleton
handoff_service = HandoffService()
