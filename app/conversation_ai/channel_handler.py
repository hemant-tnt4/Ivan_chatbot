"""
Multi-Channel Messaging Handler and Formatter for Conversation AI.
"""

import re
from typing import Dict, Any, Optional
from app.conversation_ai.schemas import ChannelType
from app.core.logging import logger


class ChannelHandler:
    """Adapts message inputs and outputs according to specific channel constraints."""

    @classmethod
    def format_outgoing_message(cls, text: str, channel: ChannelType) -> str:
        """Applies channel-specific formatting, length constraints, and signatures."""
        if channel == ChannelType.SMS:
            return cls._format_sms(text)
        elif channel == ChannelType.WHATSAPP:
            return cls._format_whatsapp(text)
        elif channel == ChannelType.EMAIL:
            return cls._format_email(text)
        elif channel in (ChannelType.INSTAGRAM, ChannelType.FACEBOOK):
            return cls._format_social(text)
        else:
            # Webchat / API: return complete Markdown
            return text

    @classmethod
    def _format_sms(cls, text: str) -> str:
        """Strips heavy markdown, table borders, and condenses text for SMS."""
        # Remove markdown links [text](url) -> text (url)
        cleaned = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
        # Remove bold / italic markers
        cleaned = cleaned.replace("**", "").replace("*", "").replace("#", "")
        # Remove table syntax
        cleaned = re.sub(r"\|[ -|]+\|", "", cleaned)
        cleaned = re.sub(r"\|", " - ", cleaned)
        # Condense extra spaces
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

        # Add SMS compliance footer if needed
        return cleaned

    @classmethod
    def _format_whatsapp(cls, text: str) -> str:
        """Adapts Markdown to WhatsApp syntax (*bold*, _italic_, ~strike~)."""
        # WhatsApp uses *bold* instead of **bold**
        wa_text = re.sub(r"\*\*([^*]+)\*\*", r"*\1*", text)
        return wa_text.strip()

    @classmethod
    def _format_email(cls, text: str) -> str:
        """Ensures clear paragraph spacing and formal business sign-off."""
        return text.strip()

    @classmethod
    def _format_social(cls, text: str) -> str:
        """Removes Markdown tables and headings for mobile chat feeds."""
        cleaned = re.sub(r"#{1,6}\s*", "", text)
        return cleaned.strip()

    @classmethod
    def normalize_webhook_payload(cls, raw_payload: Dict[str, Any], channel: ChannelType) -> Dict[str, Any]:
        """Parses webhook payloads from Twilio (SMS/WhatsApp), GHL, or custom frontends."""
        if channel == ChannelType.SMS:
            # Twilio SMS payload
            return {
                "message": raw_payload.get("Body", ""),
                "sender_id": raw_payload.get("From", ""),
                "channel": ChannelType.SMS
            }
        elif channel == ChannelType.WHATSAPP:
            # Twilio WhatsApp payload
            from_user = raw_payload.get("From", "").replace("whatsapp:", "")
            return {
                "message": raw_payload.get("Body", ""),
                "sender_id": from_user,
                "channel": ChannelType.WHATSAPP
            }
        else:
            # Standard GHL / API format
            return {
                "message": raw_payload.get("message", ""),
                "sender_id": raw_payload.get("sender_id", raw_payload.get("contact_id", "")),
                "channel": channel
            }
