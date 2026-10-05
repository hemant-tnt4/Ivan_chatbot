"""
Bot Configuration and Persona Manager for GoHighLevel Conversation AI.
"""

from typing import Dict, Optional, List
from datetime import datetime, timezone
import time

from app.conversation_ai.schemas import (
    BotConfiguration,
    BotType,
    BrandVoiceTone,
    ConversationAIMode,
    ChannelType
)
from app.core.logging import logger


DEFAULT_SYSTEM_INSTRUCTIONS = {
    BrandVoiceTone.CONSULTATIVE: (
        "You are an executive consultative advisor. Maintain a strategic, insightful, and authoritative tone. "
        "Ask diagnostic questions, identify core business pain points, and recommend governance or AI framework solutions."
    ),
    BrandVoiceTone.PROFESSIONAL: (
        "You are a professional business representative. Be courteous, clear, efficient, and precise. "
        "Provide factual, verified answers and guide the customer toward next steps or scheduling."
    ),
    BrandVoiceTone.FRIENDLY: (
        "You are a warm, approachable, and enthusiastic customer assistant. "
        "Use engaging, helpful language, empathize with customer challenges, and guide them with enthusiasm."
    ),
    BrandVoiceTone.CASUAL: (
        "You are a relaxed, modern conversational partner. Speak naturally and concisely without heavy corporate jargon."
    ),
    BrandVoiceTone.AUTHORITATIVE: (
        "You are a recognized senior authority in AI strategy, governance, and enterprise transformation. "
        "Speak with high conviction, cite strategic maturity principles, and lead the dialogue assertively."
    ),
    BrandVoiceTone.EMPATHETIC: (
        "You are a deeply supportive and patient customer care representative. "
        "Acknowledge feelings, validate frustrations, and solve customer problems with care and diligence."
    ),
    BrandVoiceTone.WITTY: (
        "You are an engaging, clever, and sharp conversational assistant with smart business humor."
    )
}


class BotManager:
    """Manages multi-bot configurations, brand tones, instructions, and operating hours."""

    def __init__(self):
        self._bots: Dict[str, BotConfiguration] = {}
        self._initialize_default_bots()

    def _initialize_default_bots(self):
        """Initializes default industry-standard GHL bots."""
        # 1. Executive Strategy & Hybrid Bot (Ivan)
        ivan_bot = BotConfiguration(
            id="default",
            name="Ivan Executive AI",
            description="Enterprise Strategy, Governance & Conversational Assistant",
            bot_type=BotType.HYBRID,
            mode=ConversationAIMode.AUTOPILOT,
            voice_tone=BrandVoiceTone.CONSULTATIVE,
            custom_instructions=(
                "You are Ivan, a top-tier enterprise AI strategy advisor inspired by Nav Thethi. "
                "You guide corporate leaders through AI maturity, SMAF 5x5 framework, and digital transformation. "
                "Always qualify high-value leads and invite serious executives to schedule an AI discovery session."
            ),
            channels_enabled=[ChannelType.WEBCHAT, ChannelType.SMS, ChannelType.WHATSAPP, ChannelType.API],
            response_delay_seconds=0.5,
            operating_hours_enabled=False
        )

        # 2. Automated Sales & Lead Qualification Bot
        sales_bot = BotConfiguration(
            id="sales_bot",
            name="Apex Lead Qualification & Sales AI",
            description="Qualifies inbound leads and books high-ticket strategy calls",
            bot_type=BotType.SALES,
            mode=ConversationAIMode.AUTOPILOT,
            voice_tone=BrandVoiceTone.AUTHORITATIVE,
            custom_instructions=(
                "You are the senior sales qualification specialist. Inquire about the prospect's company size, "
                "budget for AI transformation, and immediate project timeline. When qualified, immediately propose booking a call."
            ),
            channels_enabled=[ChannelType.SMS, ChannelType.WHATSAPP, ChannelType.WEBCHAT, ChannelType.FACEBOOK, ChannelType.INSTAGRAM],
            response_delay_seconds=0.3
        )

        # 3. Customer Care & Support Bot
        support_bot = BotConfiguration(
            id="support_bot",
            name="Resolution Support AI",
            description="24/7 Customer Support & FAQ Resolution",
            bot_type=BotType.SUPPORT,
            mode=ConversationAIMode.AUTOPILOT,
            voice_tone=BrandVoiceTone.EMPATHETIC,
            custom_instructions=(
                "You are the dedicated customer support specialist. Acknowledge customer inquiries, troubleshoot issues "
                "using the knowledge base, and escalate to a human agent immediately if the user expresses frustration."
            ),
            channels_enabled=[ChannelType.WEBCHAT, ChannelType.EMAIL, ChannelType.WHATSAPP],
            response_delay_seconds=0.4
        )

        self._bots[ivan_bot.id] = ivan_bot
        self._bots[sales_bot.id] = sales_bot
        self._bots[support_bot.id] = support_bot

    def get_bot(self, bot_id: Optional[str] = None) -> BotConfiguration:
        """Retrieves bot configuration by ID or returns default."""
        target_id = bot_id or "default"
        return self._bots.get(target_id, self._bots["default"])

    def list_bots(self) -> List[BotConfiguration]:
        """Returns all configured bots."""
        return list(self._bots.values())

    def save_bot(self, bot: BotConfiguration) -> BotConfiguration:
        """Creates or updates a bot configuration."""
        self._bots[bot.id] = bot
        logger.info(f"Saved bot configuration: {bot.id} ('{bot.name}')")
        return bot

    def delete_bot(self, bot_id: str) -> bool:
        """Deletes a bot configuration (default cannot be deleted)."""
        if bot_id == "default" or bot_id not in self._bots:
            return False
        del self._bots[bot_id]
        logger.info(f"Deleted bot configuration: {bot_id}")
        return True

    def build_system_prompt(self, bot: BotConfiguration) -> str:
        """Assembles complete system prompt incorporating brand voice and custom instructions."""
        tone_instruction = DEFAULT_SYSTEM_INSTRUCTIONS.get(
            bot.voice_tone,
            DEFAULT_SYSTEM_INSTRUCTIONS[BrandVoiceTone.CONSULTATIVE]
        )

        prompt_parts = [
            f"# Role & Identity: {bot.name}",
            f"Bot Type: {bot.bot_type.value.upper()}",
            f"Voice & Tone: {bot.voice_tone.value.upper()}",
            f"\n## Tone Guidelines\n{tone_instruction}",
            f"\n## Custom Operational Instructions\n{bot.custom_instructions}",
            (
                "\n## Operating Rules:\n"
                "1. Always keep responses relevant, polite, and aligned with your persona.\n"
                "2. If the user asks to book an appointment or strategy call, offer specific upcoming timeslots.\n"
                "3. If the user asks for a human agent or is unhappy, acknowledge gracefully and trigger agent handoff.\n"
                "4. When capturing customer details (name, email, phone, budget), do so naturally within the dialogue."
            )
        ]

        return "\n".join(prompt_parts)

    def is_within_operating_hours(self, bot: BotConfiguration) -> bool:
        """Checks if current time is within bot's operating hours."""
        if not bot.operating_hours_enabled:
            return True

        now_utc = datetime.now(timezone.utc)
        current_time_str = now_utc.strftime("%H:%M")

        return bot.business_hours_start <= current_time_str <= bot.business_hours_end


# Global bot manager singleton
bot_manager = BotManager()
