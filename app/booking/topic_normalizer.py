"""LLM-based meeting-topic proposer used only when deterministic extraction fails.

Contract (deliberately narrow):
- This module only *proposes* a topic; it never decides anything.
- Callers must validate any proposal with
  ``AppointmentBookingService.normalize_meeting_reason`` before persisting or
  rendering it, so an LLM cannot smuggle unsafe content into the pipeline.
- Every failure (provider, timeout, malformed JSON, nonsense) degrades to
  ``None`` — booking intake never depends on LLM availability.
"""

import json
from typing import Optional

from app.context.schemas import LLMMessage, MessageRole
from app.core.config import settings
from app.core.logging import logger
from app.llm.gateway import LLMGateway

TOPIC_EXTRACTION_SYSTEM_PROMPT = (
    "You extract the meeting topic for an appointment booking system.\n"
    "From the user message, identify the single business subject the writer wants "
    "to discuss with Nav.\n"
    "Rules:\n"
    "- Reply with ONLY minified JSON: {\"topic\": \"...\"} or {\"topic\": null}\n"
    "- The topic is a concise noun or gerund phrase, at most 12 words, kept in the "
    "writer's own subject-matter wording.\n"
    "- The topic MUST NOT contain greetings, people's names, contact requests, "
    "booking verbs such as 'book', 'schedule', 'meet', 'talk to Nav', or phrases "
    "like 'I want', 'I need', 'I would like'.\n"
    "- If the message contains no clear topic (a question, chit-chat, greeting, "
    "contact request, or pure logistics), return {\"topic\": null}."
)


class LLMTopicNormalizer:
    """Propose a normalized meeting topic with a cheap instruction model."""

    def __init__(self, llm_gateway: Optional[LLMGateway] = None, model: Optional[str] = None):
        self.gateway = llm_gateway or LLMGateway()
        self.model = model or getattr(settings, "INTENT_ANALYZER_MODEL", None) or settings.DEFAULT_LLM_MODEL

    async def extract_topic(self, message: str) -> Optional[str]:
        """Return a proposed topic for the message, or None on any failure."""
        if not message or not message.strip():
            return None
        try:
            response = await self.gateway.generate(
                messages=[
                    LLMMessage(role=MessageRole.SYSTEM, content=TOPIC_EXTRACTION_SYSTEM_PROMPT),
                    LLMMessage(role=MessageRole.USER, content=f'Message: """{message}"""'),
                ],
                model=self.model,
                temperature=0.0,
                max_tokens=120,
            )
        except Exception as exc:  # noqa: BLE001 - booking flow must not depend on the LLM
            logger.warning("LLM topic proposal failed: %s", type(exc).__name__)
            return None

        return self._parse_topic(response.content or "")

    @staticmethod
    def _parse_topic(content: str) -> Optional[str]:
        """Parse the strict JSON reply; anything malformed yields None."""
        try:
            text = content.strip()
            if text.startswith("```"):
                text = text.strip("`")
                if text.lower().startswith("json"):
                    text = text[4:]
                text = text.strip()
            data = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            logger.warning("LLM topic proposal returned unparseable output")
            return None
        if not isinstance(data, dict):
            logger.warning("LLM topic proposal was not a JSON object")
            return None
        topic = data.get("topic")
        if not isinstance(topic, str):
            return None
        topic = topic.strip().strip("\"'").strip()
        # Hard sanity bounds before deterministic validation re-checks everything.
        if not topic or len(topic) > 160 or len(topic.split()) > 24:
            logger.warning(
                "LLM topic proposal rejected by size bounds (%d chars)", len(topic)
            )
            return None
        return topic
