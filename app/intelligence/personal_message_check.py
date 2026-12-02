"""Focused personal-message check for booking turns.

The intent analyzer decides ``context_sensitivity`` for every message, but it does so inside a very long prompt
and can miss it when a personal message is phrased as a meeting purpose ("I want to discuss my health condition
with Nav"). This module is a second, small and separate decision with one narrow question:

    Is this message only personal, personal plus a real business topic, or ordinary business?

It runs only on booking turns. The answer is merged into the signals that ``turn_policy.decide_turn_policy``
already reads, so the existing rules (never save a personal message as the meeting topic, pause the booking and
answer with care) apply unchanged.

* The LLM never writes text. It returns one word that pydantic validates.
* Any failure (disabled, timeout, provider error, invalid answer) returns ``None`` and the caller keeps the
  current behaviour, so a booking is never blocked by this check.

Switches (process environment first, then app settings, then the default):

* ``IVAN_PERSONAL_CHECK``: ``1`` (default) or ``0`` / ``off`` / ``false`` to disable.
* ``IVAN_PERSONAL_CHECK_MODEL``: model for the check (default: Gemini 2.5 Flash via OpenRouter).
* ``IVAN_PERSONAL_CHECK_TIMEOUT``: seconds to wait (default 3.0).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Awaitable, Callable, Dict, Literal, Mapping, Optional, Tuple

from pydantic import BaseModel, ConfigDict, ValidationError

from app.intelligence.reply_format_advisor import _provider_kwargs, _setting

logger = logging.getLogger("ai_engine")

DEFAULT_MODEL = "openrouter/google/gemini-2.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 3.0
MAX_MESSAGE_CHARS = 600
MAX_ASSISTANT_CHARS = 300
_OFF_VALUES = frozenset({"0", "off", "false", "no"})

PERSONAL_ONLY = "personal_only"
MIXED = "mixed"
BUSINESS = "business"

# Signature of the LLM call: (system_prompt, user_payload_json) -> raw JSON text. Injected in tests.
LLMCall = Callable[[str, str], Awaitable[str]]

_LLM_SEMAPHORE = asyncio.Semaphore(8)

SYSTEM_PROMPT = """You check one message that a user sent to a business assistant which books meetings with a consultant.
You receive the user's message and, for context, the assistant's previous message. Classify the user's message.

- personal_only: the message is about the user's own or a close person's health, mental health, grief, abuse, a crisis, family or another private personal matter, with no real business topic. This stays true even when the user says they want to discuss it with the consultant.
- mixed: the message has such a personal part AND also a genuine business, AI, technology or strategy topic or problem.
- business: everything else, for example a business or AI topic, a question about the consultant or the company, booking details (name, email, company, phone), or a short answer such as yes, no or ok.

Return only JSON, nothing else: {"kind": "personal_only" or "mixed" or "business"}"""


class _CheckModel(BaseModel):
    """Strict validation of the check's JSON answer."""

    model_config = ConfigDict(extra="ignore")

    kind: Literal["personal_only", "mixed", "business"]


def is_enabled() -> bool:
    return str(_setting("IVAN_PERSONAL_CHECK", "1")).strip().lower() not in _OFF_VALUES


def _timeout_seconds() -> float:
    try:
        value = float(_setting("IVAN_PERSONAL_CHECK_TIMEOUT", DEFAULT_TIMEOUT_SECONDS))
        return value if value > 0 else DEFAULT_TIMEOUT_SECONDS
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_SECONDS


async def _default_llm_call(system_prompt: str, user_payload: str) -> str:
    from litellm import completion  # same client the rest of the service uses

    model = str(_setting("IVAN_PERSONAL_CHECK_MODEL", DEFAULT_MODEL))
    async with _LLM_SEMAPHORE:
        response = await asyncio.to_thread(
            completion,
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=30,
            timeout=_timeout_seconds(),
            **_provider_kwargs(model),
        )
    return response.choices[0].message.content


def _build_payload(message: str, last_assistant_message: str) -> str:
    return json.dumps(
        {
            "assistant_previous_message": (last_assistant_message or "")[:MAX_ASSISTANT_CHARS],
            "user_message": (message or "")[:MAX_MESSAGE_CHARS],
        },
        ensure_ascii=False,
    )


def _parse_kind(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    try:
        return _CheckModel(**json.loads(raw)).kind
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        return None


async def classify_personal_message(
    message: str,
    *,
    last_assistant_message: str = "",
    llm_call: Optional[LLMCall] = None,
    timeout_seconds: Optional[float] = None,
) -> Optional[str]:
    """Returns "personal_only", "mixed" or "business". Returns None on any failure (caller keeps current behaviour)."""
    if not (message or "").strip() or not is_enabled():
        return None
    timeout = timeout_seconds if timeout_seconds is not None else _timeout_seconds()
    call = llm_call or _default_llm_call
    try:
        raw = await asyncio.wait_for(
            call(SYSTEM_PROMPT, _build_payload(message, last_assistant_message)), timeout=timeout + 1.0
        )
    except asyncio.TimeoutError:
        logger.warning("personal_message_check: timed out, keeping current behaviour")
        return None
    except Exception:
        logger.exception("personal_message_check: call failed, keeping current behaviour")
        return None
    kind = _parse_kind(raw)
    if kind is None:
        logger.warning("personal_message_check: invalid answer, keeping current behaviour")
        return None
    logger.info("personal_message_check: kind=%s", kind)
    return kind


def merge_into_policy_signals(
    kind: Optional[str],
    context_sensitivity: Any,
    intent_metadata: Any,
) -> Tuple[Any, Dict[str, Any]]:
    """Merge the check's answer into the signals read by ``decide_turn_policy``.

    * personal_only: sensitive, and no business topic (the booking is paused and no topic is saved).
    * mixed: sensitive with a business topic (only the server-side summarizer may produce the topic).
    * business or None: unchanged. The check never downgrades a "sensitive" decision of the intent analyzer.
    """
    metadata: Dict[str, Any] = dict(intent_metadata) if isinstance(intent_metadata, Mapping) else {}
    if kind == PERSONAL_ONLY:
        metadata["has_business_topic"] = False
        return "sensitive", metadata
    if kind == MIXED:
        metadata["has_business_topic"] = True
        return "sensitive", metadata
    return context_sensitivity, metadata
