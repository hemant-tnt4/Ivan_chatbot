"""LLM format advisor: the intelligent half of the reply format layer.

The advisor reads the user's message and the assistant's reply (split into numbered items) and decides:

* ``use_bullets``: does this reply read better as bullet points, or as plain sentences
  (greeting, acknowledgement, one short question, empathy, refusal ...)?
* ``main_point``: which single item carries the most important fact, to be shown in bold.

The LLM never rewrites text. It returns a tiny JSON decision that pydantic validates, and
``reply_format`` applies it by adding markers only. Whatever goes wrong (timeout, provider error, invalid
JSON, out-of-range item number) the layer falls back to the rule-based formatter, so a reply is never
delayed beyond the timeout and never broken.

Environment switches
--------------------
Each value is read from the process environment first, then from app settings (``.env`` through pydantic).

* ``IVAN_REPLY_FORMAT``: ``1`` (default, LLM advisor + rule fallback), ``code`` (rules only), ``0`` (off).
* ``IVAN_REPLY_FORMAT_MODEL``: model used by the advisor (default: Gemini 2.5 Flash Lite via OpenRouter).
* ``IVAN_REPLY_FORMAT_TIMEOUT``: seconds to wait for the advisor (default 2.5).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Awaitable, Callable, List, Optional

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, ValidationError

from app.intelligence.reply_format import (
    FormatAdvice,
    candidate_items,
    format_reply,
    get_mode,
    has_structure_or_bold,
)

logger = logging.getLogger("ai_engine")

DEFAULT_MODEL = "openrouter/google/gemini-2.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 2.5
MAX_REPLY_CHARS = 4000
MAX_ITEMS = 30
MIN_ITEMS = 2
MIN_ITEMS_CHARS = 60
MAX_USER_MESSAGE_CHARS = 500

# Signature of the LLM call: (system_prompt, user_payload_json) -> raw JSON text. Injected in tests.
LLMCall = Callable[[str, str], Awaitable[str]]

_LLM_SEMAPHORE = asyncio.Semaphore(8)

ADVISOR_SYSTEM_PROMPT = """You are the formatting editor of a chat assistant. You never rewrite text.
You receive the user's message and the assistant's reply split into numbered items. Decide how the reply should be shown.

1. use_bullets
   - true ONLY when the reply is a list of separate, parallel points that a reader would scan one by one: several options, steps, facts, examples, episodes, benefits or risks, where each item stands on its own.
   - false when the sentences build on each other, even if the reply is long: an explanation, a description, advice or reasoning that reads as connected paragraphs.
   - false when plain sentences read better: a greeting, a thanks or acknowledgement, a short confirmation, a single question that asks for a missing detail (name, email, time, topic), a short apology or refusal, a warm or empathetic message, or one idea that merely spans a few sentences.
   - When unsure, choose false. Plain sentences are the safe default.
2. main_point
   - The number of the single item that carries the most important fact, or the direct answer to the user's message.
   - Never choose an item that is only a link or only a question.
   - Use null when use_bullets is false.

Return only JSON, nothing else: {"use_bullets": true or false, "main_point": number or null}"""


class _AdviceModel(BaseModel):
    """Strict validation of the advisor's JSON answer."""

    model_config = ConfigDict(extra="ignore")

    use_bullets: StrictBool
    main_point: Optional[StrictInt] = None


def _setting(name: str, default):
    """Read a setting: process environment first, then app settings (.env through pydantic), then the default."""
    value = os.getenv(name)
    if value is not None and value.strip():
        return value.strip()
    try:
        from app.core.config import settings  # imported lazily: the advisor must work without app settings

        configured = getattr(settings, name, None)
        return default if configured is None or str(configured).strip() == "" else configured
    except Exception:
        return default


def _timeout_seconds() -> float:
    try:
        value = float(_setting("IVAN_REPLY_FORMAT_TIMEOUT", DEFAULT_TIMEOUT_SECONDS))
        return value if value > 0 else DEFAULT_TIMEOUT_SECONDS
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_SECONDS


def _provider_kwargs(model: str) -> dict:
    """OpenRouter credentials from app settings, so the call does not depend on the key being in os.environ."""
    kwargs: dict = {}
    if not str(model).startswith("openrouter/"):
        return kwargs
    try:
        from app.core.config import settings

        key = settings.OPENROUTER_API_KEY.get_secret_value()
        if key:
            kwargs["api_key"] = key
        base_url = getattr(settings, "OPENROUTER_BASE_URL", None)
        if base_url:
            kwargs["api_base"] = base_url
    except Exception:
        pass
    return kwargs


async def _default_llm_call(system_prompt: str, user_payload: str) -> str:
    from litellm import completion  # same client the rest of the service uses

    model = str(_setting("IVAN_REPLY_FORMAT_MODEL", DEFAULT_MODEL))
    timeout = _timeout_seconds()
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
            max_tokens=60,
            timeout=timeout,
            **_provider_kwargs(model),
        )
    return response.choices[0].message.content


def _build_payload(user_message: str, items: List[str]) -> str:
    return json.dumps(
        {
            "user_message": (user_message or "")[:MAX_USER_MESSAGE_CHARS],
            "reply_items": [{"n": number, "text": text} for number, text in enumerate(items, start=1)],
        },
        ensure_ascii=False,
    )


def _parse_advice(raw: str, item_count: int) -> Optional[FormatAdvice]:
    """Validate the advisor's answer. Returns None when it is unusable."""
    try:
        parsed = _AdviceModel(**json.loads(raw))
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        return None
    main_point = parsed.main_point
    if main_point is not None and not 1 <= main_point <= item_count:
        main_point = None  # out of range: keep the bullets decision, let the rules choose the bold point
    return FormatAdvice(use_bullets=parsed.use_bullets, main_point=main_point if parsed.use_bullets else None)


async def advise(
    user_message: str,
    items: List[str],
    *,
    llm_call: Optional[LLMCall] = None,
    timeout_seconds: Optional[float] = None,
) -> Optional[FormatAdvice]:
    """Ask the LLM for a formatting decision. Returns None on any failure (the caller then uses the rules)."""
    timeout = timeout_seconds if timeout_seconds is not None else _timeout_seconds()
    call = llm_call or _default_llm_call
    try:
        raw = await asyncio.wait_for(call(ADVISOR_SYSTEM_PROMPT, _build_payload(user_message, items)), timeout=timeout + 1.0)
    except asyncio.TimeoutError:
        logger.warning("reply_format_advice: timed out, using rules")
        return None
    except Exception:
        logger.exception("reply_format_advice: call failed, using rules")
        return None
    advice = _parse_advice(raw, len(items)) if isinstance(raw, str) else None
    if advice is None:
        logger.warning("reply_format_advice: invalid answer, using rules")
        return None
    logger.info(
        "reply_format_advice: use_bullets=%s main_point=%s items=%d", advice.use_bullets, advice.main_point, len(items)
    )
    return advice


async def format_reply_smart(
    text: str,
    *,
    user_message: str = "",
    skip: bool = False,
    llm_call: Optional[LLMCall] = None,
    timeout_seconds: Optional[float] = None,
) -> str:
    """Return the reply in the house format. Never raises and never changes any words."""
    try:
        mode = get_mode()
        if skip or mode == "off" or not isinstance(text, str) or not text.strip():
            return text
        if mode == "code" or has_structure_or_bold(text):
            return format_reply(text)

        items = candidate_items(text)
        worth_asking = (
            len(items) >= MIN_ITEMS
            and len(items) <= MAX_ITEMS
            and len(text) <= MAX_REPLY_CHARS
            and sum(len(item) for item in items) >= MIN_ITEMS_CHARS
        )
        advice = await advise(user_message, items, llm_call=llm_call, timeout_seconds=timeout_seconds) if worth_asking else None
        return format_reply(text, advice=advice)
    except Exception:  # the format layer must never break a reply
        logger.exception("reply_format_smart failed: original reply kept")
        return text
