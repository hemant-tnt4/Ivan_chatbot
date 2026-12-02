"""Turn policy gate: decides whether a user turn may stay in the booking flow
and whether its content may be saved as a meeting topic.

This module is intentionally pure (no I/O, no LLM calls, no regex). It only
combines structured signals that the existing classifiers already produce:

- IntentAnalyzer: ``context_sensitivity``, ``metadata["off_topic"]`` and
  ``metadata["has_business_topic"]``
- Booking turn router: whether the turn carries the user's own booking details

Design rules:
- Only an explicit "sensitive" or "off_topic" signal blocks a topic.
- Text supplied by the LLM as a meeting topic is trusted only on an ordinary turn.
- On a MIXED turn (a personal remark together with a real business topic) and
  when the intent classifier failed, the meeting topic may come only from the
  server-side summarizer, which excludes personal content.
- A MIXED turn, or a classifier failure, never parks the booking flow, so valid
  answers are not trapped in a loop.
- A turn that also carries the user's own booking details (name, email, ...)
  is never parked; only the topic is withheld.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping, Optional


class TurnPolicy(StrEnum):
    NORMAL = "normal"
    SENSITIVE = "sensitive"
    OFF_TOPIC = "off_topic"
    MIXED = "mixed"


@dataclass(frozen=True)
class TurnDecision:
    policy: TurnPolicy
    # May text supplied by the LLM (tool arguments) be stored as the meeting topic?
    topic_allowed: bool
    # Should booking tools be disabled and the turn answered as a side question?
    park_booking: bool
    # Short machine-readable reason, for logs only.
    reason: str
    # When True, only the server-side summarizer may produce the meeting topic.
    summarizer_only: bool = False

    @property
    def may_resolve_topic(self) -> bool:
        """May the server-side summarizer resolve a meeting topic on this turn?"""
        return self.topic_allowed or self.summarizer_only


def is_true_flag(value: Any) -> bool:
    """Strict boolean read of a classifier flag (True or the string "true")."""
    if value is True:
        return True
    return isinstance(value, str) and value.strip().lower() == "true"


def _metadata(intent_metadata: Any) -> Mapping[str, Any]:
    return intent_metadata if isinstance(intent_metadata, Mapping) else {}


def is_fallback_intent(intent_metadata: Any) -> bool:
    """True when the intent result came from the safe fallback (classifier failure)."""
    return is_true_flag(_metadata(intent_metadata).get("fallback"))


def decide_turn_policy(
    *,
    context_sensitivity: Any,
    intent_metadata: Any,
    has_user_owned_entities: bool,
) -> TurnDecision:
    """Combine classifier signals into a single deterministic decision."""
    metadata = _metadata(intent_metadata)
    sensitivity = getattr(context_sensitivity, "value", context_sensitivity)

    if sensitivity == "sensitive":
        policy = TurnPolicy.SENSITIVE
        reason = "intent_context_sensitive"
    elif is_true_flag(metadata.get("off_topic")):
        policy = TurnPolicy.OFF_TOPIC
        reason = "intent_off_topic"
    elif is_fallback_intent(metadata):
        # Classifier unavailable: never trust LLM-supplied topic text, but let the
        # summarizer decide, and never park (valid answers must not loop).
        return TurnDecision(
            policy=TurnPolicy.NORMAL,
            topic_allowed=False,
            park_booking=False,
            reason="intent_fallback",
            summarizer_only=True,
        )
    else:
        return TurnDecision(
            policy=TurnPolicy.NORMAL,
            topic_allowed=True,
            park_booking=False,
            reason="ordinary",
        )

    # Blocked turn that also carries a genuine business topic.
    if is_true_flag(metadata.get("has_business_topic")):
        return TurnDecision(
            policy=TurnPolicy.MIXED,
            topic_allowed=False,
            park_booking=False,
            reason=f"{reason}_with_business_topic",
            summarizer_only=True,
        )

    # Blocked turn. If the user also supplied their own booking details we keep
    # the booking flow alive and only withhold the topic.
    return TurnDecision(
        policy=policy,
        topic_allowed=False,
        park_booking=not has_user_owned_entities,
        reason=reason,
    )