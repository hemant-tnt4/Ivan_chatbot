"""Unit tests for the turn policy gate. The classifier outputs are mocked
(structured signals only); live LLM behaviour must be checked separately."""

import pytest

from app.intelligence.turn_policy import TurnPolicy, decide_turn_policy

CASES = [
    # (name, context_sensitivity, metadata, has_entities, policy, topic_allowed, park)
    ("business problem", "ordinary", {}, False, TurnPolicy.NORMAL, True, False),
    ("podcast guest appearance", "ordinary", {}, False, TurnPolicy.NORMAL, True, False),
    ("speaking engagement", "ordinary", {}, False, TurnPolicy.NORMAL, True, False),
    ("uncertain does not block", "uncertain", {}, False, TurnPolicy.NORMAL, True, False),
    ("own health issue", "sensitive", {}, False, TurnPolicy.SENSITIVE, False, True),
    ("mental health", "sensitive", {"off_topic": True}, False, TurnPolicy.SENSITIVE, False, True),
    ("harmless random topic", "ordinary", {"off_topic": True}, False, TurnPolicy.OFF_TOPIC, False, True),
    ("joke request", "ordinary", {"off_topic": True, "joke_requested": True}, False, TurnPolicy.OFF_TOPIC, False, True),
    ("sensitive plus own email keeps flow", "sensitive", {}, True, TurnPolicy.SENSITIVE, False, False),
    ("off topic plus own name keeps flow", "ordinary", {"off_topic": True}, True, TurnPolicy.OFF_TOPIC, False, False),
    ("classifier fallback: no LLM topic, no park", "uncertain", {"fallback": True}, False, TurnPolicy.NORMAL, False, False),
    ("missing metadata", None, None, False, TurnPolicy.NORMAL, True, False),
    ("mixed health plus business topic", "sensitive", {"has_business_topic": True}, False, TurnPolicy.MIXED, False, False),
    ("mixed off topic plus business topic", "ordinary", {"off_topic": True, "has_business_topic": True}, False, TurnPolicy.MIXED, False, False),
]


@pytest.mark.parametrize("name,sens,meta,ents,policy,topic,park", CASES, ids=[c[0] for c in CASES])
def test_decide_turn_policy(name, sens, meta, ents, policy, topic, park):
    d = decide_turn_policy(
        context_sensitivity=sens, intent_metadata=meta, has_user_owned_entities=ents
    )
    assert d.policy == policy
    assert d.topic_allowed is topic
    assert d.park_booking is park


def test_sensitive_wins_over_fallback():
    d = decide_turn_policy(
        context_sensitivity="sensitive",
        intent_metadata={"fallback": True},
        has_user_owned_entities=False,
    )
    assert d.policy == TurnPolicy.SENSITIVE and d.park_booking


def test_mixed_turn_may_resolve_topic_server_side_only():
    d = decide_turn_policy(
        context_sensitivity="sensitive",
        intent_metadata={"has_business_topic": True},
        has_user_owned_entities=False,
    )
    assert d.policy == TurnPolicy.MIXED
    assert d.topic_allowed is False  # LLM supplied text is never trusted
    assert d.may_resolve_topic is True  # the summarizer result may be used


def test_blocked_turn_cannot_resolve_topic():
    d = decide_turn_policy(
        context_sensitivity="sensitive", intent_metadata={}, has_user_owned_entities=False
    )
    assert d.may_resolve_topic is False


def test_business_topic_flag_is_ignored_on_ordinary_turns():
    d = decide_turn_policy(
        context_sensitivity="ordinary",
        intent_metadata={"has_business_topic": True},
        has_user_owned_entities=False,
    )
    assert d.policy == TurnPolicy.NORMAL and d.topic_allowed


def test_classifier_fallback_uses_summarizer_only():
    d = decide_turn_policy(
        context_sensitivity="uncertain",
        intent_metadata={"fallback": True},
        has_user_owned_entities=False,
    )
    assert d.topic_allowed is False
    assert d.may_resolve_topic is True
    assert d.park_booking is False


def test_non_boolean_flags_and_non_dict_metadata_do_not_block():
    class Weird:
        def get(self, *_a, **_k):
            return object()

    for meta in ({"off_topic": "no"}, {"off_topic": object()}, Weird(), "text", 5):
        d = decide_turn_policy(
            context_sensitivity="ordinary", intent_metadata=meta, has_user_owned_entities=False
        )
        assert d.policy == TurnPolicy.NORMAL and d.topic_allowed


def test_string_true_flag_and_enum_sensitivity_are_understood():
    from enum import Enum

    class Sens(str, Enum):
        SENSITIVE = "sensitive"

    d = decide_turn_policy(
        context_sensitivity=Sens.SENSITIVE, intent_metadata={}, has_user_owned_entities=False
    )
    assert d.policy == TurnPolicy.SENSITIVE
    d2 = decide_turn_policy(
        context_sensitivity="ordinary", intent_metadata={"off_topic": "true"}, has_user_owned_entities=False
    )
    assert d2.policy == TurnPolicy.OFF_TOPIC
