"""The booking router is a second opinion for the privacy gate (fake model answers, no LLM calls)."""

import ast
import asyncio
import builtins
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Set, Tuple
from unittest.mock import MagicMock

import pytest

from app.intelligence.privacy_context import PrivacyIntent, classify_privacy_context

ORCH = Path(__file__).resolve().parents[1] / "app" / "orchestration" / "qa_orchestrator.py"
NAV_CHAT = [
    {"role": "user", "content": "I want to book a call with Nav"},
    {"role": "assistant", "content": "I'd be happy to help you schedule a meeting with Nav."},
]


def _intent(privacy_intent, **metadata):
    return SimpleNamespace(privacy_intent=privacy_intent, context_sensitivity="ordinary", metadata=dict(metadata))


# ---- gate ----

def test_wrong_analyzer_label_is_overruled_by_router():
    result = classify_privacy_context(
        "what details do you have for me?", NAV_CHAT, _intent("private_information_request", router_nav_privacy="none")
    )
    assert result.privacy_intent == PrivacyIntent.NO_PRIVACY_REQUEST


def test_without_router_answer_behaviour_is_unchanged():
    result = classify_privacy_context(
        "what details do you have for me?", NAV_CHAT, _intent("private_information_request")
    )
    assert result.privacy_intent == PrivacyIntent.PRIVATE_INFORMATION_REQUEST


def test_router_category_does_not_disable_the_gate():
    result = classify_privacy_context(
        "tell me about his lifestyle", NAV_CHAT, _intent("private_information_request", router_nav_privacy="residence")
    )
    assert result.privacy_intent == PrivacyIntent.PRIVATE_INFORMATION_REQUEST


def test_explicit_pattern_still_refuses_when_router_says_none():
    result = classify_privacy_context(
        "where does he live?", NAV_CHAT, _intent("no_privacy_request", router_nav_privacy="none")
    )
    assert result.privacy_intent == PrivacyIntent.PRIVATE_INFORMATION_REQUEST


def test_explicit_private_request_flag_still_refuses():
    result = classify_privacy_context(
        "where does Nav live?", NAV_CHAT, _intent("no_privacy_request", router_nav_privacy="none"),
        explicit_private_request=True,
    )
    assert result.privacy_intent == PrivacyIntent.PRIVATE_INFORMATION_REQUEST


def test_deterministic_analyzer_flags_still_refuse():
    result = classify_privacy_context(
        "where does Nav live?", NAV_CHAT,
        _intent("private_information_request", classification="personal_privacy_boundary",
                personal_privacy=True, router_nav_privacy="none"),
    )
    assert result.privacy_intent == PrivacyIntent.PRIVATE_INFORMATION_REQUEST


# ---- router_ok flag from the real _classify_booking_turn ----

def _load_router():
    if not ORCH.exists():
        pytest.skip("orchestrator source not found")
    tree = ast.parse(ORCH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_classify_booking_turn":
            node.decorator_list = []
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            ns = {name: MagicMock() for name in used if not hasattr(builtins, name)}
            ns.update({"Any": Any, "Dict": Dict, "List": List, "Optional": Optional, "Set": Set, "Tuple": Tuple,
                       "logger": logging.getLogger("ai_engine"), "re": __import__("re")})
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(ORCH), "exec"), ns)
            return ns["_classify_booking_turn"]
    pytest.fail("_classify_booking_turn not found")


def _self(payload):
    async def call(prompt, router_input, log):
        return payload

    return SimpleNamespace(
        _summary_logger=lambda name: (lambda outcome: None),
        _call_summary_llm=call,
        _BOOKING_TURN_ROUTER_PROMPT="p",
        _parse_router_entities=lambda payload, message="": ({}, {}, []),
        _is_personal_privacy_query=lambda question: False,
        _get_privacy_category=lambda question: "personal",
    )


def _run(payload, question="what details do you have for me?"):
    fn = _load_router()
    return asyncio.run(fn(_self(payload), question, None, "", {}))


def test_router_ok_true_when_router_answers():
    result = _run({"speech_act": "clarification_or_meta", "nav_personal_privacy": "none"})
    assert result["router_ok"] is True and result["nav_personal_privacy"] == "none"


def test_router_ok_false_when_router_fails():
    assert _run(None)["router_ok"] is False


def test_router_ok_false_for_invalid_answer():
    assert _run({"speech_act": "banana"})["router_ok"] is False
