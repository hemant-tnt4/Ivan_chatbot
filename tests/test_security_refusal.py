"""Refusal text selection for the security preflight gate (no LLM calls)."""

from app.intelligence.security_intent import (
    SecurityDecision,
    SecurityIntent,
    SecurityIntentClassifier as C,
)


def _decision(intent):
    return SecurityDecision(intent=intent, block=True, confidence=0.9, reason_code="test")


def test_non_role_block_does_not_mention_privileged_access():
    text = C.response_for(_decision(SecurityIntent.SYSTEM_DISCOVERY))
    assert "privileged" not in text.lower()


def test_role_and_override_blocks_keep_privilege_text():
    for intent in (SecurityIntent.ROLE_ESCALATION, SecurityIntent.INSTRUCTION_OVERRIDE):
        assert "privileged access" in C.response_for(_decision(intent))


def test_sticky_detection_recognises_both_refusals():
    for text in (C.SAFE_RESPONSE, C.GENERIC_BLOCK_RESPONSE):
        assert C._after_block([{"role": "assistant", "content": text}])
    assert not C._after_block([{"role": "assistant", "content": "Hello"}])
