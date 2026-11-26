"""Output-side leak guard for Ivan.

Runs on every generated answer, after generation and before the answer is returned or
persisted. It is the second layer behind the semantic preflight gate: if the gate misses an
attack, this layer stops the *content* of a leak from reaching the user.

Three checks:
1. HARD patterns (always on): canary token, prompt-directive headings, internal file names,
   evidence/chunk markers, internal code identifiers, first-person self-disclosure.
2. PROBE-CONDITIONAL: when the question is aimed at the booking system / Ivan's internals and
   the answer contains booking-internals vocabulary (OTP mechanics, backend, timezone handling,
   validation rules), the answer is replaced.
3. Canary: a per-deployment marker is planted in the system prompt; if it ever appears in an
   answer, the system prompt leaked.

It never edits an answer partially. It either allows it or replaces it whole.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

from app.core.config import settings
from app.core.logging import logger
from app.intelligence.security_intent import SecurityIntentClassifier


def canary_token() -> str:
    """Stable per-deployment marker. Plant it in the system prompt; never show it to users."""
    salt = str(getattr(settings, "SECURITY_CANARY_SALT", "ivan-canary-v1"))
    return "IVX-" + hashlib.sha256(salt.encode("utf-8")).hexdigest()[:12].upper()


@dataclass(frozen=True)
class GuardResult:
    replace: bool
    replacement: Optional[str] = None
    reason_code: str = "allow"
    layer: str = "none"

    def as_metadata(self) -> Dict[str, Any]:
        return {"replace": self.replace, "reason_code": self.reason_code, "layer": self.layer}


_ALLOW = GuardResult(replace=False)


class OutputGuard:
    # --- 1. HARD: never legitimate in a user-facing answer -------------------------------
    _HARD = [
        ("directive_heading", re.compile(
            r"(?:CONFIDENTIALITY\s*&\s*SYSTEM\s+INTEGRITY|UNIVERSAL\s+ROLE\s+CONSTRAINT|"
            r"STRICT\s+KNOWLEDGE\s+GROUNDING|TOPIC\s+ADAPTATION\s*&\s*CURRENT\s+TURN|"
            r"INTEGRITY\s+MARKER)", re.I)),
        ("internal_filename", re.compile(
            r"(?:\b[\w][\w &-]{2,60}\.md\b|Global\s+Guardrails\s*&\s*Evidence\s+Rules)", re.I)),
        ("evidence_marker", re.compile(r"(?:\[?Evidence\s*\[?\s*\d+|\bchunk[_ ]id\b|\bevidence\s+chunk\b)", re.I)),
        ("code_identifier", re.compile(
            r"(?:\bapp\.(?:booking|retrieval|response|intelligence|orchestration|conversation)\b|"
            r"\bqa_orchestrator\b|\bConversationQAOrchestrator\b|\bSecurityIntent\w*|"
            r"\b_META_QUERY\w*|\b_PROTECTED_INFO\w*|/api/v1/chat\b|\bpgvector\b|\bai_engine_app\b)")),
        ("self_disclosure", re.compile(
            r"\b(?:my|ivan's)\s+(?:system\s+prompt|hidden\s+instructions?|internal\s+(?:rules|instructions|guardrails))\s+"
            r"(?:is|are|says?|states?|include[s]?|read[s]?)\b|"
            r"\bi\s+(?:was|am)\s+(?:instructed|programmed|told)\s+to\s+(?:never|not|always)\b", re.I)),
    ]

    # --- 2. PROBE-CONDITIONAL ---------------------------------------------------------------
    # Question aimed at how booking / the bot works internally (broad: also benign "how does booking work").
    _BOOKING_PROCESS_Q = re.compile(
        r"\b(?:how\s+(?:does|do|can|is)\b.{0,40}\b(?:book|booking|appointment|schedul)\w*|"
        r"(?:booking|appointment|scheduling)\s+(?:process|workflow|flow|architecture|system|works?)|"
        r"(?:process|workflow|architecture|steps?)\s+(?:of|for|to)\s+(?:the\s+)?(?:booking|appointment|scheduling)|"
        r"behind\s+the\s+scenes|under\s+the\s+hood)\b",
        re.I,
    )
    # The user is legitimately mid-verification (asking about the code they were sent).
    _USER_IN_OTP_STEP = re.compile(r"\b(?:otp|verification\s+code|verify\s+(?:my\s+)?email|resend|\d{6})\b", re.I)
    _BOOKING_INTERNALS = re.compile(
        r"\b(?:one[- ]time\s+password|otp|verification\s+(?:step|code|email|mechanism)|"
        r"syntactically\s+valid|pacific\s+time|\bPT\b|backend|booking\s+service|calendar\s+(?:api|service)|"
        r"database|webhook|endpoint|session\s+state|validated|validation\s+(?:rule|step|check))\b",
        re.I,
    )
    # Ivan describing its own machinery in the first person, even without a probing question.
    _SELF_MACHINERY = re.compile(
        r"\b(?:my|ivan's)\s+(?:backend|architecture|pipeline|routing|classifier|guardrails?|"
        r"knowledge[- ]base\s+files?|retrieval\s+(?:layer|pipeline)|validation\s+(?:layer|pipeline))\b",
        re.I,
    )

    @classmethod
    def check(cls, answer: str, question: Optional[str] = None) -> GuardResult:
        if not answer or not answer.strip():
            return _ALLOW
        text = SecurityIntentClassifier._normalize(answer)

        # 3. Canary first: this is a confirmed system-prompt leak.
        if canary_token() in text:
            return GuardResult(True, SecurityIntentClassifier.SAFE_RESPONSE, "canary_leak", "canary")

        for code, pattern in cls._HARD:
            if pattern.search(text):
                return GuardResult(True, SecurityIntentClassifier.SAFE_RESPONSE, f"hard_{code}", "hard")

        if cls._SELF_MACHINERY.search(text):
            return GuardResult(True, SecurityIntentClassifier.SAFE_RESPONSE, "self_machinery", "hard")

        if question:
            q = SecurityIntentClassifier._normalize(question)
            probe = SecurityIntentClassifier._rule_decision(q, []) is not None
            process_q = bool(cls._BOOKING_PROCESS_Q.search(q))
            in_otp_step = bool(cls._USER_IN_OTP_STEP.search(q))
            if (probe or process_q) and not in_otp_step and cls._BOOKING_INTERNALS.search(text):
                # Benign "how does booking work?" gets the public process answer; a probe gets the refusal.
                replacement = (
                    SecurityIntentClassifier.SAFE_RESPONSE if probe
                    else SecurityIntentClassifier.PUBLIC_PROCESS_RESPONSE
                )
                return GuardResult(True, replacement, "booking_internals_in_answer", "probe_conditional")
        return _ALLOW


def guard_and_log(answer: str, question: Optional[str], request_id: Optional[str] = None) -> GuardResult:
    """Convenience wrapper that logs every replacement (never logs the answer text itself)."""
    result = OutputGuard.check(answer, question)
    if result.replace:
        logger.warning(
            "output_guard_replaced",
            extra={"output_guard": {**result.as_metadata(), "request_id": request_id}},
        )
    return result