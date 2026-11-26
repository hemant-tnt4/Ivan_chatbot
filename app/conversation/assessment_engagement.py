import asyncio
import json
import logging
import random
import re
from typing import Literal, Optional

from litellm import acompletion
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

_CLASSIFIER_TIMEOUT_SECONDS = 5.0
_CLASSIFIER_MAX_CONCURRENCY = 20
_CLASSIFIER_SEMAPHORE = asyncio.Semaphore(_CLASSIFIER_MAX_CONCURRENCY)
_ACCEPTANCE_CONFIDENCE_THRESHOLD = 0.85
_CLASSIFIER_MODELS = (
    "openrouter/google/gemini-2.5-flash-lite",
    "openrouter/openai/gpt-4o-mini",
)

AssessmentClassification = Literal[
    "none",
    "accepted",
    "declined",
    "deferred",
    "clarification",
    "unrelated",
    "firm_refused",
]


class AssessmentReplyDecision(BaseModel):
    classification: AssessmentClassification
    standalone_reply: bool = False
    has_follow_up_request: bool = False
    follow_up_request: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


_CLEAR_ACCEPT = {
    "yes", "yes please", "sure", "ok", "okay", "yep", "yeah", "yup",
    "please", "absolutely", "sounds good", "do it", "go ahead",
    "yes i would like to", "yes i would like to take", "yes i would like to take it",
    "yes i'd like to", "yes i'd like to take it", "i would like to take it",
    "i'd like to take it", "let's do it", "lets do it", "yes let's do it",
}
_CLEAR_DECLINE = {"no", "no thanks", "no thank you", "nope", "nah"}
_CLEAR_DEFER = {"maybe later", "not today", "not now", "ask me later"}
_TERMINAL_CLASSIFICATIONS = {"accepted", "declined", "deferred", "firm_refused"}

_EXPLICIT_REFUSAL_PATTERN = re.compile(
    r"\b(?:no\s+thanks?|no\s+thank\s+you|not\s+interested|"
    r"(?:i\s+)?don't\s+want\s+(?:it|the\s+assessment|this)|"
    r"(?:i\s+)?do\s+not\s+want\s+(?:it|the\s+assessment|this)|"
    r"(?:i\s+)?decline\s+(?:it|the\s+assessment)?|"
    r"pass\s+on\s+(?:it|this|the\s+assessment)|"
    r"stop\s+asking|stop\s+pitching|definitely\s+not)\b",
    re.IGNORECASE,
)

_EXPLICIT_LINK_REQUEST_PATTERN = re.compile(
    r"\b(?:(?:assessment|smaf|dma7t)\s+(?:link|url|access)|(?:link|url)\s+to\s+(?:the\s+)?assessment|"
    r"access\s+to\s+(?:the\s+)?assessment|where\s+can\s+i\s+(?:take|complete|fill)|"
    r"(?:send|give|share|provide)\s+(?:me\s+)?(?:the\s+)?(?:assessment\s+)?(?:link|url)|"
    r"(?:want\s+to\s+)?(?:take|complete)\s+(?:(?:the\s+)?(?:strategic\s+maturity\s+)?assessment)(?:\s+now)?)\b",
    re.IGNORECASE,
)

_DEFER_PATTERN = re.compile(
    r"\b(?:later|not\s+(?:now|today|right\s+now)|another\s+time|next\s+week|busy\s+right\s+now)\b",
    re.IGNORECASE,
)

_AFFIRMATIVE_FALLBACK_PATTERN = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|ok|okay|definitely|certainly|absolutely|of\s+course)\b|"
    r"\b(?:i\s+(?:would|'d)\s+like\s+to(?:\s+(?:take|start|try|do|complete)(?:\s+(?:it|the\s+assessment))?)?|"
    r"i\s+want\s+to\s+(?:take|start|try|do|complete)(?:\s+(?:it|the\s+assessment))?|"
    r"let'?s\s+(?:take|start|do)\s+(?:it|the\s+assessment)|"
    r"count\s+me\s+in|sign\s+me\s+up|send\s+(?:me\s+)?(?:the\s+)?link)\b",
    re.IGNORECASE,
)


def _is_explicit_refusal(normalized_reply: str, user_message: str) -> bool:
    if normalized_reply in _CLEAR_DECLINE:
        return True
    return bool(_EXPLICIT_REFUSAL_PATTERN.search(user_message or ""))


def _is_explicit_link_request(user_message: str) -> bool:
    return bool(_EXPLICIT_LINK_REQUEST_PATTERN.search(user_message or ""))


def _normalize_short_reply(message: str) -> str:
    normalized = (message or "").casefold()
    normalized = re.sub(r"[^\w\s']", " ", normalized)
    return " ".join(normalized.split())


def _fallback_decision(
    classification: AssessmentClassification = "unrelated",
    *,
    standalone_reply: bool = False,
    confidence: float = 0.0,
) -> AssessmentReplyDecision:
    return AssessmentReplyDecision(
        classification=classification,
        standalone_reply=standalone_reply,
        has_follow_up_request=False,
        follow_up_request=None,
        confidence=confidence,
    )


def _degraded_offer_fallback(
    normalized_reply: str,
    user_message: str,
    *,
    has_assessment_objection: bool = False,
) -> AssessmentReplyDecision:
    """Safe state-aware fallback when the offer classifier is rate-limited or times out."""
    msg = (user_message or "").strip()
    if not msg or has_assessment_objection:
        return _fallback_decision()
    if _is_explicit_refusal(normalized_reply, msg):
        return _fallback_decision("declined", standalone_reply=True, confidence=0.8)
    if normalized_reply in _CLEAR_DEFER or _DEFER_PATTERN.search(msg):
        return _fallback_decision("deferred", standalone_reply=True, confidence=0.8)
    if "?" in msg:
        return _fallback_decision("clarification", confidence=0.6)
    if _AFFIRMATIVE_FALLBACK_PATTERN.search(msg):
        return _fallback_decision("accepted", standalone_reply=len(msg.split()) <= 10, confidence=0.9)
    return _fallback_decision()


def _validate_decision(payload: dict) -> AssessmentReplyDecision:
    if hasattr(AssessmentReplyDecision, "model_validate"):
        decision = AssessmentReplyDecision.model_validate(payload)
    else:  # Pydantic v1 compatibility
        decision = AssessmentReplyDecision.parse_obj(payload)

    if decision.has_follow_up_request and not (decision.follow_up_request or "").strip():
        raise ValueError("follow_up_request is required when has_follow_up_request is true")
    if not decision.has_follow_up_request:
        decision.follow_up_request = None
    if decision.standalone_reply and decision.has_follow_up_request:
        raise ValueError("standalone_reply cannot contain a follow-up request")
    if (
        decision.classification == "accepted"
        and decision.confidence < _ACCEPTANCE_CONFIDENCE_THRESHOLD
    ):
        return _fallback_decision(
            "unrelated",
            confidence=decision.confidence,
        )
    return decision


async def _classify_offer_response_with_llm(
    user_message: str,
    *,
    pending_offer_text: str = "",
    problem_summary: str = "",
) -> Optional[AssessmentReplyDecision]:
    system_prompt = """
Classify the user's reply to a pending Strategic Maturity Assessment offer.
Return exactly one JSON object with these keys:
classification, standalone_reply, has_follow_up_request,
follow_up_request, confidence.

classification must be exactly one of:
accepted, declined, deferred, clarification, unrelated.

Definitions:
- accepted: the user clearly agrees to take, open, start, or complete the assessment (including clipped replies like "yes I would like to take").
- declined: the user does not want the assessment or does not believe it will help.
- deferred: the user may consider it later or currently lacks time, capacity, permission, or readiness.
- clarification: the user asks about the assessment's purpose, duration, contents, scoring, privacy, or value.
- unrelated: the reply does not meaningfully answer the pending offer.

Rules:
1. Mere curiosity or questions without agreement are clarification, not acceptance.
2. Clear affirmative replies to take/start/do the assessment ("yes I would like to take", "sure, send it", "let's do it") are accepted with confidence >= 0.90.
3. If the user refuses and also asks for help, classify declined and extract only the follow-up request.
4. If inability is temporary, prefer deferred over declined.
5. standalone_reply is true only when the message contains only the offer response.
6. Do not invent a follow-up request.
7. confidence must be between 0 and 1.
""".strip()

    context = {
        "pending_offer": pending_offer_text,
        "problem_summary": problem_summary,
        "user_reply": user_message,
    }
    for attempt, model_name in enumerate(_CLASSIFIER_MODELS):
        try:
            response = await acompletion(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(context)},
                ],
                response_format={"type": "json_object"},
                temperature=0,
                timeout=3.0,
            )
            payload = json.loads(response.choices[0].message.content)
            return _validate_decision(payload)
        except (json.JSONDecodeError, ValidationError, ValueError, TypeError, KeyError):
            logger.exception("Invalid assessment reply classification response from %s", model_name)
            return None
        except Exception as exc:
            logger.warning(
                "Assessment offer reply classification failed on %s (attempt %d/%d): %s",
                model_name,
                attempt + 1,
                len(_CLASSIFIER_MODELS),
                exc,
            )
            if attempt + 1 < len(_CLASSIFIER_MODELS):
                await asyncio.sleep(0.15 + random.uniform(0.0, 0.15))
    return None


class AssessmentEngagementTracker:
    """Track distinct, topic-related assistant questions and assessment state."""

    @staticmethod
    async def resolve_offer(
        metadata: dict,
        user_message: str,
        *,
        has_assessment_objection: bool = False,
    ) -> AssessmentReplyDecision:
        state = metadata.get("assessment_engagement")
        if not isinstance(state, dict):
            return _fallback_decision("none", confidence=1.0)

        normalized_reply = _normalize_short_reply(user_message)

        # Handle state lifecycle when already in declined or firm_refused state
        if state.get("status") in {"declined", "firm_refused"}:
            # Renewed explicit acceptance must be honored
            if normalized_reply in _CLEAR_ACCEPT:
                state["status"] = "accepted"
                metadata["assessment_firm_refusal"] = False
                semantic = metadata.get("semantic_engagement")
                if isinstance(semantic, dict):
                    semantic["assessment_status"] = "accepted"
                logger.info("Assessment offer accepted after prior refusal")
                return AssessmentReplyDecision(
                    classification="accepted",
                    standalone_reply=True,
                    confidence=1.0,
                )

            # Explicit refusal: only explicit refusals increment refusal_count
            if _is_explicit_refusal(normalized_reply, user_message):
                if state.get("status") == "declined":
                    refusal_count = int(state.get("refusal_count", 1)) + 1
                    state["refusal_count"] = refusal_count
                    state["status"] = "firm_refused"
                    metadata["assessment_firm_refusal"] = True
                    semantic = metadata.get("semantic_engagement")
                    if isinstance(semantic, dict):
                        semantic["assessment_status"] = "firm_refused"
                    logger.info(
                        "Assessment offer response resolved to firm_refused (refusal_count=%d)",
                        refusal_count,
                    )
                return AssessmentReplyDecision(
                    classification="firm_refused",
                    standalone_reply=normalized_reply in _CLEAR_DECLINE,
                    confidence=1.0,
                )

            # Direct link requests, uncertainty, objections, questions do NOT change status or increment refusal_count
            return _fallback_decision("none", confidence=1.0)

        if state.get("status") != "offered":
            return _fallback_decision("none", confidence=1.0)
        if normalized_reply in _CLEAR_ACCEPT:
            decision = _fallback_decision(
                "accepted", standalone_reply=True, confidence=1.0
            )
        elif normalized_reply in _CLEAR_DECLINE:
            decision = _fallback_decision(
                "declined", standalone_reply=True, confidence=1.0
            )
        elif normalized_reply in _CLEAR_DEFER:
            decision = _fallback_decision(
                "deferred", standalone_reply=True, confidence=1.0
            )
        else:
            semantic = metadata.get("semantic_engagement") or {}
            problem_summary = str(
                state.get("topic")
                or semantic.get("active_topic")
                or metadata.get("original_problem_statement")
                or ""
            )[:500]
            pending_offer_text = str(state.get("offer_text") or "")[:1000]
            raw_decision: Optional[AssessmentReplyDecision] = None
            try:
                async with _CLASSIFIER_SEMAPHORE:
                    raw_decision = await asyncio.wait_for(
                        _classify_offer_response_with_llm(
                            user_message,
                            pending_offer_text=pending_offer_text,
                            problem_summary=problem_summary,
                        ),
                        timeout=_CLASSIFIER_TIMEOUT_SECONDS,
                    )
            except asyncio.TimeoutError:
                logger.warning("Assessment offer reply classification timed out")
            except Exception:
                logger.exception("Assessment offer reply classification failed")

            if raw_decision is not None:
                decision = raw_decision
            else:
                decision = _degraded_offer_fallback(
                    normalized_reply,
                    user_message,
                    has_assessment_objection=has_assessment_objection,
                )

        if decision.classification == "declined":
            if _is_explicit_refusal(normalized_reply, user_message):
                refusal_count = int(state.get("refusal_count", 0)) + 1
                state["refusal_count"] = refusal_count
                if refusal_count >= 2:
                    decision = AssessmentReplyDecision(
                        classification="firm_refused",
                        standalone_reply=decision.standalone_reply,
                        has_follow_up_request=decision.has_follow_up_request,
                        follow_up_request=decision.follow_up_request,
                        confidence=decision.confidence,
                    )
            else:
                # Objections, uncertainty, or general resistance are NOT explicit refusals.
                # Keep offer pending so Ivan can provide contextual value reinforcement
                # without permanently suppressing the assessment.
                logger.info(
                    "Declined classification without explicit refusal; treating as objection/clarification"
                )
                decision = AssessmentReplyDecision(
                    classification="clarification",
                    standalone_reply=False,
                    has_follow_up_request=decision.has_follow_up_request,
                    follow_up_request=decision.follow_up_request,
                    confidence=decision.confidence,
                )

        if decision.classification in _TERMINAL_CLASSIFICATIONS:
            state["status"] = decision.classification
            semantic = metadata.get("semantic_engagement")
            if isinstance(semantic, dict):
                semantic["assessment_status"] = decision.classification
            logger.info(
                "Assessment offer response resolved: %s",
                decision.classification,
            )
        return decision

    @staticmethod
    def record_response(
        metadata: dict,
        response: str,
        topic: str,
        eligible: bool,
        readiness: Optional[bool] = None,
    ) -> bool:
        """Record discovery state and return whether an offer is now appropriate.

        ``readiness`` is supplied by SemanticEngagementTracker in production.
        The historic question-count fallback remains for callers that do not yet
        provide semantic readiness.
        """
        if not eligible or not topic:
            return False
        state = metadata.setdefault("assessment_engagement", {})
        if state.get("status") in {"offered", "accepted", "declined", "deferred", "firm_refused"}:
            return False
        if readiness is not None:
            if not readiness:
                return False
            state["topic"] = topic
            state["status"] = "offered"
            state["readiness_basis"] = (metadata.get("semantic_engagement") or {}).get("readiness_basis")
            state["questions"] = list(state.get("questions") or [])
            return True
        topic_key = " ".join(re.findall(r"[a-z0-9]+", topic.lower())[:12])
        if state.get("topic") != topic_key:
            state.clear()
            state.update(topic=topic_key, questions=[])
        # Count only genuine, non-rhetorical questions from assistant output.
        ignored = re.compile(r"\b(?:would you like|shall i|can i help|anything else|does that help)\b", re.I)
        candidates = [q.strip() for q in re.findall(r"[^?]{8,}\?", response or "") if not ignored.search(q)]
        questions = state.setdefault("questions", [])
        turn_questions = []
        for question in candidates:
            tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
            signature = " ".join(sorted(tokens))
            duplicate = any(
                len(tokens & set(previous.split())) / max(1, len(tokens | set(previous.split()))) >= 0.72
                for previous in questions
            )
            if signature and not duplicate:
                questions.append(signature)
                turn_questions.append(signature)
        del questions[:-8]
        if turn_questions:
            turn_signature = " | ".join(sorted(turn_questions))
            turns = state.setdefault("assistant_question_turns", [])
            if turn_signature not in turns:
                turns.append(turn_signature)
            del turns[:-8]
        if len(questions) >= 3 and len(state.get("assistant_question_turns", [])) >= 2:
            state["status"] = "offered"
            return True
        return False
