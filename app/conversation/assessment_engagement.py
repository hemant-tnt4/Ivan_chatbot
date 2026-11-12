import asyncio
import json
import logging
import re
from typing import Optional
from litellm import completion

logger = logging.getLogger(__name__)

_DECLINE_RESPONSE = re.compile(
    r"^\s*(?:no(?:\s+(?:thanks|thank\s+you))?|nope|nah|skip|"
    r"not\s+(?:now|right\s+now|interested)|never\s+mind|"
    r"i\s+decline|i\s+don't\s+want\s+(?:to\s+)?(?:do\s+)?that|"
    r"i\s+do\s+not\s+want\s+(?:to\s+)?(?:do\s+)?that|"
    r"i\s+(?:don't|do\s+not)\s+want\s+(?:to\s+)?"
    r"(?:take|complete|fill\s+out|do)\s+(?:the\s+)?(?:assessment|smaf)|"
    r"i\s+decline\s+(?:the\s+)?(?:assessment|smaf))\b",
    re.IGNORECASE,
)
_DEFERRED_RESPONSE = re.compile(
    r"^\s*(?:maybe\s+later|not\s+today|another\s+time|some\s+other\s+time|"
    r"ask\s+me\s+later|not\s+ready|i(?:'m|\s+am)\s+busy)\b",
    re.IGNORECASE,
)
_AFFIRMATIVE_RESPONSES = {
    "yes", "yes please", "sure", "ok", "okay", "yep", "yeah", "yup",
    "please", "absolutely", "sounds good", "do it", "go ahead",
}
_OFFER_CLASSIFICATIONS = {"accepted", "declined", "deferred", "clarification", "unrelated"}

def _normalize_short_reply(message: str) -> str:
    """Normalize punctuation and whitespace for deterministic short replies."""
    normalized = (message or "").casefold()
    normalized = re.sub(r"[^\w\s']", " ", normalized)
    return " ".join(normalized.split())


def _classify_offer_response_with_llm(user_message: str) -> str:
    system_prompt = '''Classify the user's reply to a pending Strategic Maturity Assessment offer.
Return exactly one JSON object with classification set to one of:
"accepted", "declined", "deferred", "clarification", or "unrelated".
Use "accepted" only when the user clearly agrees to take or receive the assessment.
Use "declined" for a refusal, "deferred" for postponement, "clarification" for a
question without agreement, and "unrelated" when the reply does not address the offer.
Do not infer acceptance from interest, readiness, hesitation, or a question.'''
    
    try:
        model_name = "openrouter/google/gemini-2.5-flash-lite"
        response = completion(
            model=model_name, 
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            response_format={"type": "json_object"}
        )
        parsed = json.loads(response.choices[0].message.content)
        classification = str(parsed.get("classification", "unrelated")).strip().lower()
        return classification if classification in _OFFER_CLASSIFICATIONS else "unrelated"
    except Exception:
        logger.exception("Assessment offer reply classification failed")
        return "unrelated"


class AssessmentEngagementTracker:
    """Track distinct, topic-related assistant questions and consent state."""

    @staticmethod
    async def resolve_offer(
        metadata: dict,
        user_message: str,
        *,
        has_assessment_objection: bool = False,
    ) -> str:
        state = metadata.get("assessment_engagement")
        if not isinstance(state, dict) or state.get("status") != "offered":
            return "none"

        clean_msg = " ".join((user_message or "").strip().casefold().split())
        normalized_reply = _normalize_short_reply(user_message)

        if has_assessment_objection or _DECLINE_RESPONSE.search(clean_msg):
            classification = "declined"
        elif _DEFERRED_RESPONSE.search(clean_msg):
            classification = "deferred"
        elif normalized_reply in _AFFIRMATIVE_RESPONSES:
            classification = "accepted"
        else:
            classification = await asyncio.to_thread(
                _classify_offer_response_with_llm, user_message
            )

        if classification in ["accepted", "declined", "deferred"]:
            state["status"] = classification
            semantic = metadata.get("semantic_engagement")
            if isinstance(semantic, dict):
                semantic["assessment_status"] = classification
            logger.debug("Assessment offer reply classified as %s", classification)
        return classification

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
        if state.get("status") in {"offered", "accepted", "declined", "deferred"}:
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
