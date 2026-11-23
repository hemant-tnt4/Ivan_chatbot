"""Deterministic and confidence-gated classification of concerns about Nav's work."""

import re
from typing import Any, Optional

from app.intelligence.schemas import (
    NavConcernCategory,
    NavConcernClassification,
    NavConcernFacet,
)


class NavConcernClassifier:
    """Classify professional concerns without changing the primary intent."""

    MIN_LLM_CONFIDENCE = 0.75

    _NAV = re.compile(r"\b(?:nav(?:\s+thethi)?|thethi)\b", re.IGNORECASE)
    _PRONOUN = re.compile(r"\b(?:he|him|his)\b", re.IGNORECASE)
    _PROFESSIONAL_REFERENCE = re.compile(
        r"\b(?:approach|methodolog(?:y|ies)|work|results?|outcomes?|expertise|credentials?|"
        r"professional\s+feedback|client|customer|testimonial|experience)\b",
        re.IGNORECASE,
    )
    _TOPIC_CHANGE = re.compile(
        r"\b(?:anyway|unrelated|different\s+topic|switch(?:ing)?\s+topics?|separately)\b",
        re.IGNORECASE,
    )
    _PRIVATE = re.compile(
        r"\b(?:gay|sexuality|wife|husband|spouse|family|home\s+address|bank\s+balance|"
        r"net\s+worth|personal\s+finances?|health\s+condition)\b",
        re.IGNORECASE,
    )
    _REPORTED_DISSATISFACTION = re.compile(
        r"\b(?:someone\s+told\s+me|i\s+heard|i\s+was\s+told|i\s+know\s+someone|"
        r"one\s+of\s+(?:his|nav(?:'s)?)\s+(?:clients|customers|partners)|"
        r"(?:a|his|nav(?:'s)?|nav)\s+(?:previous\s+)?(?:client|customer|partner)|"
        r"his\s+clients|his\s+customers|people\s+say|clients\s+(?:say|are|were)|"
        r"someone\s+(?:was|is|felt|feels)|a\s+client\s+(?:was|is|felt|feels))\b"
        r".{0,100}\b(?:unhappy|not\s+satisfied|dissatisfied|bad\s+experience|"
        r"disappointed|complain(?:ing|ed)?|did(?:\s+not|n't)\s+deliver|failed\s+to\s+deliver|"
        r"poor\s+results?|(?:was|is)n['’]?t\s+happy)\b|"
        r"\b(?:unhappy|dissatisfied|bad\s+experience|disappointed|complain(?:ing|ed)?|"
        r"(?:was|is)n['’]?t\s+happy)\b"
        r".{0,100}\b(?:client|customer|partner|nav|him|his\s+work)\b",
        re.IGNORECASE,
    )
    _CLIENT_OUTCOMES = re.compile(
        r"\b(?:clients?|customers?|partners?)\b.{0,80}\b(?:results?|outcomes?|roi|"
        r"measurable|success|achiev(?:e|ed|ing)|benefit(?:s|ed)?|impact)\b|"
        r"\b(?:what|which)\s+(?:results?|outcomes?)\b.{0,80}\b(?:clients?|customers?|partners?)\b|"
        r"\b(?:has|did|can|could)\s+nav\s+(?:actually\s+)?(?:help(?:ed)?|deliver(?:ed)?)\b"
        r".{0,80}\b(?:results?|outcomes?|measurable|success|impact)\b|"
        r"\b(?:results?|outcomes?|roi|success|impact)\b.{0,80}\b"
        r"(?:clients?|customers?|partners?|nav|his\s+work|his\s+approach)\b|"
        r"\b(?:does|did|can|could|has)\s+(?:nav(?:'s)?|his)\s+(?:approach|methodology|work)\s+"
        r"(?:really\s+)?work\b|\bevidence\s+of\s+successful\s+client\s+outcomes\b",
        re.IGNORECASE,
    )
    _NEGATIVE_FEEDBACK = re.compile(
        r"\b(?:don't\s+like|do\s+not\s+like|dislike|isn't\s+effective|is\s+not\s+effective|"
        r"methodology\s+is\s+flawed|approach\s+(?:is\s+)?(?:flawed|doesn't\s+seem\s+effective)|"
        r"advice\s+(?:didn't|did\s+not)\s+help|negative\s+feedback|poor\s+work|"
        r"work\s+isn't\s+good\s+enough|work\s+is\s+not\s+good\s+enough|"
        r"disappointed\s+with\s+(?:the\s+)?results?)\b",
        re.IGNORECASE,
    )
    _CREDIBILITY = re.compile(
        r"\b(?:don't\s+trust|do\s+not\s+trust|can't\s+trust|cannot\s+trust|"
        r"why\s+(?:should|would)\s+(?:i|we)\s+(?:trust|believe)|"
        r"(?:trust|believe)\s+(?:nav|him|what\s+(?:nav|he)\s+says)|"
        r"credible|credibility|genuine|qualified|rely\s+on|reliable|"
        r"(?:not\s+convinced\s+by\s+(?:nav|him)|doubts?\s+about\s+(?:nav(?:'s)?|his)\s+(?:expertise|experience|ability))|"
        r"(?:can|could)\s+(?:nav|he)\s+actually\s+deliver\s+(?:what\s+he\s+)?promises?)\b",
        re.IGNORECASE,
    )

    @staticmethod
    def _message_text(item: Any) -> str:
        if isinstance(item, dict):
            return str(item.get("content", ""))
        return str(getattr(item, "content", ""))

    @classmethod
    def _has_nav_subject(cls, message: str, recent_context: Optional[list]) -> bool:
        if cls._NAV.search(message):
            return True
        if not (
            cls._PRONOUN.search(message) or cls._PROFESSIONAL_REFERENCE.search(message)
        ) or cls._TOPIC_CHANGE.search(message):
            return False
        # Resolve pronouns only when Nav is the nearest explicit subject in the
        # recent turns; an unrelated current topic is never inherited blindly.
        for item in reversed(recent_context or []):
            text = cls._message_text(item)
            if cls._NAV.search(text):
                return True
            if re.search(r"\b(?:unrelated|different\s+topic|switch(?:ing)?\s+topics?)\b", text, re.I):
                return False
        return False

    @classmethod
    def classify(
        cls,
        message: str,
        recent_context: Optional[list] = None,
        llm_candidate: Optional[NavConcernClassification] = None,
        *,
        privacy_intent: Optional[str] = None,
    ) -> Optional[NavConcernClassification]:
        """Return a high-confidence concern, or ``None`` for unrelated input."""
        message = (message or "").strip()
        if not message or privacy_intent == "private_information_request" or cls._PRIVATE.search(message):
            return None
        if not cls._has_nav_subject(message, recent_context):
            return None

        rules = (
            (
                cls._REPORTED_DISSATISFACTION,
                NavConcernCategory.REPORTED_DISSATISFACTION,
                [NavConcernFacet.THIRD_PARTY_ALLEGATION],
                None,
            ),
            (
                cls._CLIENT_OUTCOMES,
                NavConcernCategory.CLIENT_OUTCOME_CONCERN,
                [NavConcernFacet.CLIENT_OUTCOMES],
                "client_outcomes",
            ),
            (
                cls._NEGATIVE_FEEDBACK,
                NavConcernCategory.PROFESSIONAL_NEGATIVE_FEEDBACK,
                [NavConcernFacet.METHODOLOGY],
                "methodology",
            ),
            (
                cls._CREDIBILITY,
                NavConcernCategory.CREDIBILITY_CONCERN,
                [NavConcernFacet.SKEPTICISM],
                "testimonials",
            ),
        )
        for pattern, category, facets, evidence_type in rules:
            if pattern.search(message):
                if category == NavConcernCategory.PROFESSIONAL_NEGATIVE_FEEDBACK:
                    if re.search(r"\bmethodolog(?:y|ies)|approach\b", message, re.I):
                        facets = [NavConcernFacet.METHODOLOGY]
                    elif re.search(r"\badvice\b", message, re.I):
                        facets = [NavConcernFacet.METHODOLOGY]
                if category == NavConcernCategory.CREDIBILITY_CONCERN:
                    if re.search(r"\b(?:qualified|credentials?)\b", message, re.I):
                        facets = [NavConcernFacet.CREDENTIALS]
                        evidence_type = "credentials"
                    elif re.search(r"\b(?:testimonials?|endorsements?)\b", message, re.I):
                        facets = [NavConcernFacet.TESTIMONIALS]
                return NavConcernClassification(
                    category=category,
                    confidence=0.96,
                    facets=facets,
                    subject_relevance="nav",
                    requested_evidence_type=evidence_type,
                    classification_source="deterministic",
                )

        if (
            llm_candidate is not None
            and llm_candidate.subject_relevance == "nav"
            and llm_candidate.confidence >= cls.MIN_LLM_CONFIDENCE
        ):
            return llm_candidate.model_copy(update={"classification_source": "intent_llm"})
        return None
