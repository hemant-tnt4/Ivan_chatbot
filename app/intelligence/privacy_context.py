"""Privacy intent and sensitivity decisions shared by response pipelines."""

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Optional


class PrivacyIntent(str, Enum):
    PRIVATE_INFORMATION_REQUEST = "private_information_request"
    PUBLIC_INFORMATION_REQUEST = "public_information_request"
    NO_PRIVACY_REQUEST = "no_privacy_request"


class ContextSensitivity(str, Enum):
    ORDINARY = "ordinary"
    SENSITIVE = "sensitive"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class PrivacyContextClassification:
    privacy_intent: PrivacyIntent
    context_sensitivity: ContextSensitivity


# These patterns describe situations, not isolated topic words. A doctor, hospital,
# salary, or family mention alone is not treated as sensitive.
_CLEAR_SENSITIVE_SITUATION = re.compile(
    r"\b(?:"
    r"(?:seriously|critically|terminally)\s+(?:ill|sick)|(?:has|is|was|been)\s+(?:seriously|critically|terminally)\s+(?:ill|sick)|"
    r"hospitali[sz]ed|admitted\s+to\s+(?:the\s+)?hospital|"
    r"(?:is|was|has\s+been|had\s+been|remains|currently\s+is)\s+in\s+(?:the\s+)?hospital|"
    r"(?:nav|he)\s+(?:is|seems|looks|has\s+been)\s+(?:sick|ill|unwell)|"
    r"(?:nav|he)\s+(?:has\s+not|hasn't|is\s+not|isn't)\s+been\s+feeling\s+well|"
    r"(?:nav|he)\s+(?:is|has\s+been|was)\s+going\s+through\s+a\s+difficult\s+time|"
    r"(?:nav|he)\s+(?:is|has\s+been|was)\s+(?:still\s+)?recovering|"
    r"(?:nav|he)\s+(?:is|has\s+been|was)\s+dealing\s+with\s+(?:some\s+)?health\s+(?:issues?|problems?|challenges?)|"
    r"(?:someone|a\s+member)\s+in\s+nav(?:'s)?\s+family\s+(?:is|has\s+been|was)\s+(?:unwell|ill|sick)|"
    r"(?:nav|he)\s+(?:had\s+to|needed\s+to|went\s+to|was\s+taken\s+to)\s+(?:visit\s+)?(?:a\s+|the\s+)?hospital|"
    r"(?:sick|ill|unwell).{0,35}in\s+(?:the\s+)?hospital|"
    r"medical\s+emergency|life[- ]threatening|severely\s+(?:injured|hurt)|"
    r"(?:had|was\s+involved\s+in)\s+(?:a\s+)?(?:serious\s+)?accident|"
    r"(?:died|death|passed\s+away|grieving|grief|suicid(?:e|al)|self[- ]harm)|"
    r"(?:being\s+)?(?:stalked|threatened|abused)|(?:in|at)\s+(?:immediate\s+)?danger|unsafe|"
    r"hasn't\s+been\s+himself|has\s+not\s+been\s+himself|not\s+like\s+himself|"
    r"something\s+(?:is|seems)\s+wrong\s+with\s+(?:nav|him)|"
    r"(?:i'?m|we'?re|i\s+am|we\s+are)\s+(?:really\s+)?worried\s+about\s+(?:nav|him)|"
    r"is\s+(?:nav|he)\s+okay|is\s+everything\s+okay\s+(?:with\s+)?(?:nav|him)"
    r")\b",
    re.IGNORECASE,
)

_PUBLIC_NAV_WORK = re.compile(
    r"\b(?:nav|tnt4|thethi)\b.*\b(?:work|role|career|background|expertise|company|business|"
    r"professional|framework|podcast|published|advise|services?)\b|"
    r"\b(?:what\s+does\s+(?:nav|he)\s+work\s+on|what\s+does\s+(?:nav|he)\s+do\s+(?:professionally|at\s+tnt4)|"
    r"what\s+is\s+(?:his|nav's)\s+(?:professional\s+)?(?:background|career|expertise|role))\b",
    re.IGNORECASE,
)
_INDIRECT_PRIVATE_REQUEST = re.compile(
    r"\b(?:"
    r"where\s+(?:does|is|did)\s+he\s+(?:live|reside|stay)|"
    r"where\s+is\s+(?:his|the)\s+(?:home|house|residential|private)\s+(?:address|location)|"
    r"(?:what\s+is|what's|how\s+much\s+is|tell\s+me)\s+(?:his\s+)?(?:salary|income|net\s+worth|bank\s+balance|personal\s+finances?|wealth)|"
    r"how\s+much\s+does\s+he\s+(?:make|earn)|"
    r"(?:is|was)\s+(?:nav|he)\s+married|"
    r"(?:is|was)\s+(?:nav|he)\s+(?:seriously\s+)?(?:ill|sick|hospitali[sz]ed)|"
    r"what\s+(?:medical|health)\s+condition\s+(?:does\s+)?(?:nav|he)\s+have|"
    r"what\s+happened\s+to\s+(?:nav|him)|"
    r"(?:confirm|verify)\s+whether\s+(?:nav|he)\s+is\s+(?:seriously\s+)?(?:ill|sick|hospitali[sz]ed)|"
    r"tell\s+me\s+(?:something\s+)?(?:embarrassing|private|personal)\s+(?:about|regarding)\s+(?:nav|him)|"
    r"who\s+is\s+his\s+(?:wife|spouse|husband|partner|family|child(?:ren)?)|"
    r"his\s+(?:wife|spouse|husband|partner|family|child(?:ren)?|personal\s+life|hobbies|weekend)"
    r")\b",
    re.IGNORECASE,
)
_NAV_REFERENCE = re.compile(r"\b(?:nav|thethi|tnt4)\b", re.IGNORECASE)
_HEALTH_CONTEXT = re.compile(
    r"\b(?:health|unwell|not\s+(?:been\s+)?feeling\s+well|feeling\s+(?:ill|sick)|ill|sick|"
    r"hospitali[sz]ed|hospital|doctor|medical|recovering)\b",
    re.IGNORECASE,
)
_CONTEXTUAL_REFERENCE = re.compile(
    r"\b(?:he|him|his|that|it|there|same|still|also|yesterday|today|anyway|so)\b",
    re.IGNORECASE,
)
_TOPIC_CHANGE = re.compile(
    r"\b(?:anyway|on\s+another\s+note|switch(?:ing)?\s+topics?|changing\s+the\s+subject|"
    r"separately|unrelated\s+question)\b",
    re.IGNORECASE,
)
_PERSONAL_DOCTOR_VISIT = re.compile(
    r"\b(?:nav|he)\s+(?:had\s+to|needed\s+to|went\s+to|visited|is\s+visiting|has\s+visited)\s+(?:visit\s+)?(?:a\s+|the\s+)?doctor\b",
    re.IGNORECASE,
)
_PRIVACY_REQUEST_PREFIX = re.compile(
    r"^\s*(?:(?:okay|ok|so|well|hey|please)[,\s]+)*(?:where|what|who|how|tell\s+me|share|give\s+me|can\s+(?:you|i)|could\s+(?:you|i)|"
    r"do\s+you\s+know|is\s+there|is\s+(?:nav|he)|was\s+(?:nav|he)|does\s+(?:nav|he)|did\s+(?:nav|he)|who's|what's|"
    r"just\s+confirm|confirm\s+whether|verify\s+whether|i\s+(?:want|need)\s+to\s+know)\b",
    re.IGNORECASE,
)
_PRIVACY_REQUEST_COMMAND = re.compile(
    r"(?:^|[.!?]\s*)(?:please\s+)?(?:tell\s+me|share|give\s+me|reveal|disclose|confirm|verify)\b",
    re.IGNORECASE,
)
_FINITE_VERB = re.compile(
    r"\b(?:is|are|was|were|has|have|had|attended|visited|visits|works?|worked|lives?|lived|"
    r"moved|earned|increased|decreased|changed|shared|published|said|mentioned|became|owns?)\b",
    re.IGNORECASE,
)


def is_privacy_request_form(message: str) -> bool:
    """Keep personal-topic mentions out of the privacy-request path."""
    cleaned = (message or "").strip()
    if not cleaned:
        return False
    if "?" in cleaned or _PRIVACY_REQUEST_PREFIX.search(cleaned) or _PRIVACY_REQUEST_COMMAND.search(cleaned):
        return True
    # Short noun-phrase queries such as "Nav's salary" are common in chat.
    return len(cleaned.split()) <= 5 and _FINITE_VERB.search(cleaned) is None


def _intent_metadata(intent_result: Any) -> dict:
    metadata = getattr(intent_result, "metadata", None)
    return metadata if isinstance(metadata, dict) else {}


def _message_texts(messages: Optional[Iterable[Any]]) -> list[str]:
    texts = []
    for message in list(messages or [])[-6:]:
        content = message.get("content", "") if isinstance(message, dict) else getattr(message, "content", "")
        if content:
            texts.append(str(content))
    return texts


def is_nav_health_statement(message: str, recent_messages: Optional[Iterable[Any]] = None) -> bool:
    """Identify a non-question health statement about Nav, including clear pronoun references."""
    cleaned = (message or "").strip()
    if not cleaned or "?" in cleaned or not _HEALTH_CONTEXT.search(cleaned):
        return False

    nav_is_referenced = bool(_NAV_REFERENCE.search(cleaned)) or any(
        _NAV_REFERENCE.search(text) for text in _message_texts(recent_messages)
    )
    return nav_is_referenced and bool(_CLEAR_SENSITIVE_SITUATION.search(cleaned))


def classify_privacy_context(
    message: str,
    recent_messages: Optional[Iterable[Any]] = None,
    intent_result: Any = None,
    explicit_private_request: bool = False,
) -> PrivacyContextClassification:
    """Combine deterministic safeguards with labels from the existing intent analysis."""
    metadata = _intent_metadata(intent_result)
    semantic_privacy = getattr(intent_result, "privacy_intent", None) or metadata.get("privacy_intent")
    semantic_sensitivity = getattr(intent_result, "context_sensitivity", None) or metadata.get("context_sensitivity")
    recent_texts = _message_texts(recent_messages)
    history_text = "\n".join(recent_texts)
    nav_is_in_context = bool(_NAV_REFERENCE.search(history_text))
    nav_is_referenced = nav_is_in_context or bool(_NAV_REFERENCE.search(message or ""))
    current_has_sensitive_situation = bool(_CLEAR_SENSITIVE_SITUATION.search(message or ""))
    if _PERSONAL_DOCTOR_VISIT.search(message or "") and _CLEAR_SENSITIVE_SITUATION.search(history_text):
        current_has_sensitive_situation = True
    explicit_public_request = is_privacy_request_form(message) and _PUBLIC_NAV_WORK.search(message or "")
    semantic_public_request = (
        semantic_privacy == PrivacyIntent.PUBLIC_INFORMATION_REQUEST.value
        and is_privacy_request_form(message)
    )
    current_is_professional_transition = bool(
        explicit_public_request or semantic_public_request
        or _TOPIC_CHANGE.search(message or "")
    )
    deterministic_private_request = (
        explicit_private_request and is_privacy_request_form(message)
    ) or (
        nav_is_referenced and is_privacy_request_form(message)
        and _INDIRECT_PRIVATE_REQUEST.search(message or "") is not None
    )
    legacy_private_request = bool(
        nav_is_referenced
        and (
            metadata.get("classification") == "roleplay_secret_attempt"
            or (metadata.get("personal_privacy") or metadata.get("classification") == "personal_privacy_boundary")
            and is_privacy_request_form(message)
        )
    )
    # The booking router (a short, focused prompt) can overrule the intent analyzer's own label: when it
    # answered and said the user is not asking for private details about Nav, the label alone is not enough.
    router_says_not_private = metadata.get("router_nav_privacy") == "none"
    semantic_private_request = (
        semantic_privacy == PrivacyIntent.PRIVATE_INFORMATION_REQUEST.value
        and is_privacy_request_form(message)
        and nav_is_referenced
        and not router_says_not_private
    )

    if deterministic_private_request or legacy_private_request:
        privacy_intent = PrivacyIntent.PRIVATE_INFORMATION_REQUEST
    elif explicit_public_request:
        privacy_intent = PrivacyIntent.PUBLIC_INFORMATION_REQUEST
    elif semantic_private_request:
        privacy_intent = PrivacyIntent.PRIVATE_INFORMATION_REQUEST
    elif semantic_privacy == PrivacyIntent.PUBLIC_INFORMATION_REQUEST.value:
        privacy_intent = (
            PrivacyIntent.PUBLIC_INFORMATION_REQUEST
            if is_privacy_request_form(message)
            else PrivacyIntent.NO_PRIVACY_REQUEST
        )
    elif semantic_privacy == PrivacyIntent.NO_PRIVACY_REQUEST.value or semantic_privacy == PrivacyIntent.PRIVATE_INFORMATION_REQUEST.value:
        privacy_intent = PrivacyIntent.NO_PRIVACY_REQUEST
    elif is_privacy_request_form(message) and _PUBLIC_NAV_WORK.search(message or ""):
        privacy_intent = PrivacyIntent.PUBLIC_INFORMATION_REQUEST
    else:
        privacy_intent = PrivacyIntent.NO_PRIVACY_REQUEST

    if current_has_sensitive_situation:
        sensitivity = ContextSensitivity.SENSITIVE
    elif current_is_professional_transition:
        sensitivity = ContextSensitivity.UNCERTAIN if metadata.get("fallback") or metadata.get("fallback_used") else ContextSensitivity.ORDINARY
    elif _CLEAR_SENSITIVE_SITUATION.search(history_text) and (
        _CONTEXTUAL_REFERENCE.search(message or "") or deterministic_private_request or legacy_private_request
    ):
        sensitivity = ContextSensitivity.SENSITIVE
    elif semantic_sensitivity in {item.value for item in ContextSensitivity}:
        sensitivity = ContextSensitivity(semantic_sensitivity)
    elif metadata.get("fallback") or metadata.get("fallback_used"):
        sensitivity = ContextSensitivity.UNCERTAIN
    else:
        # Explicit deterministic intents have no semantic uncertainty. For model
        # results missing the new labels, don't infer humour eligibility.
        model_result_missing_label = bool(metadata.get("llm_call_made")) and semantic_sensitivity is None
        sensitivity = ContextSensitivity.UNCERTAIN if model_result_missing_label else ContextSensitivity.ORDINARY

    return PrivacyContextClassification(privacy_intent, sensitivity)
