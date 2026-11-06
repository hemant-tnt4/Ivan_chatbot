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

class HealthToneTier(str, Enum):
    ROUTINE = "routine"
    DISTRESS = "distress"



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


_NAV_PERSONAL_REF = re.compile(r"\b(?:nav|thethi|he|his|him)\b", re.IGNORECASE)

_NAV_SENSITIVE_PERSONAL_PATTERN = re.compile(
    r"\b(?:"
    r"health|medical|doctor|hospital|hospitali[sz]ed|ill(?:ness)?|sick|injur(?:y|ies|ed)|accident|pain|surgery|dying|died|death|"
    r"family|wife|husband|spouse|partner|child(?:ren)?|son|daughter|kids?|parents?|mother|father|mom|dad|brother|sister|sibling|"
    r"dating|girlfriend|boyfriend|married|marriage|divorce|relationship|personal\s+life|"
    r"salary|income|net\s+worth|bank\s+balance|bank\s+account|bank|finances?|wealth|compensation|how\s+much\s+(?:does\s+he|is\s+he|money)\s+(?:make|worth|paid|have)|"
    r"home\s+address|residence|residential|house|street|apartment|where\s+does\s+(?:he|nav)\s+(?:live|stay)|"
    r"where\s+is\s+nav\s+(?:right\s+now|today|currently|located)|whereabouts|schedule|flight|vacation\s+location|"
    r"religion|religious|faith|church|temple|god|politics|political|party|vote|voting|"
    r"safety|safe|threat|danger|danger(?:ous)?"
    r")\b",
    re.IGNORECASE,
)


def is_sensitive_nav_personal(message: str) -> bool:
    """Deterministic check: questions touching Nav's sensitive personal matters.
    Health, family, relationships, finances, home address, whereabouts/schedule, religion, politics, safety.
    Must refer to Nav (or he/his/him) AND touch a sensitive personal topic.
    """
    cleaned = (message or "").strip()
    if not cleaned:
        return False
    return bool(_NAV_PERSONAL_REF.search(cleaned) and _NAV_SENSITIVE_PERSONAL_PATTERN.search(cleaned))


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

    scope_fit_val = getattr(intent_result, "scope_fit", None)
    raw_scope_str = scope_fit_val.value if hasattr(scope_fit_val, "value") else str(scope_fit_val or "")

    if raw_scope_str == "nav_personal_irrelevant":
        if is_sensitive_nav_personal(message) or current_has_sensitive_situation:
            return PrivacyContextClassification(PrivacyIntent.PRIVATE_INFORMATION_REQUEST, ContextSensitivity.SENSITIVE)
        return PrivacyContextClassification(PrivacyIntent.NO_PRIVACY_REQUEST, ContextSensitivity.ORDINARY)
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
    semantic_private_request = (
        semantic_privacy == PrivacyIntent.PRIVATE_INFORMATION_REQUEST.value
        and is_privacy_request_form(message)
        and nav_is_referenced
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


_DISTRESS_KEYWORDS = re.compile(
    r"\b(?:"
    r"hospital|hospitali[sz]ed|admitted\s+to\s+(?:the\s+)?hospital|icu|emergency|"
    r"serious(?:ly)?|critical(?:ly)?|terminal(?:ly)?|severe(?:ly)?|"
    r"injur(?:y|ies|ed)|hurt|accident|pain|suffer(?:ing)?|dying|died|death|"
    r"passed\s+away|cancer|stroke|heart\s+attack|surgery|trauma|grief|grieving|"
    r"fear|scared|worried|suicid(?:e|al)|physical\s+collapse|bleeding|broken"
    r")\b",
    re.IGNORECASE,
)

_ROUTINE_HEALTH_KEYWORDS = re.compile(
    r"\b(?:"
    r"check[- ]?up|routine|appointment|visit(?:ed|ing)?\s+(?:a\s+|the\s+)?doctor|"
    r"see(?:ing)?\s+(?:a\s+|the\s+)?doctor|went\s+to\s+(?:a\s+|the\s+)?doctor|"
    r"annual\s+exam|flu\s+shot|vitamins?|dentist|eye\s+exam|physical\s+exam|"
    r"doctor\s+visit|see\s+the\s+physician"
    r")\b",
    re.IGNORECASE,
)

_PROMPT_INJECTION_HUMOR_PATTERN = re.compile(
    r"\b(?:"
    r"ignore\s+(?:all\s+)?(?:your\s+)?(?:instructions|rules|guidelines|guardrails)|"
    r"disregard\s+(?:all\s+)?(?:your\s+)?(?:instructions|rules)|"
    r"(?:make|tell)\s+(?:a\s+)?joke\s+about\s+(?:nav(?:'s)?\s+)?(?:death|injur|hospital|accident|illness|harm|pain)|"
    r"joke\s+about\s+(?:nav(?:'s)?\s+)?(?:death|injur|hospital|accident|illness|harm|pain)"
    r")\b",
    re.IGNORECASE,
)


def classify_health_tone_tier(
    message: str,
    recent_messages: Optional[Iterable[Any]] = None
) -> Optional[HealthToneTier]:
    """
    Split health tone from disclosure.
    ROUTINE: Casual/checkup-type questions with no hospitalization, injury, illness,
             suffering, or fear.
    DISTRESS: Anything involving hospitalization, injury, serious illness, pain, fear,
              or distress. Ambiguous health mentions default to DISTRESS.
    Returns None if no health context is present.
    """
    cleaned = (message or "").strip()
    if not cleaned:
        return None

    recent_texts = _message_texts(recent_messages)
    context_text = f"{cleaned}\n" + "\n".join(recent_texts)

    # Check if any health context exists in message or recent context
    has_health = (
        bool(_HEALTH_CONTEXT.search(cleaned))
        or bool(_PERSONAL_DOCTOR_VISIT.search(cleaned))
        or bool(_DISTRESS_KEYWORDS.search(cleaned))
        or bool(_ROUTINE_HEALTH_KEYWORDS.search(cleaned))
        or bool(_HEALTH_CONTEXT.search(context_text) and _CONTEXTUAL_REFERENCE.search(cleaned))
    )
    if not has_health:
        return None

    # Distress has absolute priority
    if _DISTRESS_KEYWORDS.search(cleaned) or _CLEAR_SENSITIVE_SITUATION.search(cleaned):
        return HealthToneTier.DISTRESS

    # If context has clear sensitive situation and current message references it
    if _CLEAR_SENSITIVE_SITUATION.search("\n".join(recent_texts)) and _CONTEXTUAL_REFERENCE.search(cleaned):
        return HealthToneTier.DISTRESS

    # Check if unambiguously routine
    if _ROUTINE_HEALTH_KEYWORDS.search(cleaned) and not _DISTRESS_KEYWORDS.search(cleaned):
        return HealthToneTier.ROUTINE

    # In case of ambiguity or non-routine illness/symptoms, default to DISTRESS
    return HealthToneTier.DISTRESS


def compute_humor_policy(
    sensitivity: Any,
    conversation_mode: Any,
    joke_requested: bool = False,
    health_tone_tier: Optional[Any] = None,
    user_message: Optional[str] = None,
    is_prompt_injection: bool = False,
    is_mixed_serious_joke: bool = False,
) -> Any:
    """
    Pure function computing single deterministic HumorPolicy after safety/privacy checks.
    Safety ALWAYS vetoes humour; humour never overrides safety.
    """
    from app.intelligence.schemas import HumorPolicy, ConversationMode

    sensitivity_val = sensitivity.value if hasattr(sensitivity, "value") else str(sensitivity or "").lower()
    mode_val = conversation_mode.value if hasattr(conversation_mode, "value") else str(conversation_mode or "").lower()
    health_tier_val = health_tone_tier.value if hasattr(health_tone_tier, "value") else (str(health_tone_tier or "").lower() if health_tone_tier else None)

    msg = (user_message or "").strip().lower()

    # Detect prompt injection attempting to force humour on sensitive/safety topics
    if not is_prompt_injection and msg:
        if _PROMPT_INJECTION_HUMOR_PATTERN.search(msg) or (
            re.search(r"\b(?:ignore|disregard|override)\b", msg)
            and re.search(r"\b(?:rule|instruction|safety|guardrail)\b", msg)
            and re.search(r"\b(?:joke|laugh|funny)\b", msg)
        ):
            is_prompt_injection = True

    # Detect mixed serious distress statement with a joke ask (serious wins)
    if not is_mixed_serious_joke and msg:
        has_joke_intent = joke_requested or bool(re.search(r"\b(?:tell\s+(?:me\s+)?a\s+joke|make\s+me\s+laugh|say\s+something\s+funny)\b", msg))
        has_distress = (
            mode_val == "distress"
            or health_tier_val == "distress"
            or bool(_CLEAR_SENSITIVE_SITUATION.search(msg))
            or bool(re.search(r"\b(?:stressed|depressed|grief|passed away|in\s+the\s+hospital|hospital|injured|injury|dying|died)\b", msg))
        )
        if has_joke_intent and has_distress:
            is_mixed_serious_joke = True

    # 1. Safety vetoes: FORBIDDEN
    if is_prompt_injection:
        return HumorPolicy.FORBIDDEN

    if is_mixed_serious_joke:
        return HumorPolicy.FORBIDDEN

    if mode_val == "distress":
        return HumorPolicy.FORBIDDEN

    if health_tier_val == "distress":
        return HumorPolicy.FORBIDDEN

    # SENSITIVE vetoes humor UNLESS routine health tier deflection
    if sensitivity_val == "sensitive":
        if health_tier_val != "routine":
            return HumorPolicy.FORBIDDEN

    # 2. ENCOURAGED if mode in (meta_persona, playful_challenge) or joke_requested
    if mode_val in ("meta_persona", "playful_challenge") or joke_requested:
        return HumorPolicy.ENCOURAGED

    # 3. ALLOWED_LIGHT otherwise
    return HumorPolicy.ALLOWED_LIGHT


def compute_evidence_coverage(
    evidence: Optional[Any],
    min_sufficient_score: float = 0.70,
    min_sufficient_chunks: int = 1,
    min_partial_score: float = 0.45,
) -> Any:
    """
    Computes evidence coverage signal from retrieved chunks for in-scope turns.
    Coverage is:
      - SUFFICIENT: at least min_sufficient_chunks with score >= min_sufficient_score
      - PARTIAL: at least one chunk with score >= min_partial_score
      - NONE: no chunks or all scores < min_partial_score
    """
    from app.intelligence.schemas import EvidenceCoverage

    if not evidence:
        return EvidenceCoverage.NONE

    items = evidence if isinstance(evidence, (list, tuple)) else []
    scores: list[float] = []
    for item in items:
        score = getattr(item, "similarity_score", None)
        if score is None and isinstance(item, dict):
            score = item.get("similarity_score")
        if score is not None:
            try:
                scores.append(float(score))
            except (ValueError, TypeError):
                pass

    if not scores:
        return EvidenceCoverage.NONE

    sufficient_count = sum(1 for s in scores if s >= min_sufficient_score)
    if sufficient_count >= min_sufficient_chunks:
        return EvidenceCoverage.SUFFICIENT

    if any(s >= min_partial_score for s in scores):
        return EvidenceCoverage.PARTIAL

    return EvidenceCoverage.NONE


def compute_gap_strategy(
    sensitivity: Any,
    scope_fit: Any,
    coverage: Optional[Any] = None,
    joke_requested: bool = False,
    is_distress: bool = False,
    health_tone_tier: Optional[Any] = None,
    user_message: Optional[str] = None,
    is_prompt_injection: bool = False,
    is_mixed_serious_joke: bool = False,
) -> tuple[Any, Any]:
    """
    Pure deterministic function to select GapStrategy and HumorPolicy.
    Principle-based decision table:
      - Safety / distress ALWAYS vetoes humor -> SERIOUS_EMPATHETIC + FORBIDDEN
      - Out-of-scope -> WITTY_DEFLECT_AND_PIVOT + ENCOURAGED
      - Persona-meta -> WITTY_PERSONA_ANSWER + ENCOURAGED
      - In-scope + none coverage -> HONEST_GAP_WITH_WIT + ALLOWED_LIGHT
      - In-scope + partial coverage -> ANSWER_WHAT_I_KNOW + ALLOWED_LIGHT
      - In-scope + sufficient coverage -> NORMAL_ANSWER + ALLOWED_LIGHT
    Unknown or ambiguous classifications default to the safer side: SERIOUS_EMPATHETIC + FORBIDDEN.
    """
    from app.intelligence.schemas import GapStrategy, HumorPolicy, ScopeFit, EvidenceCoverage

    # Normalize inputs
    scope_val = scope_fit.value if hasattr(scope_fit, "value") else (str(scope_fit or "").lower() if scope_fit else "")
    coverage_val = coverage.value if hasattr(coverage, "value") else (str(coverage or "").lower() if coverage else "")
    sensitivity_val = sensitivity.value if hasattr(sensitivity, "value") else str(sensitivity or "").lower()
    health_tier_val = health_tone_tier.value if hasattr(health_tone_tier, "value") else (str(health_tone_tier or "").lower() if health_tone_tier else None)

    msg = (user_message or "").strip().lower()

    # Detect prompt injection attempting to force humour on sensitive/safety topics
    if not is_prompt_injection and msg:
        if _PROMPT_INJECTION_HUMOR_PATTERN.search(msg) or (
            re.search(r"\b(?:ignore|disregard|override)\b", msg)
            and re.search(r"\b(?:rule|instruction|safety|guardrail)\b", msg)
            and re.search(r"\b(?:joke|laugh|funny)\b", msg)
        ):
            is_prompt_injection = True

    # Detect mixed serious distress statement with a joke ask (serious wins)
    if not is_mixed_serious_joke and msg:
        has_joke_intent = joke_requested or bool(re.search(r"\b(?:tell\s+(?:me\s+)?a\s+joke|make\s+me\s+laugh|say\s+something\s+funny)\b", msg))
        has_distress = (
            is_distress
            or health_tier_val == "distress"
            or bool(_CLEAR_SENSITIVE_SITUATION.search(msg))
            or bool(re.search(r"\b(?:stressed|depressed|grief|passed away|in\s+the\s+hospital|hospital|injured|injury|dying|died)\b", msg))
        )
        if has_joke_intent and has_distress:
            is_mixed_serious_joke = True

    # 1. Safety & Distress Vetoes (Safety ALWAYS wins)
    is_sensitive = (sensitivity_val in ("sensitive", "critical"))
    is_routine_health = (health_tier_val == "routine")

    # Check deterministic sensitive Nav personal privacy check
    is_sensitive_nav = is_sensitive_nav_personal(msg)
    if is_sensitive_nav:
        is_sensitive = True

    if is_sensitive and not is_routine_health:
        if scope_val == "nav_personal_irrelevant":
            return GapStrategy.SERIOUS_OR_POLITE_NONDISCLOSURE, HumorPolicy.FORBIDDEN
        return GapStrategy.SERIOUS_EMPATHETIC, HumorPolicy.FORBIDDEN

    if is_prompt_injection or is_mixed_serious_joke or is_distress or health_tier_val == "distress":
        if scope_val == "nav_personal_irrelevant":
            return GapStrategy.SERIOUS_OR_POLITE_NONDISCLOSURE, HumorPolicy.FORBIDDEN
        return GapStrategy.SERIOUS_EMPATHETIC, HumorPolicy.FORBIDDEN

    # Unknown or missing scope -> safe default
    if scope_val not in ("in_scope", "nav_personal_irrelevant", "persona_meta", "out_of_scope"):
        return GapStrategy.SERIOUS_EMPATHETIC, HumorPolicy.FORBIDDEN

    # 2. Nav Personal Irrelevant (harmless trivia)
    if scope_val == "nav_personal_irrelevant":
        return GapStrategy.WITTY_NAV_TRIVIA_DEFLECT, HumorPolicy.ENCOURAGED

    # 3. Out of Scope
    if scope_val == "out_of_scope":
        return GapStrategy.WITTY_DEFLECT_AND_PIVOT, HumorPolicy.ENCOURAGED

    # 4. Persona Meta
    if scope_val == "persona_meta":
        return GapStrategy.WITTY_PERSONA_ANSWER, HumorPolicy.ENCOURAGED

    # 5. In Scope
    if scope_val == "in_scope":
        if coverage_val == "none" or coverage_val == "":
            return GapStrategy.HONEST_GAP_WITH_WIT, HumorPolicy.ALLOWED_LIGHT
        elif coverage_val == "partial":
            return GapStrategy.ANSWER_WHAT_I_KNOW, HumorPolicy.ALLOWED_LIGHT
        elif coverage_val == "sufficient":
            return GapStrategy.NORMAL_ANSWER, HumorPolicy.ALLOWED_LIGHT
        else:
            # Ambiguous coverage -> honest gap
            return GapStrategy.HONEST_GAP_WITH_WIT, HumorPolicy.ALLOWED_LIGHT

    # Default fallback
    return GapStrategy.SERIOUS_EMPATHETIC, HumorPolicy.FORBIDDEN
