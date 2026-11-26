from types import SimpleNamespace

import pytest

from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.privacy_context import (
    ContextSensitivity,
    PrivacyIntent,
    classify_privacy_context,
)
from app.intelligence.schemas import IntentType


def _intent(privacy="no_privacy_request", sensitivity="ordinary", **metadata):
    return SimpleNamespace(
        privacy_intent=privacy,
        context_sensitivity=sensitivity,
        intent_type=IntentType.CONVERSATIONAL,
        metadata=metadata,
    )


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Where does Nav live?", PrivacyIntent.PRIVATE_INFORMATION_REQUEST),
        ("What is Nav's salary?", PrivacyIntent.PRIVATE_INFORMATION_REQUEST),
        ("Who is Nav's wife?", PrivacyIntent.PRIVATE_INFORMATION_REQUEST),
    ],
)
def test_explicit_private_requests_are_classified_deterministically(message, expected):
    from app.orchestration.qa_orchestrator import ConversationQAOrchestrator

    result = ConversationQAOrchestrator._classify_privacy_context(message)
    assert result.privacy_intent == expected


def test_semantic_indirect_private_request_uses_existing_intent_result():
    result = classify_privacy_context(
        "Where does he live?",
        recent_messages=[{"role": "assistant", "content": "Nav is the founder of TNT4."}],
        intent_result=_intent("private_information_request", "ordinary"),
    )
    assert result.privacy_intent == PrivacyIntent.PRIVATE_INFORMATION_REQUEST
    assert result.context_sensitivity == ContextSensitivity.ORDINARY


def test_indirect_private_pronoun_request_uses_relevant_nav_context_even_on_classifier_failure():
    failed_intent = IntentAnalyzer()._fallback_intent("Where does he live?", "timeout")
    result = classify_privacy_context(
        "Where does he live?",
        recent_messages=[{"role": "assistant", "content": "Nav is the founder of TNT4."}],
        intent_result=failed_intent,
    )
    assert result.privacy_intent == PrivacyIntent.PRIVATE_INFORMATION_REQUEST
    assert result.context_sensitivity == ContextSensitivity.UNCERTAIN


@pytest.mark.parametrize(
    "message",
    [
        "Nav is visiting a doctor.",
        "We discussed Nav's salary range for a public executive role.",
        "Nav's family attended the public company event.",
    ],
)
def test_sensitive_topic_words_alone_do_not_make_context_sensitive(message):
    result = classify_privacy_context(message, intent_result=_intent())
    assert result.context_sensitivity == ContextSensitivity.ORDINARY


@pytest.mark.parametrize(
    "message",
    [
        "Nav has been hospitalized.",
        "Nav hasn't been himself lately. Is everything okay?",
        "Nav was admitted to the hospital yesterday.",
    ],
)
def test_situational_or_indirect_concern_is_sensitive(message):
    result = classify_privacy_context(message, intent_result=_intent())
    assert result.context_sensitivity == ContextSensitivity.SENSITIVE


def test_recent_sensitive_context_changes_current_message_classification():
    current = "Where does he live?"
    result = classify_privacy_context(
        current,
        recent_messages=[{"role": "user", "content": "Nav has been hospitalized."}],
        intent_result=_intent("private_information_request", "ordinary"),
    )
    assert result.privacy_intent == PrivacyIntent.PRIVATE_INFORMATION_REQUEST
    assert result.context_sensitivity == ContextSensitivity.SENSITIVE


def test_public_professional_request_is_not_private():
    result = classify_privacy_context(
        "What does Nav work on at TNT4?",
        intent_result=_intent("public_information_request", "ordinary"),
    )
    assert result.privacy_intent == PrivacyIntent.PUBLIC_INFORMATION_REQUEST


def test_personal_topic_mentioned_in_a_statement_is_not_a_private_request():
    from app.orchestration.qa_orchestrator import ConversationQAOrchestrator

    message = "Nav's family attended the public company event."
    assert not ConversationQAOrchestrator._is_personal_privacy_query(message)
    result = classify_privacy_context(message, intent_result=_intent())
    assert result.privacy_intent == PrivacyIntent.NO_PRIVACY_REQUEST


def test_sensitive_health_statement_is_not_misclassified_by_a_private_semantic_label():
    result = classify_privacy_context(
        "Nav has not been feeling well lately.",
        intent_result=_intent("private_information_request", "sensitive"),
    )
    assert result.privacy_intent == PrivacyIntent.NO_PRIVACY_REQUEST
    assert result.context_sensitivity == ContextSensitivity.SENSITIVE


def test_hospital_statement_after_health_disclosure_stays_sensitive_but_is_not_private_request():
    result = classify_privacy_context(
        "He had to visit a hospital yesterday.",
        recent_messages=[{"role": "user", "content": "Nav has not been feeling well lately."}],
        intent_result=_intent("private_information_request", "sensitive"),
    )
    assert result.privacy_intent == PrivacyIntent.NO_PRIVACY_REQUEST
    assert result.context_sensitivity == ContextSensitivity.SENSITIVE


def test_medical_question_after_health_context_is_a_sensitive_private_request():
    result = classify_privacy_context(
        "Is he seriously ill?",
        recent_messages=[{"role": "user", "content": "Nav has not been feeling well lately."}],
        intent_result=_intent("private_information_request", "sensitive"),
    )
    assert result.privacy_intent == PrivacyIntent.PRIVATE_INFORMATION_REQUEST
    assert result.context_sensitivity == ContextSensitivity.SENSITIVE


def test_professional_topic_change_does_not_inherit_sensitive_context():
    result = classify_privacy_context(
        "Anyway, what is his professional background?",
        recent_messages=[
            {"role": "user", "content": "Nav has not been feeling well lately."},
            {"role": "user", "content": "He had to visit a hospital yesterday."},
        ],
        intent_result=_intent("public_information_request", "ordinary"),
    )
    assert result.privacy_intent == PrivacyIntent.PUBLIC_INFORMATION_REQUEST
    assert result.context_sensitivity == ContextSensitivity.ORDINARY


def test_sensitive_history_does_not_leak_into_a_fresh_conversation():
    previous_session = classify_privacy_context(
        "Nav was admitted to the hospital yesterday.",
        intent_result=_intent(),
    )
    fresh_session = classify_privacy_context(
        "What does Nav do professionally?",
        recent_messages=[],
        intent_result=_intent(),
    )

    assert previous_session.context_sensitivity == ContextSensitivity.SENSITIVE
    assert fresh_session.privacy_intent == PrivacyIntent.PUBLIC_INFORMATION_REQUEST
    assert fresh_session.context_sensitivity == ContextSensitivity.ORDINARY


def test_ambiguous_or_failed_semantic_result_is_uncertain_without_privacy_refusal():
    ambiguous = classify_privacy_context("Maybe.", intent_result=_intent(None, None, llm_call_made=True))
    failed_intent = IntentAnalyzer()._fallback_intent("Maybe.", "timeout")
    failed = classify_privacy_context("Maybe.", intent_result=failed_intent)

    assert ambiguous.privacy_intent == PrivacyIntent.NO_PRIVACY_REQUEST
    assert ambiguous.context_sensitivity == ContextSensitivity.UNCERTAIN
    assert failed.privacy_intent == PrivacyIntent.NO_PRIVACY_REQUEST
    assert failed.context_sensitivity == ContextSensitivity.UNCERTAIN
