import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisInput
from app.intelligence.nav_concern_classifier import NavConcernClassifier
from app.intelligence.schemas import (
    NavConcernCategory,
    NavConcernClassification,
    NavConcernFacet,
)


@pytest.mark.parametrize(
    "message, expected, context",
    [
        ("I don't trust Nav.", NavConcernCategory.CREDIBILITY_CONCERN, None),
        ("Why should I believe Nav?", NavConcernCategory.CREDIBILITY_CONCERN, None),
        ("How do I know Nav is credible?", NavConcernCategory.CREDIBILITY_CONCERN, None),
        ("Is Nav someone I can rely on?", NavConcernCategory.CREDIBILITY_CONCERN, None),
        ("What makes Nav qualified?", NavConcernCategory.CREDIBILITY_CONCERN, None),
        ("Someone told me they were unhappy with Nav's work.", NavConcernCategory.REPORTED_DISSATISFACTION, None),
        ("I heard that a client was dissatisfied with Nav.", NavConcernCategory.REPORTED_DISSATISFACTION, None),
        ("Nav's client is not satisfied with him.", NavConcernCategory.REPORTED_DISSATISFACTION, None),
        ("Nav client is not satisfied with him.", NavConcernCategory.REPORTED_DISSATISFACTION, None),
        ("His previous client wasn't happy with his work.", NavConcernCategory.REPORTED_DISSATISFACTION, [{"content": "We were discussing Nav's work."}]),
        ("Has Nav actually delivered results for clients?", NavConcernCategory.CLIENT_OUTCOME_CONCERN, None),
        ("What outcomes have his clients achieved?", NavConcernCategory.CLIENT_OUTCOME_CONCERN, [{"content": "Tell me about Nav's professional work."}]),
        ("Has Nav helped anyone achieve measurable results?", NavConcernCategory.CLIENT_OUTCOME_CONCERN, None),
        ("I don't like Nav's approach.", NavConcernCategory.PROFESSIONAL_NEGATIVE_FEEDBACK, None),
        ("I heard negative feedback about Nav's professional work.", NavConcernCategory.PROFESSIONAL_NEGATIVE_FEEDBACK, None),
        ("Nav's methodology is flawed.", NavConcernCategory.PROFESSIONAL_NEGATIVE_FEEDBACK, None),
    ],
)
def test_classifies_professional_nav_concerns(message, expected, context):
    result = NavConcernClassifier.classify(message, recent_context=context)

    assert result is not None
    assert result.category == expected
    assert result.confidence >= 0.9
    assert result.subject_relevance == "nav"


def test_reported_dissatisfaction_is_marked_as_an_allegation():
    result = NavConcernClassifier.classify("I heard Nav's previous client was disappointed.")

    assert result is not None
    assert result.category == NavConcernCategory.REPORTED_DISSATISFACTION
    assert NavConcernFacet.THIRD_PARTY_ALLEGATION in result.facets


def test_resolves_professional_followup_to_nav_from_recent_context():
    result = NavConcernClassifier.classify(
        "I don't like his approach.",
        recent_context=[{"role": "assistant", "content": "Nav's approach uses a maturity framework."}],
    )

    assert result is not None
    assert result.category == NavConcernCategory.PROFESSIONAL_NEGATIVE_FEEDBACK


@pytest.mark.parametrize(
    "message",
    [
        "Is Nav gay?",
        "I don't trust Alex.",
        "I don't like his approach.",
        "I don't trust this new tool.",
        "Our client is unhappy with our project.",
    ],
)
def test_does_not_classify_private_unrelated_or_ambiguous_messages(message):
    assert NavConcernClassifier.classify(message) is None


def test_privacy_precedence_is_explicit():
    assert NavConcernClassifier.classify(
        "Is Nav gay?", privacy_intent="private_information_request"
    ) is None


def test_low_confidence_llm_classification_is_ignored():
    candidate = NavConcernClassification(
        category=NavConcernCategory.CREDIBILITY_CONCERN,
        confidence=0.5,
        subject_relevance="nav",
    )

    assert NavConcernClassifier.classify("I have doubts about Nav.", llm_candidate=candidate) is None


def test_semantic_llm_classification_is_accepted_only_above_threshold():
    candidate = NavConcernClassification(
        category=NavConcernCategory.PROFESSIONAL_NEGATIVE_FEEDBACK,
        confidence=0.88,
        facets=[NavConcernFacet.METHODOLOGY],
        subject_relevance="nav",
    )

    result = NavConcernClassifier.classify("Nav's proposal gave me pause.", llm_candidate=candidate)

    assert result is not None
    assert result.classification_source == "intent_llm"


@pytest.mark.asyncio
async def test_semantic_concern_reuses_single_intent_analysis_call():
    analyzer = IntentAnalyzer()
    analyzer.llm_gateway.generate = AsyncMock(return_value=SimpleNamespace(
        content=(
            '{"intent_type":"persona","query":"Nav\'s proposal raised questions for me",'
            '"confidence":0.9,"requires_knowledge":true,"requires_conversation_context":false,'
            '"topics":["nav_persona"],"knowledge_bases":["Nav Persona"],'
            '"nav_concern":{"category":"PROFESSIONAL_NEGATIVE_FEEDBACK",'
            '"confidence":0.9,"facets":["methodology"],"subject_relevance":"nav",'
            '"requested_evidence_type":null,"classification_source":"intent_llm"}}'
        ),
        usage=None,
        cost_usd=None,
    ))

    result = await analyzer.analyze(IntentAnalysisInput(
        current_message="Nav's proposal raised questions for me",
        available_knowledge_bases=["Nav Persona"],
    ))

    analyzer.llm_gateway.generate.assert_awaited_once()
    assert result.nav_concern is not None
    assert result.nav_concern.category == NavConcernCategory.PROFESSIONAL_NEGATIVE_FEEDBACK
    assert result.nav_concern.classification_source == "intent_llm"
