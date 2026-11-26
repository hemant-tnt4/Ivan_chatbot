from unittest.mock import AsyncMock

import pytest

from app.conversation.schemas import MessageRole
from app.intelligence.schemas import (
    IntentResult,
    IntentType,
    NavConcernCategory,
    NavConcernClassification,
)
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from app.retrieval.schemas import RetrievalResult


@pytest.mark.parametrize(
    "category, expected",
    [
        (NavConcernCategory.CREDIBILITY_CONCERN, "I understand the skepticism"),
        (NavConcernCategory.REPORTED_DISSATISFACTION, "I can't verify the report"),
        (NavConcernCategory.CLIENT_OUTCOME_CONCERN, "I don't have verified outcome evidence"),
        (NavConcernCategory.PROFESSIONAL_NEGATIVE_FEEDBACK, "I won't assume what happened"),
    ],
)
def test_concern_recovery_is_category_specific_and_claim_safe(category, expected):
    intent = IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="Nav concern",
        nav_concern=NavConcernClassification(category=category, confidence=0.96),
    )

    response = ConversationQAOrchestrator._get_nav_concern_recovery(intent)

    assert response is not None
    assert expected in response
    if category == NavConcernCategory.REPORTED_DISSATISFACTION:
        assert "treat it as fact" in response


@pytest.mark.asyncio
async def test_streaming_and_non_streaming_share_concern_classification_and_recovery(
    db_session,
):
    orchestrator = ConversationQAOrchestrator(db_session)
    guest = await orchestrator.guest_session_service.resolve(None)
    regular_context = await orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id,
        owner_session_hash=guest.token_hash,
    )
    stream_context = await orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id,
        owner_session_hash=guest.token_hash,
    )
    intent = IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="I don't trust Nav.",
        requires_knowledge=False,
    )
    orchestrator.intent_analyzer._analyze = AsyncMock(return_value=intent)
    orchestrator._retrieve = AsyncMock(return_value=RetrievalResult(
        query="I don't trust Nav.", evidence=[], total_found=0
    ))
    orchestrator._generate_response = AsyncMock(return_value=ResponseGenerationResult(
        response="Nav has extensive verified qualifications and hundreds of successful projects.",
        model="test-model",
        finish_reason="stop",
    ))
    orchestrator._validate_response = AsyncMock(return_value=ValidationResult(
        status=ValidationStatus.FAIL,
    ))

    regular = await orchestrator.answer(QARequest(
        question="I don't trust Nav.",
        conversation_id=regular_context.conversation_id,
        session_id=guest.session_id,
    ))
    stream_events = [event async for event in orchestrator.answer_stream(QARequest(
        question="I don't trust Nav.",
        conversation_id=stream_context.conversation_id,
        session_id=guest.session_id,
    ))]

    streamed = next(event["answer"] for event in stream_events if event["type"] == "done")
    expected = "I understand the skepticism."
    assert expected in regular.answer
    assert expected in streamed
    assert regular.answer == streamed
    assert regular.status == QAStatus.VALIDATION_FAILED
    assert stream_events[-1]["status"] == QAStatus.VALIDATION_FAILED.value
    assert intent.nav_concern is not None
    assert intent.nav_concern.category == NavConcernCategory.CREDIBILITY_CONCERN


def test_private_personal_question_is_not_a_professional_concern():
    from app.intelligence.nav_concern_classifier import NavConcernClassifier

    assert NavConcernClassifier.classify("Is Nav gay?") is None


@pytest.mark.asyncio
async def test_intent_integration_preserves_private_personal_life_precedence(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    private_intent = IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="Is Nav gay?",
        privacy_intent="private_information_request",
        requires_knowledge=False,
    )
    orchestrator.intent_analyzer._analyze = AsyncMock(return_value=private_intent)

    result = await orchestrator._analyze_intent("Is Nav gay?", None, [])

    assert result.nav_concern is None
    assert result.privacy_intent == "private_information_request"
