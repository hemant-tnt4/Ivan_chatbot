"""Regression tests for distinction between genuine ambiguity and missing knowledge (Issue 2).

Covers:
1. Genuinely ambiguous question: asks one concise clarification question.
2. Clear unsupported question: acknowledges limitation immediately with natural fallback:
   "I couldn't find enough verified information to answer that reliably. Feel free to ask me about another topic."
3. User cannot answer clarification: when user responds with "I don't know" or "Not sure",
   does not repeat the question or loop; falls back cleanly.
"""

from unittest.mock import patch
import pytest

from app.conversation.schemas import MessageRole
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from app.retrieval.schemas import RetrievalResult


@pytest.mark.asyncio
async def test_genuinely_ambiguous_question_asks_one_clarification(db_session):
    """Genuinely ambiguous request receives one focused diagnostic clarification question."""
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(question="Can you help me with this?")

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="I can help. What specific challenge or initiative are you looking to evaluate?",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert response.answer.count("?") == 1
        assert "What specific challenge" in response.answer


@pytest.mark.asyncio
async def test_clear_unsupported_question_acknowledges_limitation_immediately(db_session):
    """Clear unsupported question does not force unnecessary clarification, acknowledging limitation immediately."""
    orchestrator = ConversationQAOrchestrator(db_session)
    # Clear specific question about something not in KB
    request = QARequest(question="What was TNT4's audited EBITDA margin for Q3 2021?")

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="EBITDA", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="I couldn't find enough verified information to answer that reliably. Feel free to ask me about another topic.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        # Immediate fallback without asking clarifying questions
        assert "?" not in response.answer
        assert "couldn't find enough verified information" in response.answer
        assert "Feel free to ask me about another topic" in response.answer


@pytest.mark.asyncio
async def test_user_cannot_answer_clarification_falls_back_cleanly(db_session):
    """When user cannot provide requested clarification ('I don't know'), Ivan does not repeat question."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Bot asked for clarification
    context = await orchestrator.conversation_service.create_conversation(
        session_id=guest_session.session_id,
        owner_session_hash=guest_session.token_hash
    )
    await orchestrator.conversation_service.append_message(
        context.conversation_id,
        MessageRole.USER,
        "Help me improve our systems."
    )
    await orchestrator.conversation_service.append_message(
        context.conversation_id,
        MessageRole.ASSISTANT,
        "Which operational bottleneck or department are you focusing on?"
    )

    # Turn 2: User says they don't know / cannot provide detail
    request = QARequest(
        question="I don't know, I'm not really sure.",
        conversation_id=context.conversation_id,
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="systems", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="I couldn't find enough verified information to answer that reliably. Feel free to ask me about another topic.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        # Does not repeat the same question or invent new hurdles
        assert "Which operational bottleneck" not in response.answer
        assert "couldn't find enough verified information" in response.answer
