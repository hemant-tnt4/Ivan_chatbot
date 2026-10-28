"""Regression tests for Bug 5 (Issue 2): Empty and Whitespace-only LLM Response Handling.

Verifies:
1. Empty and whitespace-only LLM responses do not count as successful generation.
2. In streaming mode (answer_stream), an empty LLM response does NOT fall back to a generic greeting
   ("I'm here to help. What problem are you solving today?").
3. Streaming mode yields an error event and PIPELINE_ERROR status (not SUCCESS).
4. Unary mode (answer) handles empty and whitespace-only responses as PIPELINE_ERROR with
   pipeline_metadata.error_stage="generation".
5. User-safe fallback behavior is preserved without exposing internal details, credentials, or exceptions.
"""
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.context.schemas import AssembledContext
from app.conversation.guest_sessions import GuestSession
from app.conversation.schemas import ConversationContext
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import (
    ValidationResult,
    ValidationSeverity,
    ValidationStatus,
    ValidationViolation,
)
from app.retrieval.schemas import RetrievalResult


@pytest.fixture
def mock_session():
    """Fixture providing a mock database session matching test_qa_orchestrator."""
    session = AsyncMock(spec=AsyncSession)
    query_result = MagicMock()
    query_result.scalars.return_value.all.return_value = ["SMAF Framework"]
    query_result.scalars.return_value.first.return_value = None
    session.execute.return_value = query_result
    return session


@pytest.fixture
def mock_intent_analyzer():
    analyzer = AsyncMock()
    analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="Explain system architecture",
        confidence=0.9
    ))
    return analyzer


@pytest.fixture
def mock_kb_router():
    router = MagicMock()
    router.route = MagicMock(return_value=RoutingDecision(
        knowledge_bases=["shared"],
        source_types=["FRAMEWORK"],
        confidence=0.9
    ))
    router.to_retrieval_query = MagicMock()
    return router


@pytest.fixture
def mock_retriever():
    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="Explain system architecture",
        evidence=[],
        total_found=0
    ))
    return retriever


@pytest.fixture
def mock_context_assembler():
    assembler = MagicMock()
    assembler.assemble = MagicMock(return_value=AssembledContext())
    return assembler


@pytest.fixture
def mock_conversation_service():
    service = AsyncMock()
    service.get_conversation_context = AsyncMock(return_value=None)
    service.append_message = AsyncMock()
    service.get_or_create_conversation_context = AsyncMock(
        side_effect=lambda session_id, contact_id=None, owner_session_hash=None: ConversationContext(
            conversation_id=str(uuid.uuid4()),
            session_id=session_id,
            contact_id=contact_id,
            owner_session_hash=owner_session_hash
        )
    )
    return service


@pytest.fixture
def mock_guest_session_service():
    service = AsyncMock()
    service.resolve = AsyncMock(return_value=GuestSession(
        session_id="opaque-session-token",
        token_hash="a" * 64,
        was_reissued=False
    ))
    return service


@pytest.fixture
def mock_user_memory_service():
    service = AsyncMock()
    service.remember_from_message = AsyncMock(return_value={})
    return service


# ============================================================================
# Streaming Mode (answer_stream) Tests
# ============================================================================

@pytest.mark.asyncio
async def test_streaming_empty_response_does_not_count_as_success(
    mock_session,
    mock_intent_analyzer,
    mock_kb_router,
    mock_retriever,
    mock_context_assembler,
    mock_conversation_service,
    mock_guest_session_service,
    mock_user_memory_service
):
    """Verify that empty response in answer_stream fails cleanly without generic greeting or SUCCESS status."""
    mock_generator = AsyncMock()

    # Empty generator yields 0 tokens
    async def empty_stream(*args, **kwargs):
        if False:
            yield ""

    mock_generator.stream = empty_stream
    mock_generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="",
        model="test-model",
        finish_reason="stop"
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_session,
        intent_analyzer=mock_intent_analyzer,
        kb_router=mock_kb_router,
        retriever=mock_retriever,
        context_assembler=mock_context_assembler,
        response_generator=mock_generator,
        conversation_service=mock_conversation_service,
        guest_session_service=mock_guest_session_service,
        user_memory_service=mock_user_memory_service
    )

    request = QARequest(question="Propose a phased technical integration plan for the first 30 days.")
    events = []
    async for event in orchestrator.answer_stream(request):
        events.append(event)

    done_events = [e for e in events if e.get("type") == "done"]
    error_events = [e for e in events if e.get("type") == "error"]

    assert len(done_events) == 1
    done = done_events[0]

    # 1. Must NOT be marked SUCCESS
    assert done.get("status") != QAStatus.SUCCESS.value
    assert done.get("status") == QAStatus.PIPELINE_ERROR.value

    # 2. Must NOT silently fall back to the generic greeting
    assert "What problem are you solving today?" not in done.get("answer", "")
    assert "I'm here to help" not in done.get("answer", "")

    # 3. Must yield an error event for client awareness
    assert len(error_events) >= 1

    # 4. Must provide a safe user-facing apology without leaking internals
    assert "apologize" in done.get("answer", "").lower() or "error" in done.get("answer", "").lower()
    assert "Traceback" not in done.get("answer", "")
    assert "OpenRouter" not in done.get("answer", "")


@pytest.mark.asyncio
async def test_streaming_whitespace_only_response_does_not_count_as_success(
    mock_session,
    mock_intent_analyzer,
    mock_kb_router,
    mock_retriever,
    mock_context_assembler,
    mock_conversation_service,
    mock_guest_session_service,
    mock_user_memory_service
):
    """Verify that whitespace-only stream in answer_stream is recognized as generation failure."""
    mock_generator = AsyncMock()

    async def whitespace_stream(*args, **kwargs):
        yield "   \n\t   "

    mock_generator.stream = whitespace_stream
    mock_generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="   ",
        model="test-model",
        finish_reason="stop"
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_session,
        intent_analyzer=mock_intent_analyzer,
        kb_router=mock_kb_router,
        retriever=mock_retriever,
        context_assembler=mock_context_assembler,
        response_generator=mock_generator,
        conversation_service=mock_conversation_service,
        guest_session_service=mock_guest_session_service,
        user_memory_service=mock_user_memory_service
    )

    request = QARequest(question="Explain webhook retries.")
    events = []
    async for event in orchestrator.answer_stream(request):
        events.append(event)

    done_events = [e for e in events if e.get("type") == "done"]
    assert len(done_events) == 1
    done = done_events[0]

    assert done.get("status") != QAStatus.SUCCESS.value
    assert done.get("status") == QAStatus.PIPELINE_ERROR.value
    assert "What problem are you solving today?" not in done.get("answer", "")


# ============================================================================
# Unary Mode (answer) Tests
# ============================================================================

@pytest.mark.asyncio
async def test_unary_empty_response_does_not_count_as_success(
    mock_session,
    mock_intent_analyzer,
    mock_kb_router,
    mock_retriever,
    mock_context_assembler,
    mock_conversation_service,
    mock_guest_session_service,
    mock_user_memory_service
):
    """Verify that empty response in answer() is marked PIPELINE_ERROR with error_stage='generation'."""
    mock_generator = AsyncMock()
    mock_generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="",
        model="test-model",
        finish_reason="stop"
    ))

    # Real validation orchestrator detects RESPONSE_EMPTY
    from app.response_validation.orchestrator import ResponseValidationOrchestrator
    orchestrator = ConversationQAOrchestrator(
        session=mock_session,
        intent_analyzer=mock_intent_analyzer,
        kb_router=mock_kb_router,
        retriever=mock_retriever,
        context_assembler=mock_context_assembler,
        response_generator=mock_generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conversation_service,
        guest_session_service=mock_guest_session_service,
        user_memory_service=mock_user_memory_service
    )

    request = QARequest(question="Give the technical integration plan.")
    response = await orchestrator.answer(request)

    # 1. Must NOT be SUCCESS
    assert response.status != QAStatus.SUCCESS
    assert response.status == QAStatus.PIPELINE_ERROR

    # 2. Must explicitly expose failure in metadata
    pipeline_meta = response.metadata.get("pipeline_metadata", {})
    assert pipeline_meta.get("error_stage") == "generation"
    assert "Empty" in pipeline_meta.get("error_message", "")

    # 3. Must be user-safe apology, not exposing internals or false greeting
    assert "What problem are you solving today?" not in response.answer
    assert "apologize" in response.answer.lower()
    assert "Traceback" not in response.answer


@pytest.mark.asyncio
async def test_unary_whitespace_response_does_not_count_as_success(
    mock_session,
    mock_intent_analyzer,
    mock_kb_router,
    mock_retriever,
    mock_context_assembler,
    mock_conversation_service,
    mock_guest_session_service,
    mock_user_memory_service
):
    """Verify that whitespace-only response in answer() is treated as generation failure."""
    mock_generator = AsyncMock()
    mock_generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="   \n\n\t   ",
        model="test-model",
        finish_reason="stop"
    ))

    from app.response_validation.orchestrator import ResponseValidationOrchestrator
    orchestrator = ConversationQAOrchestrator(
        session=mock_session,
        intent_analyzer=mock_intent_analyzer,
        kb_router=mock_kb_router,
        retriever=mock_retriever,
        context_assembler=mock_context_assembler,
        response_generator=mock_generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conversation_service,
        guest_session_service=mock_guest_session_service,
        user_memory_service=mock_user_memory_service
    )

    request = QARequest(question="Explain API endpoints.")
    response = await orchestrator.answer(request)

    assert response.status != QAStatus.SUCCESS
    assert response.status == QAStatus.PIPELINE_ERROR
    pipeline_meta = response.metadata.get("pipeline_metadata", {})
    assert pipeline_meta.get("error_stage") == "generation"
    assert "What problem are you solving today?" not in response.answer
