from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.conversation.guest_sessions import GuestSession
from app.intelligence.schemas import IntentResult, IntentType
from app.orchestration import qa_orchestrator as qa_module
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest


@pytest.fixture
def context():
    return ConversationContext(
        conversation_id="conversation-1",
        session_id="session-1",
        recent_messages=[],
        metadata={},
    )


def make_orchestrator(monkeypatch, context, intent_type=IntentType.CONVERSATIONAL):
    orchestrator = object.__new__(ConversationQAOrchestrator)
    orchestrator.guest_session_service = SimpleNamespace(
        resolve=AsyncMock(return_value=GuestSession(
            session_id="session-1", token_hash="a" * 64, was_reissued=False
        ))
    )
    orchestrator._load_conversation_context = AsyncMock(return_value=context)
    orchestrator._handle_chat_email_otp = AsyncMock(return_value=None)
    orchestrator.context_manager = SimpleNamespace(process_user_turn=AsyncMock(return_value=[]))
    orchestrator.fact_ledger_service = SimpleNamespace(get_facts_for_conversation=AsyncMock(return_value=[]))
    orchestrator.user_memory_service = SimpleNamespace(remember_from_message=AsyncMock(return_value={}))
    orchestrator.session = SimpleNamespace(execute=AsyncMock(side_effect=RuntimeError("stop after state update")))
    orchestrator._analyze_intent = AsyncMock(return_value=IntentResult(
        intent_type=intent_type, query="test", confidence=1.0
    ))
    orchestrator._persist_conversation = AsyncMock()
    repository = SimpleNamespace(list_knowledge_bases=AsyncMock(return_value=[]))
    monkeypatch.setattr(qa_module, "DocumentRepository", lambda _session: repository)
    return orchestrator


@pytest.mark.asyncio
async def test_greeting_does_not_establish_topic(monkeypatch, context):
    orchestrator = make_orchestrator(monkeypatch, context)
    await orchestrator.answer(QARequest(question="Hi", request_id="req-1"))

    assert context.metadata.get("substantive_turn_count", 0) == 0
    assert "first_user_message" not in context.metadata


@pytest.mark.asyncio
async def test_recap_after_greeting_is_deterministic_in_answer_and_stream(monkeypatch):
    for streaming in (False, True):
        context = ConversationContext(
            conversation_id="conversation-1",
            session_id="session-1",
            recent_messages=[Message(
                id="greeting", conversation_id="conversation-1", role=MessageRole.USER,
                content="Hi", created_at="2026-01-01T00:00:00"
            )],
            metadata={},
        )
        orchestrator = make_orchestrator(monkeypatch, context)
        request = QARequest(question="what were we discussing about?", request_id="req-2")

        if streaming:
            events = [event async for event in orchestrator.answer_stream(request)]
            assert [event["type"] for event in events] == ["token", "done"]
            assert all(event.get("answer", event.get("token")) == orchestrator._FRESH_SESSION_RECAP_RESPONSE for event in events)
        else:
            response = await orchestrator.answer(request)
            assert response.answer == orchestrator._FRESH_SESSION_RECAP_RESPONSE
        assert orchestrator._persist_conversation.await_count == 1
        assert orchestrator.session.execute.await_count == 0
        assert orchestrator._analyze_intent.await_count == 1


@pytest.mark.asyncio
async def test_first_turn_recap_is_deterministic(monkeypatch, context):
    orchestrator = make_orchestrator(monkeypatch, context)
    response = await orchestrator.answer(QARequest(question="what were we talking about?", request_id="req-3"))

    assert response.answer == orchestrator._FRESH_SESSION_RECAP_RESPONSE
    assert orchestrator.session.execute.await_count == 0


async def test_substantive_turn_becomes_conversation_opening(monkeypatch, context):
    orchestrator = make_orchestrator(monkeypatch, context, IntentType.INFORMATIONAL)
    context.recent_messages = [Message(
        id="greeting", conversation_id="conversation-1", role=MessageRole.USER,
        content="Hi", created_at="2026-01-01T00:00:00"
    )]
    question = "How do we fix our AI yield crisis?"
    # The mock DB failure occurs downstream, after intent handling has updated session state.
    await orchestrator.answer(QARequest(question=question, request_id="req-4"))

    assert context.metadata["substantive_turn_count"] == 1
    assert context.metadata["first_user_message"] == question


def test_prompt_builder_fallback_ignores_greeting_prior_user_messages():
    context = ConversationContext(
        conversation_id="conversation-1",
        session_id="session-1",
        recent_messages=[
            Message(id="greeting", conversation_id="conversation-1", role=MessageRole.USER,
                    content="Hi", created_at="2026-01-01T00:00:00"),
            Message(id="assistant", conversation_id="conversation-1", role=MessageRole.ASSISTANT,
                    content="What are you working on?", created_at="2026-01-01T00:00:01"),
            Message(id="topic", conversation_id="conversation-1", role=MessageRole.USER,
                    content="How do we improve AI yield?", created_at="2026-01-01T00:00:02"),
        ],
        metadata={},
    )
    prompt = ResponsePromptBuilder(ivan_prompt="Ivan")._build_current_user_message(
        ResponseGenerationRequest(
            current_user_message="What did we discuss?",
            conversation_context=context,
        )
    ).content

    assert "The user's very first question in this conversation was: \"How do we improve AI yield?\"." in prompt
    assert "was: \"Hi\"." not in prompt
