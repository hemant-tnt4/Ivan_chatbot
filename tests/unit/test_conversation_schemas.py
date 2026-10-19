import pytest
from datetime import datetime
from app.conversation.schemas import MessageRole, Message, ConversationContext, ConversationSummary, ContextBudget


def test_message_role_enum():
    """Verify message role enum values."""
    assert MessageRole.SYSTEM.value == "system"
    assert MessageRole.USER.value == "user"
    assert MessageRole.ASSISTANT.value == "assistant"
    assert MessageRole.TOOL.value == "tool"


def test_message_schema():
    """Verify Message schema validation."""
    msg = Message(
        id="123",
        conversation_id="456",
        role=MessageRole.USER,
        content="Hello world",
        created_at=datetime.now()
    )
    assert msg.role == MessageRole.USER
    assert msg.content == "Hello world"
    assert msg.metadata == {}


def test_conversation_summary_schema():
    """Verify ConversationSummary schema validation."""
    summary = ConversationSummary(
        summary_text="Summary of conversation",
        covered_message_range=(0, 10),
        token_count=50
    )
    assert summary.summary_text == "Summary of conversation"
    assert summary.covered_message_range == (0, 10)
    assert summary.token_count == 50


def test_conversation_context_schema():
    """Verify ConversationContext schema validation."""
    ctx = ConversationContext(
        conversation_id="123",
        session_id="session-abc",
        user_id="user-123",
        recent_messages=[],
        token_count=100,
        available_budget=1900
    )
    assert ctx.conversation_id == "123"
    assert ctx.session_id == "session-abc"
    assert ctx.user_id == "user-123"
    assert ctx.token_count == 100
    assert ctx.available_budget == 1900


def test_context_budget_default():
    """Verify default context budget configuration."""
    budget = ContextBudget()
    assert budget.total_tokens == 8192
    assert budget.system_allocation == 1000
    assert budget.conversation_allocation == 2000
    assert budget.evidence_allocation == 3000
    assert budget.response_allocation == 2192


def test_context_budget_custom():
    """Verify custom context budget configuration."""
    budget = ContextBudget(
        total_tokens=16384,
        system_allocation=2000,
        conversation_allocation=4000,
        evidence_allocation=5000
    )
    assert budget.total_tokens == 16384
    assert budget.get_available_for_conversation() == 4000
    assert budget.get_available_for_evidence() == 5000


def test_context_budget_calculation():
    """Verify budget calculation methods."""
    budget = ContextBudget()
    assert budget.get_available_for_conversation() == 2000
    assert budget.get_available_for_evidence() == 3000
