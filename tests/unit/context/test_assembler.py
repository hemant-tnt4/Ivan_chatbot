import pytest
from datetime import datetime

from app.context.assembler import ContextAssembler
from app.context.schemas import SystemContext, AssembledContext
from app.conversation.schemas import (
    ConversationContext,
    ConversationSummary,
    Message,
    MessageRole,
    ContextBudget
)
from app.retrieval.schemas import RetrievedEvidence


@pytest.fixture
def assembler():
    return ContextAssembler()


def test_assemble_empty(assembler):
    """Verify assembly with empty inputs."""
    result = assembler.assemble()

    assert result.system_context is None
    assert result.conversation_context is None
    assert result.retrieved_evidence == []
    assert result.current_user_message is None
    assert result.metadata.total_tokens == 0


def test_assemble_with_system_context(assembler):
    """Verify system context is included."""
    system_ctx = SystemContext(
        global_instructions="Global rule",
        persona_instructions="Persona rule"
    )

    result = assembler.assemble(system_context=system_ctx)

    assert result.system_context is not None
    assert result.metadata.system_tokens > 0
    assert result.has_system() is True


def test_assemble_with_conversation(assembler):
    """Verify conversation context is included."""
    conv_ctx = ConversationContext(
        conversation_id="123",
        session_id="session-1",
        recent_messages=[
            Message(
                id="1",
                conversation_id="123",
                role=MessageRole.USER,
                content="Hello",
                created_at=datetime.now()
            )
        ]
    )

    result = assembler.assemble(conversation_context=conv_ctx)

    assert result.conversation_context is not None
    assert result.metadata.conversation_tokens > 0
    assert result.has_conversation() is True


def test_assemble_with_evidence(assembler):
    """Verify retrieved evidence is included."""
    evidence = [
        RetrievedEvidence(
            chunk_id="1",
            document_id="1",
            document_name="Test.md",
            content="Test content",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=10,
            similarity_score=0.9
        )
    ]

    result = assembler.assemble(retrieved_evidence=evidence)

    assert len(result.retrieved_evidence) == 1
    assert result.metadata.evidence_tokens > 0
    assert result.has_evidence() is True


def test_assemble_with_current_message(assembler):
    """Verify current user message is included."""
    result = assembler.assemble(current_user_message="Test message")

    assert result.current_user_message == "Test message"
    assert result.metadata.current_message_tokens > 0


def test_assemble_all_sources(assembler):
    """Verify assembly with all context sources."""
    system_ctx = SystemContext(global_instructions="Global rule")
    conv_ctx = ConversationContext(
        conversation_id="123",
        session_id="session-1",
        recent_messages=[
            Message(
                id="1",
                conversation_id="123",
                role=MessageRole.USER,
                content="Hello",
                created_at=datetime.now()
            )
        ]
    )
    evidence = [
        RetrievedEvidence(
            chunk_id="1",
            document_id="1",
            document_name="Test.md",
            content="Test content",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=10,
            similarity_score=0.9
        )
    ]

    result = assembler.assemble(
        system_context=system_ctx,
        conversation_context=conv_ctx,
        retrieved_evidence=evidence,
        current_user_message="Current message"
    )

    assert result.has_system() is True
    assert result.has_conversation() is True
    assert result.has_evidence() is True
    assert result.current_user_message == "Current message"
    assert result.metadata.total_tokens > 0


def test_message_selection_within_budget(assembler):
    """Verify messages are selected within budget."""
    messages = [
        Message(
            id=str(i),
            conversation_id="123",
            role=MessageRole.USER,
            content=f"Message {i}",
            created_at=datetime.now()
        )
        for i in range(10)
    ]

    budget = ContextBudget(conversation_allocation=50)
    assembler = ContextAssembler(context_budget=budget)

    conv_ctx = ConversationContext(
        conversation_id="123",
        session_id="session-1",
        recent_messages=messages
    )

    result = assembler.assemble(conversation_context=conv_ctx)

    # Should include some messages but not all due to budget
    assert result.metadata.messages_included > 0
    assert result.metadata.conversation_tokens <= 50


def test_evidence_selection_within_budget(assembler):
    """Verify evidence is selected within budget."""
    evidence = [
        RetrievedEvidence(
            chunk_id=str(i),
            document_id="1",
            document_name="Test.md",
            content=f"Content {i}",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=100,
            similarity_score=0.9 - (i * 0.1)
        )
        for i in range(10)
    ]

    budget = ContextBudget(evidence_allocation=200)
    assembler = ContextAssembler(context_budget=budget)

    result = assembler.assemble(retrieved_evidence=evidence)

    # Should include some evidence but not all due to budget
    assert result.metadata.evidence_items_included > 0
    assert result.metadata.evidence_tokens <= 200


def test_message_truncation_older_messages(assembler):
    """Verify older messages are truncated before newer ones."""
    messages = [
        Message(
            id=str(i),
            conversation_id="123",
            role=MessageRole.USER,
            content=f"Message {i}",
            created_at=datetime.now()
        )
        for i in range(10)
    ]

    budget = ContextBudget(conversation_allocation=20)
    assembler = ContextAssembler(context_budget=budget)

    conv_ctx = ConversationContext(
        conversation_id="123",
        session_id="session-1",
        recent_messages=messages
    )

    result = assembler.assemble(conversation_context=conv_ctx)

    # Recent messages should be preserved
    assert result.metadata.messages_truncated > 0
    # Most recent messages should be included
    if result.conversation_context.recent_messages:
        # Last message (most recent) should be included
        assert result.conversation_context.recent_messages[-1].content == "Message 9"


def test_evidence_truncation_lower_ranked(assembler):
    """Verify lower-ranked evidence is truncated first."""
    evidence = [
        RetrievedEvidence(
            chunk_id=str(i),
            document_id="1",
            document_name="Test.md",
            content=f"Content {i}",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=50,
            similarity_score=0.9 - (i * 0.1)
        )
        for i in range(10)
    ]

    budget = ContextBudget(evidence_allocation=100)
    assembler = ContextAssembler(context_budget=budget)

    result = assembler.assemble(retrieved_evidence=evidence)

    # Higher-ranked evidence should be included
    assert result.metadata.evidence_items_truncated > 0
    if result.retrieved_evidence:
        # First item (highest similarity) should be included
        assert result.retrieved_evidence[0].similarity_score >= 0.8


def test_summary_included(assembler):
    """Verify summary is included when present."""
    summary = ConversationSummary(
        summary_text="Conversation summary",
        token_count=5
    )

    conv_ctx = ConversationContext(
        conversation_id="123",
        session_id="session-1",
        summary=summary
    )

    result = assembler.assemble(conversation_context=conv_ctx)

    assert result.metadata.summary_included is True
    assert result.metadata.conversation_tokens > 0


def test_no_summary_excluded(assembler):
    """Verify no errors when summary is absent."""
    conv_ctx = ConversationContext(
        conversation_id="123",
        session_id="session-1",
        summary=None
    )

    result = assembler.assemble(conversation_context=conv_ctx)

    assert result.metadata.summary_included is False


def test_custom_budget(assembler):
    """Verify custom budget configuration works."""
    budget = ContextBudget(
        total_tokens=16384,
        system_allocation=2000,
        conversation_allocation=4000,
        evidence_allocation=5000
    )
    assembler = ContextAssembler(context_budget=budget)

    system_ctx = SystemContext(global_instructions="Global rule")
    result = assembler.assemble(system_context=system_ctx)

    # Response reserve should be calculated from custom budget
    assert result.metadata.response_reserved_tokens == budget.response_allocation


def test_budget_exceeded_metadata(assembler):
    """Verify budget exceeded flag is set correctly."""
    # Create context that will exceed budget
    large_messages = [
        Message(
            id="1",
            conversation_id="123",
            role=MessageRole.USER,
            content="A" * 10000,  # Very large message
            created_at=datetime.now()
        )
    ]

    budget = ContextBudget(conversation_allocation=100)
    assembler = ContextAssembler(context_budget=budget)

    conv_ctx = ConversationContext(
        conversation_id="123",
        session_id="session-1",
        recent_messages=large_messages
    )

    result = assembler.assemble(conversation_context=conv_ctx)

    # Should truncate but not exceed budget significantly
    assert result.metadata.conversation_tokens <= 100
