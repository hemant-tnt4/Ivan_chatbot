import pytest
from app.context.schemas import (
    SystemContext,
    AssemblyMetadata,
    AssembledContext,
    LLMMessage,
    PromptResult
)


def test_system_context_empty():
    """Verify empty system context detection."""
    ctx = SystemContext()
    # Empty with default evidence_use_instructions should be considered empty
    assert ctx.is_empty() is True

    ctx = SystemContext(global_instructions="test")
    assert ctx.is_empty() is False

    # Only evidence_use_instructions (default) should be considered empty
    ctx = SystemContext(evidence_use_instructions="Custom instruction")
    assert ctx.is_empty() is True  # Only evidence_use_instructions


def test_system_context_combined_instructions():
    """Verify instruction combination."""
    ctx = SystemContext(
        global_instructions="Global rule",
        persona_instructions="Persona rule",
        guardrails="Safety rule"
    )
    combined = ctx.get_combined_instructions()
    assert "Global rule" in combined
    assert "Persona rule" in combined
    assert "Safety rule" in combined


def test_assembly_metadata_defaults():
    """Verify assembly metadata defaults."""
    meta = AssemblyMetadata()
    assert meta.total_tokens == 0
    assert meta.system_tokens == 0
    assert meta.conversation_tokens == 0
    assert meta.evidence_tokens == 0
    assert meta.messages_included == 0
    assert meta.messages_truncated == 0
    assert meta.budget_exceeded is False


def test_assembled_context_defaults():
    """Verify assembled context defaults."""
    ctx = AssembledContext()
    assert ctx.system_context is None
    assert ctx.conversation_context is None
    assert ctx.retrieved_evidence == []
    assert ctx.current_user_message is None
    assert ctx.has_conversation() is False
    assert ctx.has_evidence() is False
    assert ctx.has_system() is False


def test_assembled_context_with_evidence():
    """Verify evidence detection."""
    from app.retrieval.schemas import RetrievedEvidence

    ev = RetrievedEvidence(
        chunk_id="1",
        document_id="1",
        document_name="Test.md",
        content="Test content",
        source_type="FACTUAL",
        scope_type="shared",
        token_count=10,
        similarity_score=0.9
    )

    ctx = AssembledContext(retrieved_evidence=[ev])
    assert ctx.has_evidence() is True
    assert len(ctx.retrieved_evidence) == 1


def test_llm_message_schema():
    """Verify LLM message schema."""
    from app.conversation.schemas import MessageRole

    msg = LLMMessage(
        role=MessageRole.USER,
        content="Hello"
    )
    assert msg.role == MessageRole.USER
    assert msg.content == "Hello"
    assert msg.metadata == {}


def test_prompt_result_schema():
    """Verify prompt result schema."""
    from app.conversation.schemas import MessageRole

    messages = [
        LLMMessage(role=MessageRole.SYSTEM, content="System prompt"),
        LLMMessage(role=MessageRole.USER, content="User message")
    ]

    result = PromptResult(
        messages=messages,
        total_tokens=100,
        metadata=AssemblyMetadata()
    )
    assert len(result.messages) == 2
    assert result.total_tokens == 100
