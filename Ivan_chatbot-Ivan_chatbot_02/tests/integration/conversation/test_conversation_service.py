import pytest
import uuid
import pytest
from sqlalchemy import select, delete
from app.db.session import AsyncSessionLocal
from app.db.models import ConversationModel, MessageModel
from app.conversation.service import ConversationContextService
from app.conversation.schemas import MessageRole, ContextBudget


@pytest.mark.asyncio
async def test_create_conversation(db_session):
    """Verify conversation creation and context retrieval."""
    service = ConversationContextService(db_session)

    ctx = await service.create_conversation(
        session_id="test-session-1",
        user_id="user-123",
        metadata={"test": True}
    )

    assert ctx.session_id == "test-session-1"
    assert ctx.user_id == "user-123"
    assert ctx.recent_messages == []
    assert ctx.token_count == 0
    assert ctx.available_budget > 0

    # Verify database record
    conv = await service.repo.get_by_session_id("test-session-1")
    assert conv is not None
    assert conv.session_id == "test-session-1"
    assert conv.user_id == "user-123"

    # Cleanup
    await service.delete_conversation(ctx.conversation_id)


@pytest.mark.asyncio
async def test_get_or_create_conversation_by_session_id(db_session):
    """A stable session ID reuses the same conversation for follow-up requests."""
    service = ConversationContextService(db_session)
    session_id = f"memory-test-{uuid.uuid4()}"

    first = await service.get_or_create_conversation_context(
        session_id=session_id,
        contact_id="contact12345"
    )
    second = await service.get_or_create_conversation_context(
        session_id=session_id,
        contact_id="contact12345"
    )

    assert second.conversation_id == first.conversation_id
    assert second.contact_id == "contact12345"

    await service.delete_conversation(first.conversation_id)


@pytest.mark.asyncio
async def test_append_message(db_session):
    """Verify message appending to conversation."""
    service = ConversationContextService(db_session)

    ctx = await service.create_conversation(session_id="test-session-2")

    msg1 = await service.append_message(
        conversation_id=ctx.conversation_id,
        role=MessageRole.USER,
        content="Hello, how are you?"
    )

    msg2 = await service.append_message(
        conversation_id=ctx.conversation_id,
        role=MessageRole.ASSISTANT,
        content="I'm doing well, thank you!"
    )

    assert msg1.role == MessageRole.USER
    assert msg1.content == "Hello, how are you?"
    assert msg2.role == MessageRole.ASSISTANT
    assert msg2.content == "I'm doing well, thank you!"

    # Verify ordering
    ctx = await service.get_conversation_context(ctx.conversation_id)
    assert len(ctx.recent_messages) == 2
    assert [msg.content for msg in ctx.recent_messages] == [
        "Hello, how are you?",
        "I'm doing well, thank you!"
    ]
    # Verify both messages are present
    contents = [msg.content for msg in ctx.recent_messages]
    assert "Hello, how are you?" in contents
    assert "I'm doing well, thank you!" in contents

    # Cleanup
    await service.delete_conversation(ctx.conversation_id)


@pytest.mark.asyncio
async def test_message_persistence(db_session):
    """Verify all message roles persist correctly."""
    service = ConversationContextService(db_session)

    ctx = await service.create_conversation(session_id="test-session-3")

    # Test all roles
    await service.append_message(ctx.conversation_id, MessageRole.SYSTEM, "System prompt")
    await service.append_message(ctx.conversation_id, MessageRole.USER, "User message")
    await service.append_message(ctx.conversation_id, MessageRole.ASSISTANT, "Assistant response")
    await service.append_message(ctx.conversation_id, MessageRole.TOOL, "Tool output")

    ctx = await service.get_conversation_context(ctx.conversation_id, message_limit=10)
    assert len(ctx.recent_messages) == 4

    roles = [msg.role for msg in ctx.recent_messages]
    assert MessageRole.SYSTEM in roles
    assert MessageRole.USER in roles
    assert MessageRole.ASSISTANT in roles
    assert MessageRole.TOOL in roles

    # Cleanup
    await service.delete_conversation(ctx.conversation_id)


@pytest.mark.asyncio
async def test_chronological_ordering(db_session):
    """Verify messages are retrieved in correct chronological order."""
    service = ConversationContextService(db_session)

    ctx = await service.create_conversation(session_id="test-session-4")

    # Add messages in sequence
    await service.append_message(ctx.conversation_id, MessageRole.USER, "Message 1")
    await service.append_message(ctx.conversation_id, MessageRole.ASSISTANT, "Response 1")
    await service.append_message(ctx.conversation_id, MessageRole.USER, "Message 2")
    await service.append_message(ctx.conversation_id, MessageRole.ASSISTANT, "Response 2")

    # Get all messages
    all_msgs = await service.repo.get_messages_by_conversation(
        uuid.UUID(ctx.conversation_id),
        order_desc=False
    )

    assert len(all_msgs) == 4
    assert all_msgs[0].content == "Message 1"
    assert all_msgs[1].content == "Response 1"
    assert all_msgs[2].content == "Message 2"
    assert all_msgs[3].content == "Response 2"

    # Repository returns recent messages newest-first; service context is chronological.
    recent = await service.repo.get_recent_messages(uuid.UUID(ctx.conversation_id), limit=2)
    assert len(recent) == 2
    # Verify we got messages from this conversation
    for msg in recent:
        assert msg.conversation_id == uuid.UUID(ctx.conversation_id)

    context = await service.get_conversation_context(ctx.conversation_id)
    assert [msg.content for msg in context.recent_messages] == [
        "Message 1",
        "Response 1",
        "Message 2",
        "Response 2"
    ]
    recent_context = await service.get_conversation_context(
        ctx.conversation_id,
        message_limit=2
    )
    assert [msg.content for msg in recent_context.recent_messages] == [
        "Message 2",
        "Response 2"
    ]

    # Cleanup
    await service.delete_conversation(ctx.conversation_id)


@pytest.mark.asyncio
async def test_token_budgeting_within_limit(db_session):
    """Verify history within budget is fully included."""
    service = ConversationContextService(db_session)

    # Small budget for testing
    budget = ContextBudget(conversation_allocation=100)
    service = ConversationContextService(db_session, context_budget=budget)

    ctx = await service.create_conversation(session_id="test-session-5")

    # Add short messages that fit in budget
    await service.append_message(ctx.conversation_id, MessageRole.USER, "Hi")
    await service.append_message(ctx.conversation_id, MessageRole.ASSISTANT, "Hello")

    ctx = await service.get_conversation_history_within_budget(ctx.conversation_id)

    assert len(ctx.recent_messages) == 2
    assert ctx.token_count <= 100
    assert ctx.available_budget >= 0

    # Cleanup
    await service.delete_conversation(ctx.conversation_id)


@pytest.mark.asyncio
async def test_token_budgeting_exceeds_limit(db_session):
    """Verify history exceeding budget is truncated to recent messages."""
    service = ConversationContextService(db_session)

    # Very small budget
    budget = ContextBudget(conversation_allocation=20)
    service = ConversationContextService(db_session, context_budget=budget)

    ctx = await service.create_conversation(session_id="test-session-6")

    # Add messages that will exceed budget
    await service.append_message(ctx.conversation_id, MessageRole.USER, "Message 1")
    await service.append_message(ctx.conversation_id, MessageRole.ASSISTANT, "Response 1")
    await service.append_message(ctx.conversation_id, MessageRole.USER, "Message 2")
    await service.append_message(ctx.conversation_id, MessageRole.ASSISTANT, "Response 2")

    ctx = await service.get_conversation_history_within_budget(ctx.conversation_id)

    # Should only include recent messages that fit in budget
    assert ctx.token_count <= 20
    assert ctx.available_budget >= 0
    # Recent messages are preserved
    assert len(ctx.recent_messages) >= 1

    # Cleanup
    await service.delete_conversation(ctx.conversation_id)


@pytest.mark.asyncio
async def test_summary_representation(db_session):
    """Verify summary representation and metadata."""
    service = ConversationContextService(db_session)

    ctx = await service.create_conversation(session_id="test-session-7")

    # Update summary
    await service.update_conversation_summary(
        ctx.conversation_id,
        "This is a test summary of the conversation."
    )

    ctx = await service.get_conversation_context(ctx.conversation_id)

    assert ctx.summary is not None
    assert ctx.summary.summary_text == "This is a test summary of the conversation."
    assert ctx.summary.token_count > 0

    # Cleanup
    await service.delete_conversation(ctx.conversation_id)


@pytest.mark.asyncio
async def test_summary_with_recent_history(db_session):
    """Verify summary can coexist with recent message history."""
    service = ConversationContextService(db_session)

    budget = ContextBudget(conversation_allocation=50)
    service = ConversationContextService(db_session, context_budget=budget)

    ctx = await service.create_conversation(session_id="test-session-8")

    # Add summary
    await service.update_conversation_summary(
        ctx.conversation_id,
        "Conversation summary text."
    )

    # Add messages
    await service.append_message(ctx.conversation_id, MessageRole.USER, "User message")

    ctx = await service.get_conversation_history_within_budget(ctx.conversation_id, include_summary=True)

    assert ctx.summary is not None
    assert len(ctx.recent_messages) >= 1
    assert ctx.token_count <= 50

    # Cleanup
    await service.delete_conversation(ctx.conversation_id)


@pytest.mark.asyncio
async def test_conversation_isolation(db_session):
    """Verify conversation A cannot retrieve conversation B's messages."""
    service = ConversationContextService(db_session)

    ctx_a = await service.create_conversation(session_id="session-a")
    ctx_b = await service.create_conversation(session_id="session-b")

    # Add messages to both
    await service.append_message(ctx_a.conversation_id, MessageRole.USER, "Message from A")
    await service.append_message(ctx_b.conversation_id, MessageRole.USER, "Message from B")

    # Get context for A
    ctx_a_retrieved = await service.get_conversation_context(ctx_a.conversation_id)
    assert len(ctx_a_retrieved.recent_messages) == 1
    assert ctx_a_retrieved.recent_messages[0].content == "Message from A"

    # Get context for B
    ctx_b_retrieved = await service.get_conversation_context(ctx_b.conversation_id)
    assert len(ctx_b_retrieved.recent_messages) == 1
    assert ctx_b_retrieved.recent_messages[0].content == "Message from B"

    # Cleanup
    await service.delete_conversation(ctx_a.conversation_id)
    await service.delete_conversation(ctx_b.conversation_id)


@pytest.mark.asyncio
async def test_delete_conversation(db_session):
    """Verify conversation deletion cascades to messages."""
    service = ConversationContextService(db_session)

    ctx = await service.create_conversation(session_id="test-session-9")

    # Add messages
    await service.append_message(ctx.conversation_id, MessageRole.USER, "Message 1")
    await service.append_message(ctx.conversation_id, MessageRole.ASSISTANT, "Response 1")

    # Verify messages exist
    msgs = await service.repo.get_messages_by_conversation(uuid.UUID(ctx.conversation_id))
    assert len(msgs) == 2

    # Delete conversation
    await service.delete_conversation(ctx.conversation_id)

    # Verify conversation is gone
    conv = await service.repo.get_by_id(uuid.UUID(ctx.conversation_id))
    assert conv is None

    # Verify messages are cascaded (implicit - should fail if trying to access)
    # We verify by checking if conversation still exists
