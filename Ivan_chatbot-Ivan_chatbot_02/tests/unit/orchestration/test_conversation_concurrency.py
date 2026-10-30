"""Concurrency and row-level locking regression tests for conversation metadata updates."""

import asyncio
import uuid
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversation.service import ConversationContextService
from app.db.models import ConversationModel, GuestSessionModel


@pytest.fixture
async def create_test_conversation(test_engine):
    """Helper fixture to create an isolated conversation and clean it up after the test."""
    created_ids = []

    async def _create(initial_metadata=None):
        async with AsyncSession(test_engine, expire_on_commit=False) as session:
            service = ConversationContextService(session)
            session_id = f"sess_{uuid.uuid4().hex[:16]}"
            ctx = await service.create_conversation(
                session_id=session_id,
                metadata=initial_metadata or {}
            )
            await session.commit()
            created_ids.append(uuid.UUID(ctx.conversation_id))
            return ctx.conversation_id

    yield _create

    # Cleanup
    async with AsyncSession(test_engine) as session:
        for conv_id in created_ids:
            try:
                conv = await session.get(ConversationModel, conv_id)
                if conv:
                    await session.delete(conv)
                await session.commit()
            except Exception:
                await session.rollback()


@pytest.mark.asyncio
async def test_concurrent_metadata_updates_preserve_both_keys(test_engine, create_test_conversation):
    """Simulate two concurrent transactions updating different keys on the same conversation.

    Row-level locking (SELECT ... FOR UPDATE) ensures that neither update is lost.
    """
    conv_id = await create_test_conversation(initial_metadata={"base_key": "base_val"})

    async def task_one():
        async with AsyncSession(test_engine, expire_on_commit=False) as session1:
            service1 = ConversationContextService(session1)
            # Acquires row lock, waits a brief moment to interleave with task_two
            await service1.update_conversation_metadata(
                conv_id,
                metadata={"worker_a_key": "val_a"}
            )
            await asyncio.sleep(0.05)
            await session1.commit()

    async def task_two():
        # Small delay to ensure task_one acquires the row lock first
        await asyncio.sleep(0.01)
        async with AsyncSession(test_engine, expire_on_commit=False) as session2:
            service2 = ConversationContextService(session2)
            # Will wait on row lock until task_one commits, then read the refreshed row and merge
            await service2.update_conversation_metadata(
                conv_id,
                metadata={"worker_b_key": "val_b"}
            )
            await session2.commit()

    # Execute both concurrent updates
    await asyncio.gather(task_one(), task_two())

    # Verify both updates survived without data loss
    async with AsyncSession(test_engine, expire_on_commit=False) as verify_session:
        service = ConversationContextService(verify_session)
        context = await service.get_conversation_context(conv_id)

        meta = context.metadata
        assert meta.get("base_key") == "base_val", "Original metadata must be preserved"
        assert meta.get("worker_a_key") == "val_a", "Worker A update must be preserved"
        assert meta.get("worker_b_key") == "val_b", "Worker B update must be preserved"


@pytest.mark.asyncio
async def test_concurrent_nested_state_and_user_metadata_update(test_engine, create_test_conversation):
    """Simulate concurrent updates where one transaction updates unresolved_topic_state

    and another transaction updates unrelated user metadata.
    """
    conv_id = await create_test_conversation(initial_metadata={"tenant_id": 1001})

    async def update_state():
        async with AsyncSession(test_engine, expire_on_commit=False) as session1:
            service1 = ConversationContextService(session1)
            await service1.update_conversation_metadata(
                conv_id,
                metadata={
                    "unresolved_topic_state": {
                        "topic": "quantum cryptography",
                        "stage": "clarification_requested",
                        "clarification_requested": True
                    }
                }
            )
            await asyncio.sleep(0.04)
            await session1.commit()

    async def update_user_metadata():
        await asyncio.sleep(0.01)
        async with AsyncSession(test_engine, expire_on_commit=False) as session2:
            service2 = ConversationContextService(session2)
            await service2.update_conversation_metadata(
                conv_id,
                metadata={"lead_score": 92.5, "user_tier": "enterprise"}
            )
            await session2.commit()

    await asyncio.gather(update_state(), update_user_metadata())

    async with AsyncSession(test_engine, expire_on_commit=False) as verify_session:
        service = ConversationContextService(verify_session)
        context = await service.get_conversation_context(conv_id)

        meta = context.metadata
        assert meta.get("tenant_id") == 1001
        assert meta.get("lead_score") == 92.5
        assert meta.get("user_tier") == "enterprise"

        unresolved = meta.get("unresolved_topic_state", {})
        assert unresolved.get("topic") == "quantum cryptography"
        assert unresolved.get("clarification_requested") is True
        assert unresolved.get("stage") == "clarification_requested"


@pytest.mark.asyncio
async def test_separate_conversations_remain_isolated(test_engine, create_test_conversation):
    """Simultaneous updates to separate conversation IDs do not interfere with each other."""
    conv_a = await create_test_conversation(initial_metadata={"conv_name": "A"})
    conv_b = await create_test_conversation(initial_metadata={"conv_name": "B"})

    async def update_conv_a():
        async with AsyncSession(test_engine, expire_on_commit=False) as session_a:
            service_a = ConversationContextService(session_a)
            await service_a.update_conversation_metadata(conv_a, metadata={"data_a": 111})
            await session_a.commit()

    async def update_conv_b():
        async with AsyncSession(test_engine, expire_on_commit=False) as session_b:
            service_b = ConversationContextService(session_b)
            await service_b.update_conversation_metadata(conv_b, metadata={"data_b": 222})
            await session_b.commit()

    await asyncio.gather(update_conv_a(), update_conv_b())

    async with AsyncSession(test_engine, expire_on_commit=False) as verify_session:
        service = ConversationContextService(verify_session)
        ctx_a = await service.get_conversation_context(conv_a)
        ctx_b = await service.get_conversation_context(conv_b)

        assert ctx_a.metadata.get("conv_name") == "A"
        assert ctx_a.metadata.get("data_a") == 111
        assert "data_b" not in ctx_a.metadata

        assert ctx_b.metadata.get("conv_name") == "B"
        assert ctx_b.metadata.get("data_b") == 222
        assert "data_a" not in ctx_b.metadata


@pytest.mark.asyncio
async def test_transaction_rollback_preserves_original_metadata(test_engine, create_test_conversation):
    """If a transaction fails or rolls back, uncommitted metadata updates are discarded."""
    conv_id = await create_test_conversation(initial_metadata={"immutable_key": "initial_value"})

    async with AsyncSession(test_engine, expire_on_commit=False) as session:
        service = ConversationContextService(session)
        await service.update_conversation_metadata(
            conv_id,
            metadata={"aborted_key": "should_not_exist"}
        )
        # Explicit rollback before commit
        await session.rollback()

    async with AsyncSession(test_engine, expire_on_commit=False) as verify_session:
        service = ConversationContextService(verify_session)
        context = await service.get_conversation_context(conv_id)

        assert context.metadata.get("immutable_key") == "initial_value"
        assert "aborted_key" not in context.metadata
