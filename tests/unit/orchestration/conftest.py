"""Orchestration unit test fixtures.

Provides offline in-memory fixtures for unit tests in tests/unit/orchestration/
that test conversational policies, prompts, guardrails, and orchestration logic
without requiring a live PostgreSQL instance.

The 3 database integration test files:
- test_conversation_concurrency.py
- test_appointment_intent_regression.py
- test_chat_appointment_integration.py
are strictly excluded and continue to use the real PostgreSQL engine and session.
"""

from datetime import datetime, timezone
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversation.guest_sessions import GuestSession, GuestSessionService
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.conversation.service import ConversationContextService
from app.conversation.user_memory import UserMemoryService
from app.db.models import AppointmentModel, ConversationModel
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator


REAL_DATABASE_TEST_FILES = {
    "test_conversation_concurrency.py",
    "test_appointment_intent_regression.py",
    "test_chat_appointment_integration.py",
}


class InMemoryConversationService:
    def __init__(self):
        self.conversations = {}
        self.messages = {}

    async def create_conversation(
        self, session_id, user_id=None, contact_id=None, metadata=None, owner_session_hash=None
    ):
        cid = str(uuid.uuid4())
        self.conversations[cid] = {
            "conversation_id": cid,
            "session_id": session_id,
            "user_id": user_id,
            "contact_id": contact_id,
            "owner_session_hash": owner_session_hash,
            "metadata": dict(metadata or {}),
        }
        self.messages[cid] = []
        return ConversationContext(
            conversation_id=cid,
            session_id=session_id,
            user_id=user_id,
            contact_id=contact_id,
            owner_session_hash=owner_session_hash,
            recent_messages=[],
            metadata=dict(metadata or {}),
        )

    async def get_or_create_conversation_context(
        self, session_id, contact_id=None, owner_session_hash=None
    ):
        for cid, conv in self.conversations.items():
            if conv["session_id"] == session_id:
                return await self.get_conversation_context(cid)
        return await self.create_conversation(
            session_id=session_id, contact_id=contact_id, owner_session_hash=owner_session_hash
        )

    async def get_conversation_context(self, conversation_id, **kwargs):
        cid_str = str(conversation_id)
        conv = self.conversations.get(cid_str)
        if not conv:
            return None
        return ConversationContext(
            conversation_id=cid_str,
            session_id=conv["session_id"],
            user_id=conv.get("user_id"),
            contact_id=conv.get("contact_id"),
            owner_session_hash=conv.get("owner_session_hash"),
            recent_messages=list(self.messages.get(cid_str, [])),
            metadata=dict(conv.get("metadata", {})),
        )

    async def append_message(self, conversation_id, role, content, metadata=None, **kwargs):
        cid_str = str(conversation_id)
        msg = Message(
            id=str(uuid.uuid4()),
            conversation_id=cid_str,
            role=role if isinstance(role, MessageRole) else MessageRole(role),
            content=content,
            metadata=dict(metadata or {}),
            created_at=datetime.now(timezone.utc),
        )
        self.messages.setdefault(cid_str, []).append(msg)
        return msg

    async def update_conversation_metadata(self, conversation_id, metadata, **kwargs):
        cid_str = str(conversation_id)
        if cid_str in self.conversations:
            self.conversations[cid_str]["metadata"].update(metadata)


class InMemoryGuestSessionService:
    def __init__(self):
        self.sessions = {}

    async def resolve(self, session_id=None, **kwargs):
        sid = session_id or str(uuid.uuid4())
        thash = self.sessions.setdefault(sid, "a" * 64)
        return GuestSession(session_id=sid, token_hash=thash, was_reissued=False)


class InMemoryUserMemoryService:
    def __init__(self):
        self.memory = {}

    async def remember_from_message(self, token_hash, message, user_id=None):
        return dict(self.memory.get(token_hash, {}))

    async def remember_facts(self, token_hash, facts, user_id=None):
        if token_hash not in self.memory:
            self.memory[token_hash] = {}
        self.memory[token_hash].update(facts)
        return dict(self.memory[token_hash])

    async def get_facts(self, token_hash, user_id=None):
        return dict(self.memory.get(token_hash, {}))


class MockDatabaseSession:
    """Mock AsyncSession for offline unit tests."""

    def __init__(self):
        self.appointments = {}

    def add(self, obj):
        if isinstance(obj, AppointmentModel):
            cid = str(obj.conversation_id)
            self.appointments.setdefault(cid, []).append(obj)

    async def flush(self):
        pass

    async def commit(self):
        pass

    async def rollback(self):
        pass

    async def get(self, entity_cls, ident, **kwargs):
        if entity_cls is ConversationModel or getattr(entity_cls, "__name__", "") == "ConversationModel":
            return MagicMock(id=ident, session_id="test_sess")
        if entity_cls is AppointmentModel or getattr(entity_cls, "__name__", "") == "AppointmentModel":
            for b_list in self.appointments.values():
                for b in b_list:
                    if str(b.id) == str(ident):
                        return b
            all_b = [b for b_list in self.appointments.values() for b in b_list]
            return all_b[-1] if all_b else None
        return None

    async def execute(self, statement, *args, **kwargs):
        stmt_str = str(statement).lower()
        res = MagicMock()

        if "appointments" in stmt_str:
            all_b = []
            for b_list in self.appointments.values():
                all_b.extend(b_list)
            res.scalars.return_value.first.return_value = all_b[-1] if all_b else None
            res.scalars.return_value.all.return_value = all_b
            res.scalar_one_or_none.return_value = all_b[-1] if all_b else None
            return res

        if "conversations" in stmt_str:
            mock_conv = MagicMock(id=uuid.uuid4(), session_id="test_sess")
            res.scalar_one_or_none.return_value = mock_conv
            res.scalars.return_value.first.return_value = mock_conv
            return res

        if "knowledge_base" in stmt_str:
            res.scalars.return_value.all.return_value = [
                "Nav Persona", "Governance Framework", "SMAF Framework", "Company",
                "Digital Transformation", "Podcasts", "Website Export", "Shared"
            ]
            return res

        res.scalars.return_value.first.return_value = None
        res.scalars.return_value.all.return_value = []
        res.scalar_one_or_none.return_value = None
        return res


@pytest.fixture
async def db_session(request, monkeypatch):
    """Provide real db_session for integration tests, or offline mock for unit tests."""
    node_name = request.node.fspath.basename
    if node_name in REAL_DATABASE_TEST_FILES:
        # Delegate directly to the real test_engine fixture from the root tests/conftest.py
        engine = await request.getfixturevalue("test_engine")
        async with engine.connect() as connection:
            await connection.begin()
            async_session = AsyncSession(
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint"
            )
            yield async_session
            await async_session.close()
            await connection.rollback()
        return

    # For non-database orchestration tests: isolated offline in-memory fixtures
    conv_svc = InMemoryConversationService()
    guest_svc = InMemoryGuestSessionService()
    mem_svc = InMemoryUserMemoryService()
    session = MockDatabaseSession()

    orig_init = ConversationQAOrchestrator.__init__

    def patched_orchestrator_init(self, s, *args, **kwargs):
        kwargs["conversation_service"] = kwargs.get("conversation_service") or conv_svc
        kwargs["guest_session_service"] = kwargs.get("guest_session_service") or guest_svc
        kwargs["user_memory_service"] = kwargs.get("user_memory_service") or mem_svc
        orig_init(self, s, *args, **kwargs)

    monkeypatch.setattr(ConversationQAOrchestrator, "__init__", patched_orchestrator_init)

    # When tests instantiate ConversationContextService, GuestSessionService, or UserMemoryService directly
    monkeypatch.setattr(ConversationContextService, "__new__", lambda cls, *a, **k: conv_svc)
    monkeypatch.setattr(GuestSessionService, "__new__", lambda cls, *a, **k: guest_svc)
    monkeypatch.setattr(UserMemoryService, "__new__", lambda cls, *a, **k: mem_svc)

    yield session
