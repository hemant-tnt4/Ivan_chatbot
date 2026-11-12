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

from datetime import datetime, timedelta, timezone
import re
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversation.guest_sessions import (
    GuestSession,
    GuestSessionService,
    hash_session_token,
)
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.conversation.service import ConversationContextService
from app.conversation.user_memory import UserMemoryService
from app.db.models import AppointmentModel, ConversationModel, EmailOTPVerificationModel
from app.db.models import GuestSessionModel
from app.booking.email_provider import BrevoEmailProvider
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
            for k, v in metadata.items():
                if v is None:
                    self.conversations[cid_str]["metadata"].pop(k, None)
                else:
                    self.conversations[cid_str]["metadata"][k] = v


class InMemoryGuestSessionService:
    def __init__(self):
        self.sessions = {}

    async def resolve(self, session_id=None, **kwargs):
        sid = session_id or str(uuid.uuid4())
        thash = self.sessions.setdefault(sid, hash_session_token(sid))
        return GuestSession(session_id=sid, token_hash=thash, was_reissued=False)


class InMemoryUserMemoryService:
    def __init__(self):
        self.memory = {}

    async def remember_from_message(self, token_hash, message, user_id=None):
        from app.conversation.user_memory import extract_stable_user_facts
        facts = extract_stable_user_facts(message)
        if facts:
            return await self.remember_facts(token_hash, facts, user_id=user_id)
        return dict(self.memory.get(token_hash, {}))

    async def remember_facts(self, token_hash, facts, user_id=None):
        if token_hash not in self.memory:
            self.memory[token_hash] = {}
        self.memory[token_hash].update(facts)
        return dict(self.memory[token_hash])

    async def get_facts(self, token_hash, user_id=None):
        return dict(self.memory.get(token_hash, {}))

    async def get_memory(self, token_hash, user_id=None):
        return await self.get_facts(token_hash, user_id=user_id)


class MockDatabaseSession:
    """Mock AsyncSession for offline unit tests."""

    def __init__(self):
        self.appointments = {}
        self.email_verifications = []
        self.conv_svc = InMemoryConversationService()
        self.guest_svc = InMemoryGuestSessionService()
        self.mem_svc = InMemoryUserMemoryService()

    def add(self, obj):
        if isinstance(obj, AppointmentModel):
            if obj.id is None:
                obj.id = uuid.uuid4()
            cid = str(obj.conversation_id)
            self.appointments.setdefault(cid, []).append(obj)
        elif isinstance(obj, EmailOTPVerificationModel):
            if obj.id is None:
                obj.id = uuid.uuid4()
            self.email_verifications.append(obj)

    async def flush(self):
        pass

    async def commit(self):
        pass

    async def rollback(self):
        pass

    async def get(self, entity_cls, ident, **kwargs):
        if entity_cls is ConversationModel or getattr(entity_cls, "__name__", "") == "ConversationModel":
            conversation = self.conv_svc.conversations.get(str(ident), {})
            # ConversationModel stores its JSONB column under the Python
            # attribute `conv_metadata` (models.py) — the mock must match it.
            meta_val = dict(conversation.get("metadata") or {})
            return SimpleNamespace(
                id=ident,
                session_id=conversation.get("session_id", "test_sess"),
                owner_session_hash=conversation.get("owner_session_hash"),
                user_id=conversation.get("user_id"),
                conv_metadata=meta_val,
                metadata=meta_val,
            )
        if entity_cls is GuestSessionModel or getattr(entity_cls, "__name__", "") == "GuestSessionModel":
            return SimpleNamespace(
                token_hash=ident,
                expires_at=datetime.now(timezone.utc) + timedelta(days=1),
            )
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

        if "email_otp_verifications" in stmt_str:
            params = statement.compile().params
            booking_id = next((v for k, v in params.items() if k.startswith("booking_id")), None)
            email = next((v for k, v in params.items() if k.startswith("email")), None)
            session_hash = next((v for k, v in params.items() if k.startswith("session_hash")), None)
            matches = [
                row for row in self.email_verifications
                if (booking_id is None or row.booking_id == booking_id)
                and (email is None or row.email == email)
                and (session_hash is None or row.session_hash == session_hash)
                and ("verified_at is not null" not in stmt_str or row.verified_at is not None)
            ]
            res.scalar_one_or_none.return_value = matches[0] if matches else None
            return res

        if "appointments" in stmt_str:
            params = statement.compile().params
            all_b = []
            for b_list in self.appointments.values():
                all_b.extend(b_list)
            if "status = :status_1" in stmt_str or "status == 'pending'" in stmt_str or ("pending" in stmt_str and "confirmed" not in stmt_str):
                filtered = [b for b in all_b if getattr(b, "status", None) == "pending"]
            elif "confirmed" in stmt_str and "pending" not in stmt_str:
                filtered = [b for b in all_b if getattr(b, "status", None) == "confirmed"]
            elif "status in" in stmt_str or ("pending" in stmt_str and "confirmed" in stmt_str):
                filtered = [b for b in all_b if getattr(b, "status", None) in ("pending", "confirmed")]
            else:
                filtered = all_b
            booking_id = next((v for k, v in params.items() if k.startswith("id")), None)
            conversation_id = next((v for k, v in params.items() if k.startswith("conversation_id")), None)
            email = next((v for k, v in params.items() if k.startswith("email")), None)
            if booking_id is not None and "appointments.id !=" in stmt_str:
                filtered = [b for b in filtered if b.id != booking_id]
            elif booking_id is not None and "appointments.id =" in stmt_str:
                filtered = [b for b in filtered if b.id == booking_id]
            if conversation_id is not None:
                filtered = [b for b in filtered if b.conversation_id == conversation_id]
            if email is not None:
                filtered = [b for b in filtered if (b.email or "").lower() == email.lower()]
            session_hash = next((v for k, v in params.items() if k.startswith("owner_session_hash")), None)
            if session_hash is not None:
                filtered = [
                    b for b in filtered
                    if self.conv_svc.conversations.get(str(b.conversation_id), {}).get("owner_session_hash") == session_hash
                ]
            res.scalars.return_value.first.return_value = filtered[-1] if filtered else None
            res.scalars.return_value.all.return_value = filtered
            res.scalar_one_or_none.return_value = filtered[-1] if filtered else None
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
def real_database_engine(request):
    """Synchronously resolve test_engine fixture ONLY for real database integration tests."""
    node_name = request.node.fspath.basename
    if node_name in REAL_DATABASE_TEST_FILES:
        return request.getfixturevalue("test_engine")
    return None


@pytest.fixture
async def db_session(request, real_database_engine, monkeypatch):
    """Provide real db_session for integration tests, or offline mock for unit tests."""
    if real_database_engine is not None:
        async with real_database_engine.connect() as connection:
            await connection.begin()
            async_session = AsyncSession(
                bind=connection,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint"
            )
            try:
                yield async_session
            finally:
                try:
                    await async_session.close()
                finally:
                    await connection.rollback()
        return

    # For non-database orchestration tests: isolated offline in-memory fixtures
    session = MockDatabaseSession()

    orig_conv_init = ConversationContextService.__init__

    def patched_conv_init(self, s, *args, **kwargs):
        if isinstance(s, MockDatabaseSession):
            self.session = s
            self.token_counter = None
            self.context_budget = None
            self.repo = None
            self.create_conversation = s.conv_svc.create_conversation
            self.get_or_create_conversation_context = s.conv_svc.get_or_create_conversation_context
            self.get_conversation_context = s.conv_svc.get_conversation_context
            self.append_message = s.conv_svc.append_message
            self.update_conversation_metadata = s.conv_svc.update_conversation_metadata
            return
        orig_conv_init(self, s, *args, **kwargs)

    orig_guest_init = GuestSessionService.__init__

    def patched_guest_init(self, s, *args, **kwargs):
        if isinstance(s, MockDatabaseSession):
            self.session = s
            self.resolve = s.guest_svc.resolve
            return
        orig_guest_init(self, s, *args, **kwargs)

    orig_mem_init = UserMemoryService.__init__

    def patched_mem_init(self, s, *args, **kwargs):
        if isinstance(s, MockDatabaseSession):
            self.session = s
            self.remember_from_message = s.mem_svc.remember_from_message
            self.remember_facts = s.mem_svc.remember_facts
            self.get_facts = s.mem_svc.get_facts
            self.get_memory = s.mem_svc.get_memory
            return
        orig_mem_init(self, s, *args, **kwargs)

    monkeypatch.setattr(ConversationContextService, "__init__", patched_conv_init)
    monkeypatch.setattr(GuestSessionService, "__init__", patched_guest_init)
    monkeypatch.setattr(UserMemoryService, "__init__", patched_mem_init)

    yield session


@pytest.fixture
def mock_brevo_delivery(monkeypatch):
    """Accept OTP mail without network access and retain codes for chat-flow tests."""
    deliveries = []

    async def send_transactional_email(_provider, recipient_email, subject, html_content):
        codes = re.findall(r'class="otp-code"[^>]*>\s*(\d{6})\s*</td>', html_content)
        assert len(codes) == 1, "Expected the template to contain one six-digit OTP"
        deliveries.append({"email": recipient_email, "subject": subject, "otp": codes[0]})
        return True

    monkeypatch.setattr(
        BrevoEmailProvider,
        "send_transactional_email",
        send_transactional_email,
    )

    def code_for(email):
        matching = [item["otp"] for item in deliveries if item["email"] == email]
        assert matching, f"No mocked OTP email was sent to {email}"
        return matching[-1]

    return SimpleNamespace(deliveries=deliveries, code_for=code_for)


@pytest.fixture
def verify_appointment_email(db_session):
    """Create a persisted, appointment-bound verified email record for booking-flow tests."""
    async def _verify(conversation_id, email, session_id):
        guest_session = await GuestSessionService(db_session).resolve(session_id)
        result = await db_session.execute(
            select(AppointmentModel).where(
                AppointmentModel.conversation_id == uuid.UUID(str(conversation_id))
            )
        )
        booking = result.scalars().first()
        assert booking is not None, "Appointment must be persisted before adding its verified email record"
        normalized_email = email.strip().lower()
        assert (booking.email or "").lower() == normalized_email
        now = datetime.now(timezone.utc)
        verification = EmailOTPVerificationModel(
            booking_id=booking.id,
            session_hash=guest_session.token_hash,
            email=normalized_email,
            otp_hash="test-verified-otp-hash",
            otp_salt="test-verified-otp-salt",
            expires_at=now + timedelta(minutes=10),
            attempts=0,
            verified_at=now,
        )
        db_session.add(verification)
        await db_session.flush()
        return verification

    return _verify
