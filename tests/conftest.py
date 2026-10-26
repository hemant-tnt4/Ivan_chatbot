import sys
import os
import asyncio
import pytest
from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

# Add root project directory to python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.config import settings
from app.db.models import Base


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for each test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
async def test_engine():
    """Create test async SQLAlchemy engine with NullPool to prevent closed-loop connection leaks."""
    from sqlalchemy.pool import NullPool
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    async with engine.begin() as conn:
        # Ensure all tables exist without dropping or truncating production KB data
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
async def db_session(test_engine) -> AsyncGenerator[AsyncSession, None]:
    """Yields a clean async DB session per test using connection-level transactions.

    Uses connection-level transactions with SAVEPOINTs to ensure test isolation while
    preserving real commit semantics within tests. The strategy:

    1. Begin a connection-level transaction that will never be committed to the database
    2. Bind the session to this connection
    3. Begin a nested transaction (SAVEPOINT) for the test
    4. When tests call commit(), it only releases the SAVEPOINT, not the outer transaction
    5. Objects become persistent within the session (refresh works, etc.)
    6. At test end, rollback the connection transaction to discard all changes

    This preserves:
    - Real commit behavior inside tests (objects marked persistent, refresh works)
    - Cleanup/isolation between tests (connection transaction rollback discards everything)
    """
    # Begin a connection-level transaction that will never be committed
    async with test_engine.connect() as connection:
        await connection.begin()

        # Create a session bound to this connection
        async_session = AsyncSession(
            bind=connection,
            expire_on_commit=False,
            join_transaction_mode="create_savepoint"
        )

        yield async_session

        # Close the session first
        await async_session.close()

        # Rollback the connection transaction to discard all test data
        await connection.rollback()


def apply_offline_unit_test_safeguards(node_path: str, monkeypatch) -> bool:
    """Apply offline safeguards if the node is within tests/unit/. Returns True if applied."""
    if "tests/unit/" not in node_path:
        return False

    from app.retrieval.embeddings import OpenAIEmbeddingService
    from app.llm.providers.openrouter import OpenRouterProvider
    from app.llm.schemas import LLMResponse, LLMUsage
    from app.conversation.schemas import MessageRole
    import re

    # 1. Deterministic offline embedding service
    async def mock_embed_documents(self, texts):
        return [[0.05] * self.dimension for _ in texts]

    async def mock_embed_text(self, text):
        return [0.05] * self.dimension

    monkeypatch.setattr(OpenAIEmbeddingService, "embed_documents", mock_embed_documents)
    monkeypatch.setattr(OpenAIEmbeddingService, "embed_text", mock_embed_text)

    # 2. For unit tests outside tests/unit/llm/, intercept unmocked live HTTP requests
    if "tests/unit/llm/" not in node_path:
        async def offline_attempt_request(self, req):
            is_intent_call = any(
                "intent analyzer" in (msg.content or "").lower()
                or "analyze the following user query for intent" in (msg.content or "").lower()
                or "classify the intent" in (msg.content or "").lower()
                for msg in req.messages
            )
            if is_intent_call:
                user_msg_text = ""
                for msg in req.messages:
                    content = msg.content or ""
                    m = re.search(r"Current User Message:\s*\n(.*?)(?:\n\n|\n[A-Z]|$)", content, re.DOTALL)
                    if m:
                        user_msg_text = m.group(1).lower().strip()
                        break
                    elif msg.role in ("user", MessageRole.USER) or getattr(msg.role, "value", "") == "user":
                        user_msg_text = content.lower().strip()
                        break

                is_booking = any(kw in user_msg_text for kw in ["book", "appointment", "schedule", "meeting", "consultation", "yes", "confirm", "cancel", "slot"])
                is_user_metric = any(kw in user_msg_text for kw in [
                    "cac", "funding", "burn", "spend", "budget", "reduced", "decreased",
                    "we managed", "our small funding", "our institutional funding",
                    "opening", "closing", "acquired", "lost", "customers", "churn",
                    "month 1", "month 2", "month 3", "month 4", "revenue", "corrected", "customer figures",
                    "lakh", "customer data", "three months", "all 3 months", "tech stack", "evaluating",
                    "target", "targets", "sales", "enterprise"
                ])
                if is_booking:
                    intent_type = "appointment_booking"
                    requires_kb = False
                elif is_user_metric:
                    intent_type = "conversational"
                    requires_kb = False
                else:
                    intent_type = "informational"
                    requires_kb = True

                return LLMResponse(
                    content=f'{{"intent_type": "{intent_type}", "query": "test", "topics": [], "confidence": 0.85, "requires_knowledge": {str(requires_kb).lower()}, "requires_conversation_context": true}}',
                    model=req.model or "openai/gpt-4o-mini",
                    finish_reason="stop",
                    usage=LLMUsage(prompt_tokens=50, completion_tokens=20),
                    cost_usd=0.00001
                )
            return LLMResponse(
                content="Offline test response.",
                model=req.model or "openai/gpt-4o-mini",
                finish_reason="stop",
                usage=LLMUsage(prompt_tokens=50, completion_tokens=10),
                cost_usd=0.00001
            )

        monkeypatch.setattr(OpenRouterProvider, "_attempt_request", offline_attempt_request)

    # 3. Transport boundary guard: Block unexpected real network transports in httpx
    import httpx
    import socket

    def _blocked_sync_transport(self, request, *args, **kwargs):
        raise RuntimeError(
            f"Unexpected external sync HTTP request blocked in offline unit test: {request.method} {request.url}. "
            "Explicitly mock HTTP requests or use ASGITransport."
        )

    async def _blocked_async_transport(self, request, *args, **kwargs):
        raise RuntimeError(
            f"Unexpected external async HTTP request blocked in offline unit test: {request.method} {request.url}. "
            "Explicitly mock HTTP requests or use ASGITransport."
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _blocked_sync_transport)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _blocked_async_transport)

    # 4. Connection boundary guard: Block raw socket connections to non-loopback addresses
    _orig_socket_connect = socket.socket.connect
    _orig_socket_connect_ex = socket.socket.connect_ex

    def _is_loopback(address):
        host = address[0] if isinstance(address, tuple) and len(address) > 0 else str(address)
        host_str = str(host).lower().strip()
        return (
            host_str in ("127.0.0.1", "localhost", "::1", "postgres")
            or host_str.startswith("127.")
            or host_str.startswith("172.16.")
            or host_str.startswith("172.17.")
            or host_str.startswith("172.18.")
            or host_str.startswith("172.19.")
            or host_str.startswith("172.20.")
            or host_str.startswith("172.21.")
            or host_str.startswith("172.22.")
        )

    def _guarded_socket_connect(self, address):
        if _is_loopback(address):
            return _orig_socket_connect(self, address)
        raise RuntimeError(
            f"Unexpected external socket connection blocked in offline unit test: {address}. "
            "Unit tests must not perform real network I/O."
        )

    def _guarded_socket_connect_ex(self, address):
        if _is_loopback(address):
            return _orig_socket_connect_ex(self, address)
        raise RuntimeError(
            f"Unexpected external socket connection blocked in offline unit test: {address}. "
            "Unit tests must not perform real network I/O."
        )

    monkeypatch.setattr(socket.socket, "connect", _guarded_socket_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_socket_connect_ex)
    return True


@pytest.fixture(autouse=True)
def offline_unit_test_safeguards(request, monkeypatch):
    """Safeguard fixture ensuring all unit tests run reliably offline."""
    node_path = str(request.node.fspath).replace("\\", "/")
    apply_offline_unit_test_safeguards(node_path, monkeypatch)



