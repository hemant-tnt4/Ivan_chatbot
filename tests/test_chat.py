"""Tests for chat API endpoint."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from app.api.v1 import dependencies
from app.conversation.guest_sessions import ConversationAccessError
from app.orchestration.schemas import QAResponse, QAStatus
from app.response_validation.schemas import ValidationStatus

TEST_API_KEY = "test-ivan-api-key"
AUTH_HEADERS = {"X-Ivan-API-Key": TEST_API_KEY}


@pytest.fixture(autouse=True)
def configure_test_api_key(monkeypatch):
    monkeypatch.setattr(dependencies.settings, "IVAN_API_KEY", SecretStr(TEST_API_KEY))
    monkeypatch.setattr(dependencies.settings, "IVAN_AUTH_DISABLED", False)


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [{}, {"X-Ivan-API-Key": "wrong-key"}])
async def test_chat_endpoint_rejects_missing_or_invalid_api_key(headers, db_session):
    from httpx import ASGITransport, AsyncClient

    from app.main import app

    with patch("app.api.v1.chat.ConversationQAOrchestrator") as mock_orchestrator:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/chat",
                json={"question": "What is SMAF?"},
                headers=headers
            )

    assert response.status_code == 401
    assert response.json() == {"detail": "Unauthorized"}
    mock_orchestrator.assert_not_called()


@pytest.mark.asyncio
async def test_chat_endpoint_accepts_valid_request(db_session):
    """Test that POST /api/v1/chat accepts a valid QARequest."""
    from httpx import ASGITransport, AsyncClient

    from app.main import app

    # Mock the orchestrator to avoid real LLM calls
    mock_orchestrator = MagicMock()
    mock_orchestrator.answer = AsyncMock(return_value=QAResponse(
        answer="Test answer",
        status=QAStatus.SUCCESS,
        validation_status=ValidationStatus.PASS,
        request_id="test-123",
        session_id="opaque-test-session"
    ))

    with patch('app.api.v1.chat.ConversationQAOrchestrator', return_value=mock_orchestrator):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/chat",
                json={
                    "question": "What is SMAF?",
                    "conversation_id": None,
                    "request_id": "test-123"
                },
                headers=AUTH_HEADERS
            )

            assert response.status_code == 200
            data = response.json()
            assert data["answer"] == "Test answer"
            assert data["status"] == "success"
            assert data["request_id"] == "test-123"
            assert data["session_id"] == "opaque-test-session"


@pytest.mark.asyncio
async def test_chat_endpoint_calls_orchestrator(db_session):
    """Test that the chat endpoint calls the orchestrator."""
    from httpx import ASGITransport, AsyncClient

    from app.main import app

    mock_orchestrator = MagicMock()
    mock_orchestrator.answer = AsyncMock(return_value=QAResponse(
        answer="Test answer",
        status=QAStatus.SUCCESS,
        validation_status=ValidationStatus.PASS
    ))

    with patch('app.api.v1.chat.ConversationQAOrchestrator', return_value=mock_orchestrator) as mock_class:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/chat",
                json={"question": "What is SMAF?"},
                headers=AUTH_HEADERS
            )

            assert response.status_code == 200
            assert mock_class.called is True
            assert mock_orchestrator.answer.called is True


@pytest.mark.asyncio
async def test_chat_endpoint_invalid_request_rejected(db_session):
    """Test that invalid request is rejected appropriately."""
    from httpx import ASGITransport, AsyncClient

    from app.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Missing required field
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "test"},
            headers=AUTH_HEADERS
        )

        assert response.status_code == 422  # Validation error


@pytest.mark.asyncio
async def test_chat_endpoint_with_conversation_id(db_session):
    """Test that chat endpoint works with conversation_id."""
    import uuid

    from httpx import ASGITransport, AsyncClient

    from app.main import app

    conversation_id = str(uuid.uuid4())
    mock_orchestrator = MagicMock()
    mock_orchestrator.answer = AsyncMock(return_value=QAResponse(
        answer="Test answer",
        status=QAStatus.SUCCESS,
        validation_status=ValidationStatus.PASS,
        conversation_id=conversation_id
    ))

    with patch('app.api.v1.chat.ConversationQAOrchestrator', return_value=mock_orchestrator):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/chat",
                json={
                    "question": "What is SMAF?",
                    "conversation_id": conversation_id
                },
                headers=AUTH_HEADERS
            )

            assert response.status_code == 200
            data = response.json()
            assert data["conversation_id"] == conversation_id


@pytest.mark.asyncio
async def test_chat_endpoint_rejects_non_uuid_conversation_id(db_session):
    """Reject malformed conversation IDs before orchestration touches the database."""
    from httpx import ASGITransport, AsyncClient

    from app.main import app

    with patch("app.api.v1.chat.ConversationQAOrchestrator") as mock_orchestrator:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/chat",
                json={
                    "question": "What are the five pillars?",
                    "conversation_id": "1"
                },
                headers=AUTH_HEADERS
            )

    assert response.status_code == 422
    assert "conversation_id must be a valid UUID" in response.text
    mock_orchestrator.assert_not_called()


@pytest.mark.asyncio
async def test_chat_endpoint_generates_request_id(db_session):
    """Test that request_id is generated if not provided."""
    import uuid

    from httpx import ASGITransport, AsyncClient

    from app.main import app
    test_uuid = str(uuid.uuid4())

    mock_orchestrator = MagicMock()
    mock_orchestrator.answer = AsyncMock(return_value=QAResponse(
        answer="Test answer",
        status=QAStatus.SUCCESS,
        validation_status=ValidationStatus.PASS,
        request_id=test_uuid
    ))

    with patch('app.api.v1.chat.ConversationQAOrchestrator', return_value=mock_orchestrator):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/chat",
                json={"question": "What is SMAF?"},
                headers=AUTH_HEADERS
            )

            assert response.status_code == 200
            data = response.json()
            assert data["request_id"] is not None
            assert len(data["request_id"]) > 0

@pytest.mark.asyncio
async def test_chat_endpoint_with_contact_id(db_session):
    """Test that chat endpoint works with contact_id."""
    from httpx import ASGITransport, AsyncClient

    from app.main import app

    mock_orchestrator = MagicMock()
    mock_orchestrator.answer = AsyncMock(return_value=QAResponse(
        answer="Test answer",
        status=QAStatus.SUCCESS,
        validation_status=ValidationStatus.PASS,
        conversation_id="conv-123"
    ))

    with patch('app.api.v1.chat.ConversationQAOrchestrator', return_value=mock_orchestrator):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/chat",
                json={
                    "question": "What is SMAF?",
                    "contact_id": "contact1234"
                },
                headers=AUTH_HEADERS
            )

            assert response.status_code == 200
            
            # Verify the orchestrator was called with contact_id
            call_args = mock_orchestrator.answer.call_args[0][0]
            assert call_args.contact_id == "contact1234"


@pytest.mark.asyncio
async def test_chat_endpoint_returns_fresh_session_when_conversation_is_forbidden(db_session):
    import uuid

    from httpx import ASGITransport, AsyncClient

    from app.main import app

    mock_orchestrator = MagicMock()
    mock_orchestrator.answer = AsyncMock(
        side_effect=ConversationAccessError("fresh-session-token")
    )

    with patch('app.api.v1.chat.ConversationQAOrchestrator', return_value=mock_orchestrator):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/chat",
                json={
                    "question": "Continue my conversation",
                    "conversation_id": str(uuid.uuid4()),
                    "session_id": "provided-session-token"
                },
                headers=AUTH_HEADERS
            )

    assert response.status_code == 403
    assert response.json()["detail"] == {
        "message": "Conversation not accessible",
        "session_id": "fresh-session-token"
    }


@pytest.mark.asyncio
async def test_chat_proxy_endpoint_in_process_success(db_session):
    """Test that POST /api/v1/chat/proxy directly executes without API keys and without network loopback."""
    from httpx import ASGITransport, AsyncClient
    from app.main import app

    mock_orchestrator = MagicMock()
    mock_orchestrator.answer = AsyncMock(return_value=QAResponse(
        answer="Direct proxy answer",
        status=QAStatus.SUCCESS,
        validation_status=ValidationStatus.PASS,
        request_id="proxy-req-1",
        session_id="proxy-session-1"
    ))

    with patch('app.main.ConversationQAOrchestrator', return_value=mock_orchestrator):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/chat/proxy",
                json={"question": "Hello from the frontend!"}
            )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Direct proxy answer"
    assert data["status"] == "success"
    assert data["request_id"] == "proxy-req-1"
    mock_orchestrator.answer.assert_called_once()
