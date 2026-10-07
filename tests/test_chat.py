"""Tests for chat API endpoint."""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from app.orchestration.schemas import QARequest, QAResponse, QAStatus
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.conversation.guest_sessions import ConversationAccessError
from app.response_validation.schemas import ValidationStatus


@pytest.mark.asyncio
async def test_chat_endpoint_accepts_valid_request(db_session):
    """Test that POST /api/v1/chat accepts a valid QARequest."""
    from app.main import app
    from httpx import AsyncClient, ASGITransport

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
                }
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
    from app.main import app
    from httpx import AsyncClient, ASGITransport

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
                json={"question": "What is SMAF?"}
            )

            assert response.status_code == 200
            assert mock_class.called is True
            assert mock_orchestrator.answer.called is True


@pytest.mark.asyncio
async def test_chat_endpoint_invalid_request_rejected(db_session):
    """Test that invalid request is rejected appropriately."""
    from app.main import app
    from httpx import AsyncClient, ASGITransport

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Missing required field
        response = await client.post(
            "/api/v1/chat",
            json={"conversation_id": "test"}
        )

        assert response.status_code == 422  # Validation error


@pytest.mark.asyncio
async def test_chat_endpoint_with_conversation_id(db_session):
    """Test that chat endpoint works with conversation_id."""
    from app.main import app
    from httpx import AsyncClient, ASGITransport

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
                    "conversation_id": "conv-123"
                }
            )

            assert response.status_code == 200
            data = response.json()
            assert data["conversation_id"] == "conv-123"


@pytest.mark.asyncio
async def test_chat_endpoint_generates_request_id(db_session):
    """Test that request_id is generated if not provided."""
    from app.main import app
    from httpx import AsyncClient, ASGITransport

    import uuid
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
                json={"question": "What is SMAF?"}
            )

            assert response.status_code == 200
            data = response.json()
            assert data["request_id"] is not None
            assert len(data["request_id"]) > 0
<<<<<<< Updated upstream
=======

@pytest.mark.asyncio
async def test_chat_endpoint_with_contact_id(db_session):
    """Test that chat endpoint works with contact_id."""
    from app.main import app
    from httpx import AsyncClient, ASGITransport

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
                }
            )

            assert response.status_code == 200
            
            # Verify the orchestrator was called with contact_id
            call_args = mock_orchestrator.answer.call_args[0][0]
            assert call_args.contact_id == "contact1234"


@pytest.mark.asyncio
async def test_chat_endpoint_returns_fresh_session_when_conversation_is_forbidden(db_session):
    from app.main import app
    from httpx import AsyncClient, ASGITransport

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
                    "conversation_id": "not-owned",
                    "session_id": "provided-session-token"
                }
            )

    assert response.status_code == 403
    assert response.json()["detail"] == {
        "message": "Conversation not accessible",
        "session_id": "fresh-session-token"
    }
>>>>>>> Stashed changes
