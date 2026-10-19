import pytest
from unittest.mock import AsyncMock, patch

from app.llm.gateway import LLMGateway
from app.llm.schemas import LLMRequest, LLMResponse, LLMUsage
from app.llm.providers.openrouter import OpenRouterProvider
from app.context.schemas import LLMMessage, MessageRole


@pytest.fixture
def gateway():
    return LLMGateway(
        default_model="gpt-4",
        default_temperature=0.7,
        default_max_tokens=1000
    )


@pytest.fixture
def sample_messages():
    return [
        LLMMessage(role=MessageRole.SYSTEM, content="You are helpful"),
        LLMMessage(role=MessageRole.USER, content="Hello")
    ]


@pytest.mark.asyncio
async def test_gateway_defaults(gateway):
    """Verify gateway uses configured defaults."""
    assert gateway.default_model == "gpt-4"
    assert gateway.default_temperature == 0.7
    assert gateway.default_max_tokens == 1000


@pytest.mark.asyncio
async def test_gateway_generate_with_defaults(gateway, sample_messages):
    """Verify generation with gateway defaults."""
    mock_response = LLMResponse(
        content="Hello!",
        model="gpt-4",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=10, completion_tokens=5)
    )

    with patch.object(gateway.provider, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        response = await gateway.generate(sample_messages)

        # Verify request was built with defaults
        assert mock_generate.called
        call_args = mock_generate.call_args[0][0]
        assert call_args.model == "gpt-4"
        assert call_args.temperature == 0.7
        assert call_args.max_tokens == 1000


@pytest.mark.asyncio
async def test_gateway_generate_with_overrides(gateway, sample_messages):
    """Verify generation with parameter overrides."""
    mock_response = LLMResponse(
        content="Hello!",
        model="gpt-4",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=10, completion_tokens=5)
    )

    with patch.object(gateway.provider, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        response = await gateway.generate(
            sample_messages,
            model="gpt-3.5-turbo",
            temperature=0.5,
            max_tokens=500
        )

        # Verify request was built with overrides
        call_args = mock_generate.call_args[0][0]
        assert call_args.model == "gpt-3.5-turbo"
        assert call_args.temperature == 0.5
        assert call_args.max_tokens == 500


@pytest.mark.asyncio
async def test_gateway_generate_with_request_id(gateway, sample_messages):
    """Verify request ID is passed through."""
    mock_response = LLMResponse(
        content="Hello!",
        model="gpt-4",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=10, completion_tokens=5),
        request_id="req-123"
    )

    with patch.object(gateway.provider, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        response = await gateway.generate(
            sample_messages,
            request_id="req-123"
        )

        call_args = mock_generate.call_args[0][0]
        assert call_args.request_id == "req-123"
        assert response.request_id == "req-123"


@pytest.mark.asyncio
async def test_gateway_with_custom_provider():
    """Verify gateway can use custom provider."""
    custom_provider = AsyncMock()
    custom_provider.generate.return_value = LLMResponse(
        content="Custom response",
        model="custom-model",
        finish_reason="stop"
    )

    gateway = LLMGateway(provider=custom_provider)

    messages = [LLMMessage(role=MessageRole.USER, content="Test")]
    response = await gateway.generate(messages)

    assert response.content == "Custom response"
    assert custom_provider.generate.called


@pytest.mark.asyncio
async def test_gateway_preserves_response(gateway, sample_messages):
    """Verify gateway returns provider response unchanged."""
    mock_response = LLMResponse(
        content="Hello!",
        model="gpt-4",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=10, completion_tokens=5),
        provider_metadata={"id": "resp-123"}
    )

    with patch.object(gateway.provider, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        response = await gateway.generate(sample_messages)

        assert response.content == "Hello!"
        assert response.model == "gpt-4"
        assert response.usage.total_tokens == 15
        assert response.provider_metadata["id"] == "resp-123"


@pytest.mark.asyncio
async def test_gateway_propagates_errors(gateway, sample_messages):
    """Verify gateway propagates provider errors."""
    from app.llm.exceptions import LLMTimeoutError

    with patch.object(gateway.provider, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.side_effect = LLMTimeoutError("Timeout")

        with pytest.raises(LLMTimeoutError):
            await gateway.generate(sample_messages)
