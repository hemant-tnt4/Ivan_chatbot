import pytest
import asyncio
from unittest.mock import AsyncMock, patch
import httpx

from app.llm.providers.openrouter import OpenRouterProvider
from app.llm.schemas import LLMRequest, LLMResponse
from app.llm.exceptions import (
    LLMTimeoutError,
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMProviderError,
    LLMInvalidRequestError,
    LLMUnavailableError
)
from app.context.schemas import LLMMessage, MessageRole


@pytest.fixture
def provider():
    return OpenRouterProvider(
        api_key="test-key",
        base_url="https://test.openrouter.ai/api/v1",
        timeout=10.0,
        max_retries=2
    )


@pytest.fixture
def sample_request():
    messages = [
        LLMMessage(role=MessageRole.SYSTEM, content="You are helpful"),
        LLMMessage(role=MessageRole.USER, content="Hello")
    ]
    return LLMRequest(messages=messages, model="gpt-4", temperature=0.7)


@pytest.mark.asyncio
async def test_build_openrouter_payload(provider, sample_request):
    """Verify OpenRouter payload construction."""
    payload = provider._build_openrouter_payload(sample_request)

    assert payload["model"] == "gpt-4"
    assert payload["temperature"] == 0.7
    assert len(payload["messages"]) == 2
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][0]["content"] == "You are helpful"
    assert payload["messages"][1]["role"] == "user"
    assert payload["messages"][1]["content"] == "Hello"


@pytest.mark.asyncio
async def test_build_openrouter_payload_with_all_params(provider):
    """Verify payload with all optional parameters."""
    messages = [LLMMessage(role=MessageRole.USER, content="Test")]
    request = LLMRequest(
        messages=messages,
        model="gpt-4",
        temperature=0.8,
        max_tokens=1000,
        top_p=0.9,
        frequency_penalty=0.5,
        presence_penalty=0.3
    )

    payload = provider._build_openrouter_payload(request)

    assert payload["max_tokens"] == 1000
    assert payload["top_p"] == 0.9
    assert payload["frequency_penalty"] == 0.5
    assert payload["presence_penalty"] == 0.3


@pytest.mark.asyncio
async def test_parse_openrouter_response(provider, sample_request):
    """Verify OpenRouter response parsing."""
    response_data = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello! How can I help?"
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }
    }

    response = provider._parse_openrouter_response(response_data, "req-123", sample_request.model)

    assert response.content == "Hello! How can I help?"
    assert response.model == "gpt-4"
    assert response.finish_reason == "stop"
    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == 5
    assert response.usage.total_tokens == 15
    assert response.request_id == "req-123"
    assert response.provider_metadata["id"] == "chatcmpl-123"


@pytest.mark.asyncio
async def test_parse_openrouter_response_tool_call(provider):
    """Verify tool_call finish reason normalization."""
    response_data = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Tool result"
                },
                "finish_reason": "tool_calls"
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }
    }

    response = provider._parse_openrouter_response(response_data, "req-123", "gpt-4")

    assert response.finish_reason == "tool_call"


@pytest.mark.asyncio
async def test_parse_openrouter_response_unknown_finish(provider):
    """Verify unknown finish reason normalization."""
    response_data = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Test"
                },
                "finish_reason": "some_unknown_reason"
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }
    }

    response = provider._parse_openrouter_response(response_data, "req-123", "gpt-4")

    assert response.finish_reason == "unknown"


@pytest.mark.asyncio
async def test_parse_openrouter_response_missing_usage(provider):
    """Verify handling of missing usage data."""
    response_data = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Test"
                },
                "finish_reason": "stop"
            }
        ]
    }

    response = provider._parse_openrouter_response(response_data, "req-123", "gpt-4")

    assert response.usage.total_tokens == 0


@pytest.mark.asyncio
async def test_parse_openrouter_response_malformed(provider):
    """Verify handling of malformed response."""
    response_data = {"invalid": "data"}

    with pytest.raises(LLMProviderError):
        provider._parse_openrouter_response(response_data, "req-123")


@pytest.mark.asyncio
async def test_handle_http_error_401(provider):
    """Verify 401 error handling."""
    mock_response = AsyncMock()
    mock_response.status_code = 401

    error = httpx.HTTPStatusError(
        "401 Unauthorized",
        request=AsyncMock(),
        response=mock_response
    )

    with pytest.raises(LLMAuthenticationError):
        provider._handle_http_error(error)


@pytest.mark.asyncio
async def test_handle_http_error_403(provider):
    """Verify 403 error handling."""
    mock_response = AsyncMock()
    mock_response.status_code = 403

    error = httpx.HTTPStatusError(
        "403 Forbidden",
        request=AsyncMock(),
        response=mock_response
    )

    with pytest.raises(LLMAuthenticationError):
        provider._handle_http_error(error)


@pytest.mark.asyncio
async def test_handle_http_error_404(provider):
    """Verify 404 error handling."""
    mock_response = AsyncMock()
    mock_response.status_code = 404

    error = httpx.HTTPStatusError(
        "404 Not Found",
        request=AsyncMock(),
        response=mock_response
    )

    with pytest.raises(LLMInvalidRequestError):
        provider._handle_http_error(error)


@pytest.mark.asyncio
async def test_handle_http_error_429(provider):
    """Verify 429 error handling."""
    mock_response = AsyncMock()
    mock_response.status_code = 429

    error = httpx.HTTPStatusError(
        "429 Too Many Requests",
        request=AsyncMock(),
        response=mock_response
    )

    with pytest.raises(LLMRateLimitError):
        provider._handle_http_error(error)


@pytest.mark.asyncio
async def test_handle_http_error_500(provider):
    """Verify 500 error handling."""
    mock_response = AsyncMock()
    mock_response.status_code = 500

    error = httpx.HTTPStatusError(
        "500 Internal Server Error",
        request=AsyncMock(),
        response=mock_response
    )

    with pytest.raises(LLMUnavailableError):
        provider._handle_http_error(error)


@pytest.mark.asyncio
async def test_handle_http_error_502(provider):
    """Verify 502 error handling."""
    mock_response = AsyncMock()
    mock_response.status_code = 502

    error = httpx.HTTPStatusError(
        "502 Bad Gateway",
        request=AsyncMock(),
        response=mock_response
    )

    with pytest.raises(LLMUnavailableError):
        provider._handle_http_error(error)


@pytest.mark.asyncio
async def test_handle_http_error_503(provider):
    """Verify 503 error handling."""
    mock_response = AsyncMock()
    mock_response.status_code = 503

    error = httpx.HTTPStatusError(
        "503 Service Unavailable",
        request=AsyncMock(),
        response=mock_response
    )

    with pytest.raises(LLMUnavailableError):
        provider._handle_http_error(error)


@pytest.mark.asyncio
async def test_handle_http_error_504(provider):
    """Verify 504 error handling."""
    mock_response = AsyncMock()
    mock_response.status_code = 504

    error = httpx.HTTPStatusError(
        "504 Gateway Timeout",
        request=AsyncMock(),
        response=mock_response
    )

    with pytest.raises(LLMUnavailableError):
        provider._handle_http_error(error)


@pytest.mark.asyncio
async def test_handle_http_error_400(provider):
    """Verify 400 error handling."""
    mock_response = AsyncMock()
    mock_response.status_code = 400

    error = httpx.HTTPStatusError(
        "400 Bad Request",
        request=AsyncMock(),
        response=mock_response
    )

    with pytest.raises(LLMInvalidRequestError):
        provider._handle_http_error(error)


@pytest.mark.asyncio
async def test_attempt_request_timeout(provider, sample_request):
    """Verify timeout handling."""
    with patch.object(provider, "_attempt_request") as mock_attempt:
        mock_attempt.side_effect = LLMTimeoutError("Timeout")

        with pytest.raises(LLMTimeoutError):
            await provider.generate(sample_request)


@pytest.mark.asyncio
async def test_attempt_request_connection_error(provider, sample_request):
    """Verify connection error handling."""
    with patch.object(provider, "_attempt_request") as mock_attempt:
        mock_attempt.side_effect = LLMUnavailableError("Connection error")

        with pytest.raises(LLMUnavailableError):
            await provider.generate(sample_request)


@pytest.mark.asyncio
async def test_generate_successful(provider, sample_request):
    """Verify successful generation."""
    response_data = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello!"
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }
    }

    # Test by mocking the private method directly
    with patch.object(provider, "_attempt_request", new_callable=AsyncMock) as mock_attempt:
        mock_attempt.return_value = provider._parse_openrouter_response(response_data, "req-123", sample_request.model)

        response = await provider.generate(sample_request)

        assert response.content == "Hello!"
        assert response.model == "gpt-4"
        assert response.usage.total_tokens == 15


@pytest.mark.asyncio
async def test_generate_retry_on_429(provider, sample_request):
    """Verify retry on 429 rate limit."""
    response_data = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello!"
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }
    }

    call_count = 0

    async def mock_attempt(request):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise LLMRateLimitError("429")
        else:
            return provider._parse_openrouter_response(response_data, "req-123", request.model)

    with patch.object(provider, "_attempt_request", side_effect=mock_attempt):
        with patch("asyncio.sleep", new_callable=AsyncMock):
            response = await provider.generate(sample_request)

    assert call_count == 2  # Retried once
    assert response.content == "Hello!"


@pytest.mark.asyncio
async def test_generate_no_retry_on_401(provider, sample_request):
    """Verify no retry on authentication error."""
    with patch.object(provider, "_attempt_request") as mock_attempt:
        mock_attempt.side_effect = LLMAuthenticationError("401")

        with pytest.raises(LLMAuthenticationError):
            await provider.generate(sample_request)


@pytest.mark.asyncio
async def test_generate_max_retries_exceeded(provider, sample_request):
    """Verify max retries is enforced."""
    with patch.object(provider, "_attempt_request") as mock_attempt:
        mock_attempt.side_effect = LLMRateLimitError("429")

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(LLMRateLimitError):
                await provider.generate(sample_request)


@pytest.mark.asyncio
async def test_parse_openrouter_response_rejects_reasoning_only(provider, sample_request):
    """Verify that provider reasoning is never used as fallback for user-facing content."""
    response_data = {
        "id": "chatcmpl-reasoning-only",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "deepseek/deepseek-r1",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "reasoning": "Clarifying consultation options\nI should mention that Nav's profile supports free consultation..."
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
    }

    with pytest.raises(LLMProviderError) as exc_info:
        provider._parse_openrouter_response(response_data, "req-123", sample_request.model)

    assert "no visible content" in str(exc_info.value).lower()
    # Ensure reasoning text was never returned as content
    assert exc_info.value.details.get("has_reasoning") is True


@pytest.mark.asyncio
async def test_parse_openrouter_response_strips_thinking_tags(provider, sample_request):
    """Verify that embedded <think> blocks are stripped from visible content."""
    response_data = {
        "id": "chatcmpl-think-tags",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "deepseek/deepseek-r1",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "<think>\nDeliberating consultation options...\n</think>Nav may be able to help your team understand SMAF."
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25}
    }

    response = provider._parse_openrouter_response(response_data, "req-123", sample_request.model)
    assert response.content == "Nav may be able to help your team understand SMAF."
    assert "<think>" not in response.content


@pytest.mark.asyncio
async def test_parse_openrouter_response_with_reasoning_and_content(provider, sample_request):
    """Verify that reasoning field is separated from legitimate visible answer."""
    response_data = {
        "id": "chatcmpl-both",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "openai/o3-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "I can help you explore a consultation with Nav.",
                    "reasoning": "User is interested in consulting. Offer to connect."
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 12,
            "total_tokens": 22,
            "completion_tokens_details": {"reasoning_tokens": 8}
        }
    }

    response = provider._parse_openrouter_response(response_data, "req-123", sample_request.model)
    assert response.content == "I can help you explore a consultation with Nav."
    assert "User is interested" not in response.content
    assert response.provider_metadata.get("has_internal_reasoning") is True
    assert response.usage.reasoning_tokens == 8


@pytest.mark.asyncio
async def test_parse_openrouter_response_structured_content_blocks(provider, sample_request):
    """Verify that multi-part content blocks are properly extracted."""
    response_data = {
        "id": "chatcmpl-parts",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Part 1. "},
                        {"type": "text", "text": "Part 2."}
                    ]
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16}
    }

    response = provider._parse_openrouter_response(response_data, "req-123", sample_request.model)
    assert response.content == "Part 1. Part 2."

