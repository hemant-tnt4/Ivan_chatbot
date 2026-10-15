"""Unit tests for token usage accounting, reasoning token extraction, and max_tokens propagation."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.core.config import settings
from app.llm.gateway import LLMGateway
from app.llm.schemas import LLMRequest, LLMResponse, LLMUsage
from app.llm.providers.openrouter import OpenRouterProvider
from app.response.generator import ResponseGenerator
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.context.schemas import LLMMessage, MessageRole


def test_llm_usage_defaults_and_calculation():
    """Test LLMUsage default calculations and missing reasoning tokens."""
    usage = LLMUsage(prompt_tokens=100, completion_tokens=50)
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 50
    assert usage.total_tokens == 150
    assert usage.reasoning_tokens is None
    assert usage.visible_tokens is None


def test_llm_usage_with_reasoning_tokens():
    """Test LLMUsage when reasoning tokens are explicitly provided."""
    usage = LLMUsage(
        prompt_tokens=100,
        completion_tokens=80,
        total_tokens=180,
        reasoning_tokens=50
    )
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 80
    assert usage.total_tokens == 180
    assert usage.reasoning_tokens == 50
    assert usage.visible_tokens == 30


def test_gateway_config_propagation(monkeypatch):
    """Verify LLMGateway inherits settings.LLM_DEFAULT_MAX_TOKENS when not specified."""
    monkeypatch.setattr(settings, "LLM_DEFAULT_MAX_TOKENS", 400)
    gateway = LLMGateway()
    assert gateway.default_max_tokens == settings.LLM_DEFAULT_MAX_TOKENS
    assert gateway.default_max_tokens == 400


def test_gateway_custom_override():
    """Verify custom default_max_tokens overrides settings."""
    gateway = LLMGateway(default_max_tokens=650)
    assert gateway.default_max_tokens == 650


@pytest.mark.asyncio
async def test_gateway_generate_uses_default_max_tokens():
    """Verify generate passes default_max_tokens into LLMRequest when max_tokens is None."""
    mock_provider = AsyncMock()
    mock_response = LLMResponse(
        content="Test reply",
        model="test-model",
        usage=LLMUsage(prompt_tokens=10, completion_tokens=20)
    )
    mock_provider.generate = AsyncMock(return_value=mock_response)

    gateway = LLMGateway(provider=mock_provider, default_max_tokens=400)
    messages = [LLMMessage(role=MessageRole.USER, content="Hello")]

    await gateway.generate(messages=messages)

    assert mock_provider.generate.call_count == 1
    req: LLMRequest = mock_provider.generate.call_args[0][0]
    assert req.max_tokens == 400


@pytest.mark.asyncio
async def test_gateway_generate_uses_explicit_max_tokens_override():
    """Verify generate prioritizes explicit max_tokens argument."""
    mock_provider = AsyncMock()
    mock_response = LLMResponse(
        content="Test reply",
        model="test-model",
        usage=LLMUsage(prompt_tokens=10, completion_tokens=20)
    )
    mock_provider.generate = AsyncMock(return_value=mock_response)

    gateway = LLMGateway(provider=mock_provider, default_max_tokens=400)
    messages = [LLMMessage(role=MessageRole.USER, content="Hello")]

    await gateway.generate(messages=messages, max_tokens=150)

    req: LLMRequest = mock_provider.generate.call_args[0][0]
    assert req.max_tokens == 150


def test_parse_openrouter_usage_with_completion_tokens_details():
    """Verify OpenRouterProvider extracts reasoning_tokens from completion_tokens_details."""
    provider = OpenRouterProvider(api_key="test-key")
    raw_data = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Here is the solution."},
                "finish_reason": "stop"
            }
        ],
        "model": "nvidia/nemotron-3.5-lightning:free",
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 90,
            "total_tokens": 210,
            "completion_tokens_details": {
                "reasoning_tokens": 65,
                "image_tokens": 0
            }
        }
    }

    parsed = provider._parse_openrouter_response(raw_data)
    assert parsed.usage.prompt_tokens == 120
    assert parsed.usage.completion_tokens == 90
    assert parsed.usage.total_tokens == 210
    assert parsed.usage.reasoning_tokens == 65
    assert parsed.usage.visible_tokens == 25


def test_parse_openrouter_usage_with_top_level_reasoning_tokens():
    """Verify OpenRouterProvider extracts reasoning_tokens from top-level usage dict."""
    provider = OpenRouterProvider(api_key="test-key")
    raw_data = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Analysis complete."},
                "finish_reason": "stop"
            }
        ],
        "model": "nvidia/nemotron-3.5-lightning:free",
        "usage": {
            "prompt_tokens": 80,
            "completion_tokens": 40,
            "total_tokens": 120,
            "reasoning_tokens": 15
        }
    }

    parsed = provider._parse_openrouter_response(raw_data)
    assert parsed.usage.prompt_tokens == 80
    assert parsed.usage.completion_tokens == 40
    assert parsed.usage.total_tokens == 120
    assert parsed.usage.reasoning_tokens == 15
    assert parsed.usage.visible_tokens == 25


def test_parse_openrouter_usage_without_reasoning_tokens():
    """Verify reasoning_tokens is None and not inferred when provider omits it."""
    provider = OpenRouterProvider(api_key="test-key")
    raw_data = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Regular output."},
                "finish_reason": "stop"
            }
        ],
        "model": "openai/gpt-4o-mini",
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 25,
            "total_tokens": 75
        }
    }

    parsed = provider._parse_openrouter_response(raw_data)
    assert parsed.usage.prompt_tokens == 50
    assert parsed.usage.completion_tokens == 25
    assert parsed.usage.total_tokens == 75
    assert parsed.usage.reasoning_tokens is None
    assert parsed.usage.visible_tokens is None


def test_parse_openrouter_usage_missing_or_corrupt_fields():
    """Verify safe fallback when usage dictionary is empty or missing."""
    provider = OpenRouterProvider(api_key="test-key")
    raw_data = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Fallback output."},
                "finish_reason": "stop"
            }
        ],
        "model": "test-model"
    }

    parsed = provider._parse_openrouter_response(raw_data)
    assert parsed.usage.prompt_tokens == 0
    assert parsed.usage.completion_tokens == 0
    assert parsed.usage.total_tokens == 0
    assert parsed.usage.reasoning_tokens is None
    assert parsed.usage.visible_tokens is None


@pytest.mark.asyncio
async def test_response_generator_passes_max_tokens_and_maps_reasoning():
    """Verify ResponseGenerator passes max_tokens to gateway and maps reasoning fields."""
    mock_gateway = AsyncMock(spec=LLMGateway)
    mock_response = LLMResponse(
        content="Comprehensive answer about AI governance.",
        model="nvidia/nemotron-3.5-lightning:free",
        finish_reason="stop",
        usage=LLMUsage(
            prompt_tokens=300,
            completion_tokens=150,
            total_tokens=450,
            reasoning_tokens=80
        ),
        request_id="req-gov-1"
    )
    mock_gateway.generate = AsyncMock(return_value=mock_response)

    generator = ResponseGenerator(llm_gateway=mock_gateway)
    request = ResponseGenerationRequest(
        current_user_message="Explain AI governance",
        max_tokens=600,
        request_id="req-gov-1"
    )

    result = await generator.generate(request)

    assert mock_gateway.generate.call_count == 1
    kwargs = mock_gateway.generate.call_args[1]
    assert kwargs["max_tokens"] == 600
    assert kwargs["request_id"] == "req-gov-1"

    assert result.prompt_tokens == 300
    assert result.completion_tokens == 150
    assert result.total_tokens == 450
    assert result.reasoning_tokens == 80
    assert result.visible_tokens == 70
    assert "reasoning: 80" in result.usage_summary
    assert "visible: 70" in result.usage_summary


@pytest.mark.asyncio
async def test_response_generator_truncation_warning():
    """Verify ResponseGenerator preserves finish_reason='length' when truncated."""
    mock_gateway = AsyncMock(spec=LLMGateway)
    mock_response = LLMResponse(
        content="Truncated answer...",
        model="test-model",
        finish_reason="length",
        usage=LLMUsage(prompt_tokens=200, completion_tokens=400, total_tokens=600),
        request_id="req-trunc-1"
    )
    mock_gateway.generate = AsyncMock(return_value=mock_response)

    generator = ResponseGenerator(llm_gateway=mock_gateway)
    request = ResponseGenerationRequest(
        current_user_message="Very long question",
        request_id="req-trunc-1"
    )

    result = await generator.generate(request)
    assert result.finish_reason == "length"
    assert result.metadata.get("is_truncated") is True


@pytest.mark.asyncio
async def test_full_response_generation_path_passes_default_max_tokens_to_openrouter_payload(monkeypatch):
    """Verify that settings.LLM_DEFAULT_MAX_TOKENS (400) reaches the actual OpenRouter payload dictionary."""
    monkeypatch.setattr(settings, "LLM_DEFAULT_MAX_TOKENS", 400)
    provider = OpenRouterProvider(api_key="test-key")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Standard reply"},
                "finish_reason": "stop"
            }
        ],
        "model": "nvidia/nemotron-3.5-lightning:free",
        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_resp

        gateway = LLMGateway(provider=provider)
        generator = ResponseGenerator(llm_gateway=gateway)

        req = ResponseGenerationRequest(
            current_user_message="Tell me about Nav's background",
            request_id="req-e2e-400"
        )

        result = await generator.generate(req)

        assert mock_post.call_count == 1
        call_kwargs = mock_post.call_args[1]
        payload = call_kwargs["json"]

        # Verify provider received the request with max_tokens=400
        assert payload.get("max_tokens") == 400
        assert payload.get("model") == settings.DEFAULT_LLM_MODEL
        assert result.finish_reason == "stop"


@pytest.mark.asyncio
async def test_full_response_generation_path_passes_custom_override_to_openrouter_payload():
    """Verify that an explicit max_tokens on ResponseGenerationRequest overrides the default in the final payload."""
    provider = OpenRouterProvider(api_key="test-key")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Detailed complex analysis"},
                "finish_reason": "stop"
            }
        ],
        "model": "nvidia/nemotron-3.5-lightning:free",
        "usage": {"prompt_tokens": 100, "completion_tokens": 550, "total_tokens": 650}
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_resp

        gateway = LLMGateway(provider=provider)
        generator = ResponseGenerator(llm_gateway=gateway)

        # Explicit override to 650 tokens
        req = ResponseGenerationRequest(
            current_user_message="Explain deep architecture details",
            max_tokens=650,
            request_id="req-e2e-override"
        )

        result = await generator.generate(req)

        assert mock_post.call_count == 1
        call_kwargs = mock_post.call_args[1]
        payload = call_kwargs["json"]

        assert payload.get("max_tokens") == 650
        assert result.completion_tokens == 550


def test_malformed_string_and_corrupt_usage_parsed_safely():
    """Verify parsing when provider sends strings or nulls in usage fields."""
    provider = OpenRouterProvider(api_key="test-key")
    raw_data = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Robust response."},
                "finish_reason": "stop"
            }
        ],
        "model": "test-model",
        "usage": {
            "prompt_tokens": "120",
            "completion_tokens": "not-a-number",
            "total_tokens": "250",
            "completion_tokens_details": {
                "reasoning_tokens": "forty-two"
            }
        }
    }

    parsed = provider._parse_openrouter_response(raw_data)
    assert parsed.usage.prompt_tokens == 120
    assert parsed.usage.completion_tokens == 0
    assert parsed.usage.total_tokens == 250
    assert parsed.usage.reasoning_tokens is None
    assert parsed.usage.visible_tokens is None

