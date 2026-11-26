import pytest
from app.llm.schemas import LLMRequest, LLMResponse, LLMUsage
from app.context.schemas import LLMMessage, MessageRole


def test_llm_usage_defaults():
    """Verify LLMUsage defaults."""
    usage = LLMUsage()
    assert usage.prompt_tokens == 0
    assert usage.completion_tokens == 0
    assert usage.total_tokens == 0


def test_llm_usage_with_values():
    """Verify LLMUsage with values."""
    usage = LLMUsage(prompt_tokens=100, completion_tokens=50)
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 50
    assert usage.total_tokens == 150


def test_llm_request_defaults():
    """Verify LLMRequest defaults."""
    messages = [LLMMessage(role=MessageRole.USER, content="Hello")]
    request = LLMRequest(messages=messages, model="gpt-4")

    assert request.temperature == 0.7
    assert request.max_tokens is None
    assert request.top_p is None
    assert request.frequency_penalty is None
    assert request.presence_penalty is None
    assert request.request_id is None


def test_llm_request_validation():
    """Verify LLMRequest validation."""
    messages = [LLMMessage(role=MessageRole.USER, content="Hello")]

    # Valid temperature
    request = LLMRequest(messages=messages, model="gpt-4", temperature=0.5)
    assert request.temperature == 0.5

    # Invalid temperature (should fail validation)
    with pytest.raises(Exception):
        LLMRequest(messages=messages, model="gpt-4", temperature=3.0)


def test_llm_request_with_all_params():
    """Verify LLMRequest with all parameters."""
    messages = [LLMMessage(role=MessageRole.USER, content="Hello")]
    request = LLMRequest(
        messages=messages,
        model="gpt-4",
        temperature=0.8,
        max_tokens=1000,
        top_p=0.9,
        frequency_penalty=0.5,
        presence_penalty=0.3,
        request_id="req-123"
    )

    assert request.temperature == 0.8
    assert request.max_tokens == 1000
    assert request.top_p == 0.9
    assert request.frequency_penalty == 0.5
    assert request.presence_penalty == 0.3
    assert request.request_id == "req-123"


def test_llm_response_defaults():
    """Verify LLMResponse defaults."""
    response = LLMResponse(content="Hello", model="gpt-4")

    assert response.content == "Hello"
    assert response.model == "gpt-4"
    assert response.finish_reason == "unknown"
    assert response.usage.total_tokens == 0
    assert response.provider_metadata == {}
    assert response.request_id is None


def test_llm_response_with_values():
    """Verify LLMResponse with values."""
    usage = LLMUsage(prompt_tokens=100, completion_tokens=50)
    response = LLMResponse(
        content="Hello",
        model="gpt-4",
        finish_reason="stop",
        usage=usage,
        provider_metadata={"id": "resp-123"},
        request_id="req-123"
    )

    assert response.content == "Hello"
    assert response.model == "gpt-4"
    assert response.finish_reason == "stop"
    assert response.usage.total_tokens == 150
    assert response.provider_metadata["id"] == "resp-123"
    assert response.request_id == "req-123"


def test_llm_response_finish_reasons():
    """Verify valid finish reasons."""
    valid_reasons = ["stop", "length", "tool_call", "content_filter", "unknown"]

    for reason in valid_reasons:
        response = LLMResponse(content="Test", model="gpt-4", finish_reason=reason)
        assert response.finish_reason == reason
