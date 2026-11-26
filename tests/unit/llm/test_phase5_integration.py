import pytest
from unittest.mock import AsyncMock, patch

from app.llm.gateway import LLMGateway
from app.llm.schemas import LLMRequest, LLMResponse, LLMUsage
from app.context.schemas import PromptResult, AssemblyMetadata, LLMMessage, MessageRole


@pytest.mark.asyncio
async def test_phase5_to_phase6_integration():
    """Verify Phase 5 PromptResult can be consumed by Phase 6 Gateway."""
    # Create a PromptResult as Phase 5 would produce
    prompt_result = PromptResult(
        messages=[
            LLMMessage(role=MessageRole.SYSTEM, content="You are helpful"),
            LLMMessage(role=MessageRole.USER, content="Hello")
        ],
        total_tokens=50,
        metadata=AssemblyMetadata(
            total_tokens=50,
            system_tokens=20,
            conversation_tokens=30
        )
    )

    # Verify Phase 5 output is provider-independent
    assert len(prompt_result.messages) == 2
    assert prompt_result.messages[0].role == MessageRole.SYSTEM
    assert prompt_result.messages[1].role == MessageRole.USER

    # Convert to LLMRequest as Phase 6 would
    llm_request = LLMRequest(
        messages=prompt_result.messages,
        model="gpt-4",
        temperature=0.7
    )

    # Verify conversion preserves Phase 5 output
    assert len(llm_request.messages) == 2
    assert llm_request.messages[0].role == MessageRole.SYSTEM
    assert llm_request.messages[0].content == "You are helpful"
    assert llm_request.messages[1].role == MessageRole.USER
    assert llm_request.messages[1].content == "Hello"

    # Mock provider response
    mock_response = LLMResponse(
        content="Hello! How can I help?",
        model="gpt-4",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=50, completion_tokens=10)
    )

    # Verify Gateway can process it
    gateway = LLMGateway()
    with patch.object(gateway.provider, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        response = await gateway.generate(
            prompt_result.messages,
            model="gpt-4"
        )

        assert response.content == "Hello! How can I help?"
        assert response.model == "gpt-4"


@pytest.mark.asyncio
async def test_phase5_llmmessage_reuse():
    """Verify Phase 5 LLMMessage is directly reusable by Phase 6."""
    # Phase 5 produces LLMMessage
    msg = LLMMessage(role=MessageRole.USER, content="Test message")

    # Phase 6 should be able to use it directly
    llm_request = LLMRequest(
        messages=[msg],
        model="gpt-4"
    )

    assert llm_request.messages[0] == msg
    assert llm_request.messages[0].role == MessageRole.USER
    assert llm_request.messages[0].content == "Test message"


@pytest.mark.asyncio
async def test_phase5_message_role_compatibility():
    """Verify Phase 5 MessageRole enum is compatible with Phase 6."""
    # All Phase 5 roles should work in Phase 6
    roles = [MessageRole.SYSTEM, MessageRole.USER, MessageRole.ASSISTANT, MessageRole.TOOL]

    for role in roles:
        msg = LLMMessage(role=role, content="Test")
        llm_request = LLMRequest(messages=[msg], model="gpt-4")

        assert llm_request.messages[0].role == role
        assert llm_request.messages[0].role.value in ["system", "user", "assistant", "tool"]
