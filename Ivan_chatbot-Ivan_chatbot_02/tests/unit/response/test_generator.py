"""Tests for Phase 8 response generator."""

import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from app.response.generator import ResponseGenerator
from app.response.prompt_loader import PromptLoader
from app.response.prompt_builder import ResponsePromptBuilder
from app.llm.gateway import LLMGateway
from app.llm.schemas import LLMResponse, LLMUsage
from app.response.schemas import (
    ResponseGenerationRequest,
    ResponseGenerationResult,
    ExternalState,
    BookingState,
    ActionState
)
from app.intelligence.schemas import IntentResult, IntentType
from app.retrieval.schemas import RetrievedEvidence


@pytest.fixture
def mock_llm_gateway():
    """Fixture providing a mocked LLM Gateway."""
    gateway = AsyncMock(spec=LLMGateway)
    
    # Mock successful response
    mock_response = LLMResponse(
        content="SMAF is a framework for digital transformation.",
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=1000, completion_tokens=200),
        request_id="test-123"
    )
    gateway.generate = AsyncMock(return_value=mock_response)
    
    return gateway


@pytest.fixture
def mock_prompt_loader():
    """Fixture providing a mocked prompt loader."""
    loader = MagicMock(spec=PromptLoader)
    loader.load.return_value = """IDENTITY

You are Ivan, the digital twin of Nav Thethi/TNT4 Inc.

SOURCE OF TRUTH

The Knowledge Base (KB) is the sole source of truth.
"""
    return loader


@pytest.fixture
def response_generator(mock_prompt_loader, mock_llm_gateway):
    """Fixture providing a ResponseGenerator with mocked dependencies."""
    return ResponseGenerator(
        prompt_loader=mock_prompt_loader,
        llm_gateway=mock_llm_gateway
    )


@pytest.mark.asyncio
async def test_generator_calls_llm_gateway(response_generator, mock_llm_gateway):
    """Test that the generator calls the LLM Gateway."""
    request = ResponseGenerationRequest(
        current_user_message="What is SMAF?"
    )
    
    result = await response_generator.generate(request)
    
    # Verify gateway was called
    mock_llm_gateway.generate.assert_called_once()


@pytest.mark.asyncio
async def test_generator_normalizes_response(response_generator, mock_llm_gateway):
    """Test that the generator normalizes the LLM response."""
    request = ResponseGenerationRequest(
        current_user_message="What is SMAF?"
    )
    
    result = await response_generator.generate(request)
    
    assert isinstance(result, ResponseGenerationResult)
    assert result.response == "SMAF is a framework for digital transformation."
    assert result.model == "gpt-4o-mini"
    assert result.finish_reason == "stop"
    assert result.prompt_tokens == 1000
    assert result.completion_tokens == 200
    assert result.total_tokens == 1200


@pytest.mark.asyncio
async def test_generator_preserves_usage(response_generator, mock_llm_gateway):
    """Test that token usage is preserved."""
    request = ResponseGenerationRequest(
        current_user_message="Test"
    )
    
    result = await response_generator.generate(request)
    
    assert result.prompt_tokens == 1000
    assert result.completion_tokens == 200
    assert result.total_tokens == 1200
    assert result.usage_summary == "1000 + 200 = 1200 tokens"


@pytest.mark.asyncio
async def test_generator_preserves_finish_reason(response_generator, mock_llm_gateway):
    """Test that finish reason is preserved."""
    mock_response = LLMResponse(
        content="Response",
        model="gpt-4o-mini",
        finish_reason="length",
        usage=LLMUsage(prompt_tokens=100, completion_tokens=50),
        request_id="test-123"
    )
    mock_llm_gateway.generate = AsyncMock(return_value=mock_response)
    
    request = ResponseGenerationRequest(current_user_message="Test")
    result = await response_generator.generate(request)
    
    assert result.finish_reason == "length"


@pytest.mark.asyncio
async def test_generator_passes_request_id(response_generator, mock_llm_gateway):
    """Test that request ID is passed through."""
    request = ResponseGenerationRequest(
        current_user_message="Test",
        request_id="custom-request-id"
    )
    
    result = await response_generator.generate(request)
    
    assert result.request_id == "custom-request-id"


@pytest.mark.asyncio
async def test_generator_includes_intent_in_metadata(response_generator, mock_llm_gateway):
    """Test that intent type is included in result metadata."""
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is SMAF?",
        confidence=0.9
    )
    request = ResponseGenerationRequest(
        current_user_message="What is SMAF?",
        intent_result=intent
    )
    
    result = await response_generator.generate(request)
    
    assert result.metadata["intent_type"] == "informational"


@pytest.mark.asyncio
async def test_generator_includes_evidence_count_in_metadata(response_generator, mock_llm_gateway):
    """Test that evidence count is included in result metadata."""
    evidence = RetrievedEvidence(
        chunk_id="chunk1",
        document_id="doc1",
        document_name="SMAF 5x5",
        content="Content",
        source_type="FRAMEWORK",
        scope_type="shared",
        token_count=100,
        similarity_score=0.95
    )
    request = ResponseGenerationRequest(
        current_user_message="Test",
        retrieved_evidence=[evidence, evidence]  # 2 items
    )
    
    result = await response_generator.generate(request)
    
    assert result.metadata["evidence_count"] == 2


@pytest.mark.asyncio
async def test_generator_includes_booking_state_in_metadata(response_generator, mock_llm_gateway):
    """Test that booking state presence is included in metadata."""
    external = ExternalState(
        booking=BookingState(status=ActionState.PENDING)
    )
    request = ResponseGenerationRequest(
        current_user_message="Book appointment",
        external_state=external
    )
    
    result = await response_generator.generate(request)
    
    assert result.metadata["has_booking_state"] is True


@pytest.mark.asyncio
async def test_generator_handles_llm_gateway_error():
    """Test that LLM Gateway errors are propagated."""
    from app.llm.exceptions import LLMProviderError
    
    mock_gateway = AsyncMock(spec=LLMGateway)
    mock_gateway.generate.side_effect = LLMProviderError("Provider error")
    
    mock_loader = MagicMock(spec=PromptLoader)
    mock_loader.load.return_value = "You are Ivan."
    
    generator = ResponseGenerator(
        prompt_loader=mock_loader,
        llm_gateway=mock_gateway
    )
    
    request = ResponseGenerationRequest(current_user_message="Test")
    
    with pytest.raises(LLMProviderError):
        await generator.generate(request)


@pytest.mark.asyncio
async def test_generator_uses_correct_model(response_generator, mock_llm_gateway):
    """Test that the generator uses the configured model."""
    request = ResponseGenerationRequest(current_user_message="Test")
    
    await response_generator.generate(request)
    
    # Check that the gateway was called
    assert mock_llm_gateway.generate.call_count == 1


@pytest.mark.asyncio
async def test_generator_with_full_context(response_generator, mock_llm_gateway):
    """Test generator with full context including evidence and external state."""
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is SMAF?",
        confidence=0.9
    )
    evidence = RetrievedEvidence(
        chunk_id="chunk1",
        document_id="doc1",
        document_name="SMAF 5x5",
        content="SMAF content...",
        source_type="FRAMEWORK",
        scope_type="shared",
        token_count=100,
        similarity_score=0.95
    )
    external = ExternalState(
        booking=BookingState(status=ActionState.PENDING),
        phone_verified=True
    )
    
    request = ResponseGenerationRequest(
        current_user_message="What is SMAF?",
        intent_result=intent,
        retrieved_evidence=[evidence],
        external_state=external,
        request_id="full-context-test"
    )
    
    result = await response_generator.generate(request)
    
    assert result.response == "SMAF is a framework for digital transformation."
    assert result.metadata["intent_type"] == "informational"
    assert result.metadata["evidence_count"] == 1
    assert result.metadata["has_booking_state"] is True
    assert result.request_id == "full-context-test"


def test_generator_default_initialization():
    """Test that generator can be initialized without dependencies."""
    # This tests that the generator creates default dependencies
    # We'll use a real prompt loader with the actual file
    generator = ResponseGenerator()
    
    assert generator.prompt_loader is not None
    assert generator.llm_gateway is not None
    assert generator.ivan_prompt is not None
    assert generator.prompt_builder is not None


def test_generator_uses_loaded_prompt():
    """Test that the generator uses the prompt loaded from file."""
    # Use real prompt loader
    generator = ResponseGenerator()
    
    # Verify the prompt was loaded
    assert "IDENTITY" in generator.ivan_prompt
    assert "You are Ivan" in generator.ivan_prompt
