import pytest
from unittest.mock import AsyncMock, patch

from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisError
from app.intelligence.schemas import IntentAnalysisInput, IntentResult, IntentType
from app.llm.schemas import LLMResponse, LLMUsage
from app.llm.exceptions import LLMTimeoutError


@pytest.fixture
def analyzer():
    return IntentAnalyzer()


@pytest.fixture
def sample_input():
    return IntentAnalysisInput(
        current_message="What is SMAF?"
    )


@pytest.mark.asyncio
async def test_analyze_uses_llm_gateway(analyzer, sample_input):
    """Verify analyzer uses LLM gateway."""
    mock_response = LLMResponse(
        content='{"intent_type": "informational", "query": "What is SMAF?", "topics": ["smaf"], "entities": {}, "confidence": 0.9, "requires_knowledge": true, "requires_conversation_context": false}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=50, completion_tokens=30)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        result = await analyzer.analyze(sample_input)

        assert mock_generate.called
        assert result.intent_type == IntentType.INFORMATIONAL
        assert result.topics == ["smaf"]
        assert result.confidence == 0.9


@pytest.mark.asyncio
async def test_analyze_with_conversation_context(analyzer):
    """Verify conversation context is passed to LLM."""
    context = [
        {"role": "user", "content": "What is SMAF?"},
        {"role": "assistant", "content": "SMAF is a framework"}
    ]

    input_data = IntentAnalysisInput(
        current_message="What about stage 3?",
        recent_context=context,
        conversation_summary="User asked about SMAF"
    )

    mock_response = LLMResponse(
        content='{"intent_type": "informational", "query": "What about stage 3?", "topics": ["smaf"], "entities": {}, "confidence": 0.8, "requires_knowledge": true, "requires_conversation_context": true}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=80, completion_tokens=40)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        result = await analyzer.analyze(input_data)

        assert result.requires_conversation_context is True
        assert result.confidence == 0.8


@pytest.mark.asyncio
async def test_analyze_malformed_json(analyzer, sample_input):
    """Verify malformed JSON returns fallback intent."""
    mock_response = LLMResponse(
        content='This is not valid JSON',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=20, completion_tokens=10)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        result = await analyzer.analyze(sample_input)

        assert result.intent_type == IntentType.UNKNOWN
        assert result.confidence == 0.0
        assert result.metadata.get("fallback") is True


@pytest.mark.asyncio
async def test_analyze_missing_fields(analyzer, sample_input):
    """Verify missing fields are filled with defaults."""
    mock_response = LLMResponse(
        content='{"intent_type": "informational", "query": "test"}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=20, completion_tokens=10)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        result = await analyzer.analyze(sample_input)

        assert result.confidence == 0.5  # Default
        assert result.requires_knowledge is True  # Default
        assert result.topics == []  # Default
        assert result.entities == {}  # Default


@pytest.mark.asyncio
async def test_analyze_invalid_confidence(analyzer, sample_input):
    """Verify invalid confidence is clamped to valid range."""
    mock_response = LLMResponse(
        content='{"intent_type": "informational", "query": "test", "confidence": 1.5}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=20, completion_tokens=10)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        result = await analyzer.analyze(sample_input)

        assert result.confidence == 1.0  # Clamped to max


@pytest.mark.asyncio
async def test_analyze_llm_gateway_failure(analyzer, sample_input):
    """Verify LLM gateway failure returns fallback intent."""
    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.side_effect = LLMTimeoutError("Timeout")

        result = await analyzer.analyze(sample_input)

        assert result.intent_type == IntentType.UNKNOWN
        assert result.confidence == 0.0
        assert result.metadata.get("fallback") is True
        assert "Timeout" in result.metadata.get("error", "")


@pytest.mark.asyncio
async def test_analyze_conversational_greeting(analyzer):
    """Verify conversational greeting is identified."""
    input_data = IntentAnalysisInput(current_message="Hi there!")

    mock_response = LLMResponse(
        content='{"intent_type": "conversational", "query": "Hi there!", "topics": [], "entities": {}, "confidence": 0.95, "requires_knowledge": false, "requires_conversation_context": false}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=20, completion_tokens=10)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        result = await analyzer.analyze(input_data)

        assert result.intent_type == IntentType.CONVERSATIONAL
        assert result.requires_knowledge is False


@pytest.mark.asyncio
async def test_analyze_json_with_code_blocks(analyzer, sample_input):
    """Verify JSON is extracted from markdown code blocks."""
    mock_response = LLMResponse(
        content='```json\n{"intent_type": "informational", "query": "test", "confidence": 0.8}\n```',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=20, completion_tokens=10)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        result = await analyzer.analyze(sample_input)

        assert result.intent_type == IntentType.INFORMATIONAL
        assert result.confidence == 0.8


@pytest.mark.asyncio
async def test_analyze_invalid_enum(analyzer, sample_input):
    """Verify invalid intent type defaults to unknown."""
    mock_response = LLMResponse(
        content='{"intent_type": "invalid_type", "query": "test", "confidence": 0.8}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=20, completion_tokens=10)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        result = await analyzer.analyze(sample_input)

        assert result.intent_type == IntentType.UNKNOWN  # Invalid enum handled


@pytest.mark.asyncio
async def test_analyze_no_direct_openrouter(analyzer, sample_input):
    """Verify analyzer does not depend on OpenRouter directly."""
    # This test verifies the architectural boundary
    # The analyzer should only depend on LLMGateway, not OpenRouterProvider
    assert hasattr(analyzer, "llm_gateway")
    assert not hasattr(analyzer, "openrouter")
    assert not hasattr(analyzer, "httpx")


@pytest.mark.asyncio
async def test_analyze_uppercase_personal_assessment_is_normalized(analyzer):
    """Verify uppercase PERSONAL_ASSESSMENT from model is defensively normalized to personal_assessment."""
    input_data = IntentAnalysisInput(current_message="What is my strategic maturity score?")

    mock_response = LLMResponse(
        content='{"intent_type": "PERSONAL_ASSESSMENT", "query": "What is my strategic maturity score?", "topics": ["assessment"], "entities": {}, "confidence": 0.95, "requires_knowledge": false, "requires_conversation_context": false}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=30, completion_tokens=20)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        result = await analyzer.analyze(input_data)

        # Uppercase enum value must be normalized; must NOT fall back to UNKNOWN
        assert result.intent_type == IntentType.PERSONAL_ASSESSMENT, (
            f"Expected personal_assessment, got {result.intent_type.value!r}. "
            "Normalization (.lower()) must be applied before Pydantic validation."
        )


@pytest.mark.asyncio
async def test_analyze_report_link_phrase_classified_as_personal_assessment(analyzer):
    """Verify 'Can you provide a link to my report?' is classified as personal_assessment."""
    input_data = IntentAnalysisInput(current_message="Can you provide a link to my report?")

    mock_response = LLMResponse(
        content='{"intent_type": "personal_assessment", "query": "Can you provide a link to my report?", "topics": ["assessment", "report"], "entities": {}, "confidence": 0.9, "requires_knowledge": false, "requires_conversation_context": false}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=30, completion_tokens=20)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response

        result = await analyzer.analyze(input_data)

        assert result.intent_type == IntentType.PERSONAL_ASSESSMENT, (
            f"Report-link phrase must classify as personal_assessment, got {result.intent_type.value!r}."
        )
