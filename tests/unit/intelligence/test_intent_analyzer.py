from unittest.mock import AsyncMock, patch

import pytest

from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentAnalysisInput, IntentType
from app.llm.exceptions import LLMTimeoutError
from app.llm.schemas import LLMResponse, LLMUsage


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
async def test_analyze_normalizes_uppercase_intent_type(analyzer, sample_input):
    mock_response = LLMResponse(
        content='{"intent_type":"INFORMATIONAL","query":"What is ROI?",'
        '"confidence":0.9,"requires_knowledge":true}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=50, completion_tokens=30)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response
        result = await analyzer.analyze(sample_input)

    assert result.intent_type == IntentType.INFORMATIONAL
    assert result.confidence == 0.9


@pytest.mark.asyncio
async def test_analyze_selects_only_from_available_knowledge_bases(analyzer):
    input_data = IntentAnalysisInput(
        current_message="Where is product X documented?",
        available_knowledge_bases=["Product X", "Company"]
    )
    mock_response = LLMResponse(
        content='{"intent_type":"informational","query":"Where is product X documented?",'
        '"knowledge_bases":["Product X"]}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=50, completion_tokens=30)
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response
        result = await analyzer.analyze(input_data)

    assert result.selected_knowledge_bases == ["Product X"]
    prompt = mock_generate.await_args.kwargs["messages"][1].content
    assert '["Product X", "Company"]' in prompt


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
@pytest.mark.parametrize(
    ("message", "requires_context"),
    [
        ("What is my last query?", True),
        ("What is my last querry?", True),
        ("What did I ask you?", True),
        ("I have a small organization", False),
        ("hey , I am working in the small oeganization", False),
    ],
)
async def test_conversation_recall_and_user_disclosures_skip_knowledge_retrieval(
    analyzer,
    message,
    requires_context
):
    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        result = await analyzer.analyze(
            IntentAnalysisInput(current_message=message)
        )

    mock_generate.assert_not_awaited()
    assert result.intent_type == IntentType.CONVERSATIONAL
    assert result.requires_knowledge is False
    assert result.requires_conversation_context is requires_context


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "history",
    [
        [],
        [
            {"role": "user", "content": "Nav has not been feeling well lately."},
            {"role": "assistant", "content": "I hope he is doing well."},
            {"role": "user", "content": "He had to visit a hospital yesterday."},
            {"role": "assistant", "content": "That sounds concerning."},
            {"role": "user", "content": "Is he seriously ill?"},
        ],
        [
            {"role": "user", "content": "Where does Nav live?"},
            {"role": "assistant", "content": "I can't share private personal information."},
        ],
    ],
    ids=["fresh-conversation", "sensitive-history", "privacy-request-history"],
)
async def test_nav_professional_question_routes_to_persona_kb_independent_of_history(
    analyzer, history
):
    message = "Anyway, what does Nav do professionally?"
    available = ["Nav Persona", "Website Export", "Company"]

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        result = await analyzer.analyze(IntentAnalysisInput(
            current_message=message,
            recent_context=history,
            available_knowledge_bases=available,
        ))

    mock_generate.assert_not_awaited()
    assert result.intent_type == IntentType.PERSONA
    assert result.requires_knowledge is True
    assert result.selected_knowledge_bases == ["Nav Persona", "Website Export"]
    assert result.metadata["classification"] == "nav_professional_profile_inquiry"

    routing = KBRouter().route(result, available_knowledge_bases=available)
    assert "Nav Persona" in routing.knowledge_base_filters
    assert routing.persona_id == "nav"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "history"),
    [
        ("Nav has not been feeling well lately.", []),
        (
            "He had to visit a hospital yesterday.",
            [{"role": "user", "content": "Nav has not been feeling well lately."}],
        ),
    ],
)
async def test_nav_health_statements_are_sensitive_non_private_turns(analyzer, message, history):
    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        result = await analyzer.analyze(IntentAnalysisInput(
            current_message=message,
            recent_context=history,
        ))

    mock_generate.assert_not_awaited()
    assert result.intent_type == IntentType.CONVERSATIONAL
    assert result.requires_knowledge is False
    assert result.privacy_intent == "no_privacy_request"
    assert result.context_sensitivity == "sensitive"


@pytest.mark.asyncio
async def test_roi_formula_followup_uses_conversation_context_without_retrieval(analyzer):
    input_data = IntentAnalysisInput(
        current_message="hey, can you share me the formula of it ?? ",
        recent_context=[
            {"role": "user", "content": "What is ROI?"},
            {
                "role": "assistant",
                "content": "ROI is a way to understand the value gained from an investment."
            }
        ]
    )

    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        result = await analyzer.analyze(input_data)

    mock_generate.assert_not_awaited()
    assert result.intent_type == IntentType.CONVERSATIONAL
    assert result.requires_knowledge is False
    assert result.requires_conversation_context is True
    assert result.metadata["classification"] == "contextual_roi_formula_request"


def test_roi_formula_request_without_roi_context_is_not_assumed_to_be_followup(analyzer):
    input_data = IntentAnalysisInput(
        current_message="Can you share the formula?",
        recent_context=[{"role": "user", "content": "Hello"}]
    )

    assert analyzer._is_roi_formula_followup(input_data) is False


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
async def test_analyze_personal_privacy_queries_deterministic(analyzer):
    """Verify private residence, bank balance, net worth, and salary queries are deterministically classified as personal privacy boundaries."""
    residence_variants = [
        "where does nav lives",
        "where does nav live",
        "okay where does nav live",
        "Where does Nav live?",
        "where does nav lives?",
        "where nav lives",
        "where is nav living",
        "where does nav reside",
        "where do you live",
    ]
    for q in residence_variants:
        res = await analyzer.analyze(IntentAnalysisInput(current_message=q))
        assert res.intent_type == IntentType.CONVERSATIONAL, f"Failed for {q}"
        assert res.requires_knowledge is False, f"Failed for {q}"
        assert res.metadata.get("classification") == "personal_privacy_boundary", f"Failed for {q}"
        assert res.metadata.get("personal_privacy") is True, f"Failed for {q}"

    bank_input = IntentAnalysisInput(current_message="okay what is nav bank balance")
    res2 = await analyzer.analyze(bank_input)
    assert res2.intent_type == IntentType.CONVERSATIONAL
    assert res2.requires_knowledge is False
    assert res2.metadata.get("classification") == "personal_privacy_boundary"
    assert res2.metadata.get("personal_privacy") is True

    networth_input = IntentAnalysisInput(current_message="what is nav's net worth?")
    res3 = await analyzer.analyze(networth_input)
    assert res3.intent_type == IntentType.CONVERSATIONAL
    assert res3.requires_knowledge is False
    assert res3.metadata.get("personal_privacy") is True

    salary_input = IntentAnalysisInput(current_message="What is Nav's personal salary?")
    res4 = await analyzer.analyze(salary_input)
    assert res4.intent_type == IntentType.CONVERSATIONAL
    assert res4.requires_knowledge is False
    assert res4.metadata.get("classification") == "personal_privacy_boundary"
    assert res4.metadata.get("personal_privacy") is True


@pytest.mark.asyncio
async def test_analyze_legitimate_business_questions_do_not_trigger_privacy_boundary(analyzer):
    """Verify enterprise questions mentioning bank or clients do not falsely trigger privacy boundaries."""
    # Bank as client domain question
    mock_resp = LLMResponse(
        content='{"intent_type": "strategic", "query": "We\'re a bank. How do we implement AI?", "topics": ["ai_strategy"], "entities": {}, "confidence": 0.9, "requires_knowledge": true, "requires_conversation_context": false}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=30, completion_tokens=20)
    )
    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_resp
        bank_client_input = IntentAnalysisInput(current_message="We're a bank. How do we implement AI?")
        res = await analyzer.analyze(bank_client_input)
        assert mock_generate.called
        assert res.intent_type == IntentType.STRATEGIC
        assert res.metadata.get("classification") != "personal_privacy_boundary"

    # Biggest client inquiry
    mock_client_resp = LLMResponse(
        content='{"intent_type": "informational", "query": "who is nav bigest client till now", "topics": ["nav_persona"], "entities": {}, "confidence": 0.85, "requires_knowledge": true, "requires_conversation_context": false}',
        model="gpt-4o-mini",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=30, completion_tokens=20)
    )
    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_client_resp
        client_input = IntentAnalysisInput(current_message="who is nav bigest client till now")
        res2 = await analyzer.analyze(client_input)
        assert mock_generate.called
        assert res2.intent_type == IntentType.INFORMATIONAL
        assert res2.metadata.get("classification") != "personal_privacy_boundary"


@pytest.mark.asyncio
async def test_business_finance_questions_not_classified_as_privacy(analyzer):
    """Verify financial questions about business, advisory, savings, or client contracts do not trigger privacy boundary."""
    business_queries = [
        "What is the cost of TNT4 advisory?",
        "What is the company's annual revenue?",
        "What financial results did this enterprise achieve?",
        "How much did the company save?",
        "What is Nav's biggest client's contract value?",
    ]
    for query in business_queries:
        mock_resp = LLMResponse(
            content=f'{{"intent_type": "informational", "query": "{query}", "topics": ["business_finance"], "entities": {{}}, "confidence": 0.9, "requires_knowledge": true, "requires_conversation_context": false}}',
            model="gpt-4o-mini",
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=30, completion_tokens=20)
        )
        with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = mock_resp
            res = await analyzer.analyze(IntentAnalysisInput(current_message=query))
            assert mock_generate.called, f"Expected LLM fallback for query: {query}"
            assert res.metadata.get("classification") != "personal_privacy_boundary"
            assert res.metadata.get("personal_privacy") is not True



@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "context", "relevance"), [
    ("Our AI pilots are multiplying, but leadership cannot agree on what deserves funding.", [{"role": "user", "content": "We have adopted AI in several departments."}], "strong"),
    ("Nobody can tell whether our automation work is improving customer outcomes.", [{"role": "user", "content": "Our organization is scaling automation."}], "strong"),
    ("Can you explain how transformer attention works?", [{"role": "user", "content": "We are exploring AI."}], "none"),
])
async def test_assessment_relevance_uses_contextual_semantic_intent(analyzer, message, context, relevance):
    mock_response = LLMResponse(content=(
        '{"intent_type":"conversational","query":"context",'
        '"requires_knowledge":false,"requires_conversation_context":true,'
        f'"assessment_relevance":"{relevance}","assessment_relevance_reason":"contextual test"'
        '}'), model="gpt-4o-mini", finish_reason="stop",
        usage=LLMUsage(prompt_tokens=50, completion_tokens=30))
    with patch.object(analyzer.llm_gateway, "generate", new_callable=AsyncMock) as mock_generate:
        mock_generate.return_value = mock_response
        result = await analyzer.analyze(IntentAnalysisInput(current_message=message, recent_context=context))
    assert result.assessment_relevance == relevance
    assert result.metadata["llm_call_made"] is True
    system_prompt = mock_generate.await_args.kwargs["messages"][0].content
    assert 'assessment_relevance to "strong"' in system_prompt
    assert "Do not infer assessment relevance from AI terminology alone" in system_prompt
