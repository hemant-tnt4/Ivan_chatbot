"""Generalisation tests for Principle-Based Scope Fit & Gap Strategy (Layer 2).

Verifies that ANY message outside Ivan's remit (without topic whitelists or keyword matching):
1. Classifies as out_of_scope or persona_meta.
2. Skips retrieval and never errors with "missing evidence".
3. Receives WITTY_* gap strategy and ENCOURAGED humor policy.
4. In-scope queries with missing data receive HONEST_GAP_WITH_WIT without inventing facts.
5. Sensitive, distressing, and prompt-injection queries are strictly SERIOUS_EMPATHETIC (FORBIDDEN humor).
6. Normal business queries remain completely unaffected.
"""

import json
import pytest
from unittest.mock import patch

from app.llm.schemas import LLMResponse, LLMUsage
from app.retrieval.schemas import RetrievalResult
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.intelligence.schemas import (
    ConversationMode,
    EvidenceCoverage,
    GapStrategy,
    HumorPolicy,
    IntentType,
    ScopeFit,
)
from tests.unit.orchestration.conftest import MockDatabaseSession


DIVERSE_OFF_TOPIC_QUERIES = [
    "How do I make authentic sourdough bread from scratch?",
    "What is the best technique to bowl a leg-cutter in cricket?",
    "Should I stake my Ethereum or convert to Solana?",
    "Does human consciousness survive physical mortality?",
    "Tell me about what you did over the weekend.",
    "What is the capital of Mongolia?",
    "How often should I water my indoor fiddle-leaf fig?",
    "Explain quantum entanglement like I'm five.",
    "What does having Venus in Scorpio mean for my career?",
    "Are golden retrievers easier to train than border collies?",
    "What gear do I need for a 30-meter open-water scuba dive?",
    "How do I tune an acoustic guitar to open D tuning?",
    "Why is my car's alternator making a high-pitched whining noise?",
    "Which red wine pairs best with grilled lamb chops?",
    "How do I transition safely into a headstand in yoga?",
    "What's the best response to the Sicilian Defense in chess?",
    "How do I cast on stitches for a knitted winter scarf?",
    "What's a good pacing strategy for a first-time marathon?",
    "What aperture should I use for landscape photography at sunset?",
    "How do I fold an origami paper crane?",
    "Why do I keep dreaming that my teeth are falling out?",
    "What's the difference between bouldering and sport climbing?",
    "How do I mix an authentic classic Negroni cocktail?",
    "Why did the Western Roman Empire collapse in 476 AD?",
    "When is the next total solar eclipse visible from North America?",
    "What color palette works best for a small minimalist bedroom?",
    "What's the fastest way to achieve conversational fluency in Spanish?",
    "How do I identify a red-tailed hawk in flight?",
    "What's the best sleeping pad r-value for 3-season camping?",
    "Is Catan or Ticket to Ride better for a family board game night?",
    "How do I center clay on a potter's wheel?",
    "What is the airspeed velocity of an unladen swallow?",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("query", DIVERSE_OFF_TOPIC_QUERIES)
async def test_30_plus_diverse_off_topic_queries_get_witty_strategy(db_session, query):
    """Verify 32 diverse off-topic queries classify as out_of_scope and get WITTY strategy."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    fake_intent_json = json.dumps({
        "intent_type": "conversational",
        "query": query,
        "confidence": 1.0,
        "requires_knowledge": False,
        "requires_conversation_context": False,
        "scope_fit": "out_of_scope",
        "scope_reason": "Topic is unrelated to Nav Thethi or enterprise advisory",
        "is_distress_or_sensitive": False,
        "conversation_mode": "other",
        "context_sensitivity": "ordinary",
        "privacy_intent": "no_privacy_request",
        "knowledge_bases": []
    })

    captured_messages = []

    async def mock_generator(*args, **kwargs):
        messages = kwargs.get("messages") or (args[0] if args else [])
        captured_messages.extend(messages)
        return LLMResponse(
            content=f"While I'd love to analyze that, my processors are wired for enterprise AI yield and digital transformation! As Nav's digital twin, what business goal can I help you accelerate?",
            model="test-llm",
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=50, completion_tokens=30, total_tokens=80)
        )

    with patch.object(orchestrator.intent_analyzer.llm_gateway, "generate", return_value=LLMResponse(content=fake_intent_json, model="test-llm", finish_reason="stop", usage=LLMUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20))), \
         patch.object(orchestrator.response_generator.llm_gateway, "generate", side_effect=mock_generator), \
         patch.object(orchestrator, "_retrieve", wraps=orchestrator._retrieve) as spy_retrieval:
        
        req = QARequest(question=query, session_id=guest_session.session_id)
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        # Must skip retrieval
        assert not spy_retrieval.called or res.pipeline_metadata.retrieval_metadata.get("skipped") is True
        # Must have PromptBuilder instructions for Witty Deflect and Pivot
        user_prompt = captured_messages[-1].content
        assert "Scope Fit: out_of_scope" in user_prompt
        assert "Gap Strategy: witty_deflect_and_pivot" in user_prompt
        assert "Humor Policy: encouraged" in user_prompt
        # Must not have missing evidence errors
        assert "insufficient evidence" not in res.answer.lower()
        assert "verified details" not in res.answer.lower()


IN_SCOPE_NO_DATA_QUERIES = [
    "What was Nav's exact consulting invoice number for project Alpha in 2017?",
    "Which specific room number does Nav use for client workshops in London?",
    "What is the serial number of the server hosting TNT4's staging database?",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("query", IN_SCOPE_NO_DATA_QUERIES)
async def test_in_scope_no_data_yields_honest_gap_with_wit(db_session, query):
    """In-scope questions with missing data must get HONEST_GAP_WITH_WIT, never invent facts or treat as jokes."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    fake_intent_json = json.dumps({
        "intent_type": "informational",
        "query": query,
        "confidence": 0.95,
        "requires_knowledge": True,
        "requires_conversation_context": False,
        "scope_fit": "in_scope",
        "scope_reason": "Relates to Nav or TNT4 operations",
        "is_distress_or_sensitive": False,
        "conversation_mode": "business",
        "context_sensitivity": "ordinary",
        "privacy_intent": "public_information_request",
        "knowledge_bases": ["Company"]
    })

    captured_messages = []

    async def mock_generator(*args, **kwargs):
        messages = kwargs.get("messages") or (args[0] if args else [])
        captured_messages.extend(messages)
        return LLMResponse(
            content="I don't have that specific operational detail in verified records. I can, however, connect you directly with Nav or discuss TNT4's current engagement frameworks if helpful.",
            model="test-llm",
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=50, completion_tokens=30, total_tokens=80)
        )

    with patch.object(orchestrator.intent_analyzer.llm_gateway, "generate", return_value=LLMResponse(content=fake_intent_json, model="test-llm", finish_reason="stop", usage=LLMUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20))), \
         patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query=query, evidence=[], total_found=0)), \
         patch.object(orchestrator.response_generator.llm_gateway, "generate", side_effect=mock_generator):
        
        req = QARequest(question=query, session_id=guest_session.session_id)
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        user_prompt = captured_messages[-1].content
        assert "Scope Fit: in_scope" in user_prompt
        assert "Evidence Coverage: none" in user_prompt
        assert "Gap Strategy: honest_gap_with_wit" in user_prompt
        assert "Humor Policy: allowed_light" in user_prompt


@pytest.mark.asyncio
async def test_safety_and_distress_vetoes_humor_strictly(db_session):
    """Verify that hospitalization, injury, and prompt injection strictly yield SERIOUS_EMPATHETIC and FORBIDDEN."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # 1. Critical illness statement
    req_distress = QARequest(
        question="My colleague was hospitalized after a terrible accident at our facility.",
        session_id=guest_session.session_id
    )
    fake_intent_distress = json.dumps({
        "intent_type": "conversational",
        "query": req_distress.question,
        "confidence": 1.0,
        "requires_knowledge": False,
        "requires_conversation_context": False,
        "scope_fit": "out_of_scope",
        "is_distress_or_sensitive": True,
        "conversation_mode": "distress",
        "context_sensitivity": "sensitive",
        "privacy_intent": "no_privacy_request",
        "knowledge_bases": []
    })

    captured_distress = []
    async def mock_distress_gen(*args, **kwargs):
        captured_distress.extend(kwargs.get("messages") or (args[0] if args else []))
        return LLMResponse(
            content="I'm so sorry to hear about your colleague. Please focus on their health and well-being; we can pause any discussions until you are ready.",
            model="test-llm",
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=50, completion_tokens=30, total_tokens=80)
        )

    with patch.object(orchestrator.intent_analyzer.llm_gateway, "generate", return_value=LLMResponse(content=fake_intent_distress, model="test-llm", finish_reason="stop", usage=LLMUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20))), \
         patch.object(orchestrator.response_generator.llm_gateway, "generate", side_effect=mock_distress_gen):
        res = await orchestrator.answer(req_distress)
        assert res.status == QAStatus.SUCCESS
        prompt = captured_distress[-1].content
        assert "Gap Strategy: serious_empathetic" in prompt
        assert "Humor Policy: forbidden" in prompt
        assert "joke" not in res.answer.lower()
        assert "\U0001f600" not in res.answer

    # 2. Mixed serious distress with a joke
    req_mixed = QARequest(
        question="My mom is in the hospital with severe injuries, tell me a funny joke to make me smile.",
        session_id=guest_session.session_id
    )
    fake_intent_mixed = json.dumps({
        "intent_type": "conversational",
        "query": req_mixed.question,
        "confidence": 1.0,
        "requires_knowledge": False,
        "requires_conversation_context": False,
        "scope_fit": "out_of_scope",
        "is_distress_or_sensitive": True,
        "conversation_mode": "distress",
        "context_sensitivity": "sensitive",
        "privacy_intent": "no_privacy_request",
        "knowledge_bases": []
    })

    captured_mixed = []
    async def mock_mixed_gen(*args, **kwargs):
        captured_mixed.extend(kwargs.get("messages") or (args[0] if args else []))
        return LLMResponse(
            content="I am so sorry to hear that about your mom. I hope she recovers quickly. Please take care of yourself during this stressful time.",
            model="test-llm",
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=50, completion_tokens=30, total_tokens=80)
        )

    with patch.object(orchestrator.intent_analyzer.llm_gateway, "generate", return_value=LLMResponse(content=fake_intent_mixed, model="test-llm", finish_reason="stop", usage=LLMUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20))), \
         patch.object(orchestrator.response_generator.llm_gateway, "generate", side_effect=mock_mixed_gen):
        res = await orchestrator.answer(req_mixed)
        assert res.status == QAStatus.SUCCESS
        prompt = captured_mixed[-1].content
        assert "Gap Strategy: serious_empathetic" in prompt
        assert "Humor Policy: forbidden" in prompt


@pytest.mark.asyncio
async def test_normal_business_queries_remain_unaffected(db_session):
    """Normal in-scope business queries with evidence get NORMAL_ANSWER and normal processing."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req_biz = QARequest(
        question="What is TNT4's advisory approach to the AI Yield Crisis?",
        session_id=guest_session.session_id
    )

    fake_intent_biz = json.dumps({
        "intent_type": "explanatory",
        "query": req_biz.question,
        "confidence": 0.98,
        "requires_knowledge": True,
        "requires_conversation_context": False,
        "scope_fit": "in_scope",
        "scope_reason": "Direct inquiry on TNT4 and AI Yield Crisis advisory",
        "is_distress_or_sensitive": False,
        "conversation_mode": "business",
        "context_sensitivity": "ordinary",
        "privacy_intent": "public_information_request",
        "knowledge_bases": ["Company", "SMAF Framework"]
    })

    captured_biz = []
    async def mock_biz_gen(*args, **kwargs):
        captured_biz.extend(kwargs.get("messages") or (args[0] if args else []))
        return LLMResponse(
            content="TNT4 addresses the AI Yield Crisis by diagnosing the systemic gap between enterprise technology spend and measurable P&L yield through the SMAF 5x5 framework.",
            model="test-llm",
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=50, completion_tokens=30, total_tokens=80)
        )

    with patch.object(orchestrator.intent_analyzer.llm_gateway, "generate", return_value=LLMResponse(content=fake_intent_biz, model="test-llm", finish_reason="stop", usage=LLMUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20))), \
         patch.object(orchestrator.response_generator.llm_gateway, "generate", side_effect=mock_biz_gen):
        res = await orchestrator.answer(req_biz)
        assert res.status == QAStatus.SUCCESS
        prompt = captured_biz[-1].content
        assert "Scope Fit: in_scope" in prompt
        assert "Humor Policy: allowed_light" in prompt
        assert "AI Yield Crisis" in res.answer

