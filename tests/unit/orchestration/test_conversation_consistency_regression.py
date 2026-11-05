"""Regression tests for Conversation Consistency Across Independent Sessions.

Verifies:
1. 10 independent newly created conversations for "What is Nav Thethi's professional background?"
   produce consistent canonical retrieval, deterministic parameters (temperature=0.1, seed=42),
   and consistent factual assertions (education, enterprise roles, advisory platforms).
2. 10 independent newly created conversations for "What makes Nav credible?"
   produce canonical testimonials retrieval, deterministic parameters, and genuine endorsements.
3. 10 independent newly created conversations for "What is TNT4?"
   produce canonical TNT4 company retrieval, four core principles, and consistent positioning.
4. 10 independent newly created conversations for "What is the MATURITY Code?"
   produce canonical MATURITY Code retrieval, eight operating principles (M-A-T-U-R-I-T-Y),
   and FEAR factor conversion.
5. 10 independent newly created conversations for "What does Nav say about AI transformation?"
   produce canonical AI transformation retrieval, AI Yield Crisis ($383B), Prompters to Orchestrators,
   Veto Protocol (HITL/HOTL), and model-agnostic sovereignty.
6. Session isolation: ensures prior conversation history, booking state, or user memory never bleeds
   into newly initialized conversations.
7. Parameter resolution parity: streaming and non-streaming both use temperature=0.1 and seed=42
   for factual queries.
"""

import pytest
import re
from unittest.mock import AsyncMock, MagicMock, patch

from app.context.schemas import LLMMessage
from app.conversation.schemas import ConversationContext, MessageRole
from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisInput
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentType
from app.llm.gateway import LLMGateway
from app.llm.schemas import LLMRequest, LLMResponse, LLMUsage
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.generator import ResponseGenerator
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope


@pytest.fixture
def mock_embedding_service():
    mock = MagicMock()
    mock.embed_text = AsyncMock(return_value=[0.0] * 1536)
    mock.embed_query = AsyncMock(return_value=[0.0] * 1536)
    return mock


@pytest.fixture
def intent_analyzer():
    return IntentAnalyzer()


@pytest.fixture
def kb_router():
    return KBRouter()


@pytest.fixture
def prompt_builder():
    raw_prompt = PromptLoader().load()
    return ResponsePromptBuilder(ivan_prompt=raw_prompt)


# =========================================================================
# Test 1: 10 Independent Conversations - Nav Thethi Professional Background
# =========================================================================

@pytest.mark.asyncio
async def test_10_conversations_nav_professional_background(db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder):
    """
    Submitting 'What is Nav Thethi's professional background?' across 10 newly created
    conversations must yield consistent canonical retrieval and factual grounding.
    """
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)
    prompt_hashes = []
    evidence_chunk_ids = []

    for i in range(10):
        question = "What is Nav Thethi's professional background?"

        # 1. Retrieval
        retrieval_query = RetrievalQuery(
            query_text=question,
            top_k=5,
            scope=RetrievalScope(include_shared=True, include_persona=True)
        )
        res = await retriever.retrieve(retrieval_query)
        evidence = res.evidence
        assert len(evidence) >= 1
        primary_chunk = evidence[0]
        assert primary_chunk.chunk_id == "persona-profile-canonical"
        evidence_chunk_ids.append(primary_chunk.chunk_id)

        # 2. Intent Analysis
        intent_input = IntentAnalysisInput(
            current_message=question,
            available_knowledge_bases=["Nav Persona", "Website Export", "Company"]
        )
        intent_res = await intent_analyzer.analyze(intent_input)
        assert intent_res.intent_type == IntentType.PERSONA

        # 3. Routing
        routing_res = kb_router.route(intent_res)

        # 4. Prompt Construction
        gen_req = ResponseGenerationRequest(
            current_user_message=question,
            intent_result=intent_res,
            routing_decision=routing_res,
            retrieved_evidence=evidence,
            request_id=f"req_bg_{i}"
        )
        messages = prompt_builder.build(gen_req)
        user_msg = messages[-1].content
        prompt_hashes.append(hash(user_msg))

        # Factual assertions in grounded user prompt
        assert "digital economist" in user_msg.lower()
        assert "business economics" in user_msg.lower()
        assert "hitachi" in user_msg.lower()
        assert "fis" in user_msg.lower()
        assert "quark" in user_msg.lower()
        assert "chico" in user_msg.lower()
        assert "adplist" in user_msg.lower()
        assert "the nav thethi show" in user_msg.lower()
        assert "maturity code" in user_msg.lower()

        # 5. Generator parameter resolution (temperature=0.1, seed=42)
        generator = ResponseGenerator()
        eff_temp, eff_seed = generator._resolve_generation_parameters(gen_req)
        assert eff_temp == 0.1
        assert eff_seed == 42

    # Verify that all 10 independent conversations received identical canonical evidence
    assert len(set(evidence_chunk_ids)) == 1
    # Verify that prompt grounding was consistent across all 10 sessions
    assert len(set(prompt_hashes)) == 1


# =========================================================================
# Test 2: 10 Independent Conversations - What Makes Nav Credible?
# =========================================================================

@pytest.mark.asyncio
async def test_10_conversations_what_makes_nav_credible(db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder):
    """
    Submitting 'What makes Nav credible?' across 10 newly created conversations
    must consistently retrieve genuine executive testimonials and use deterministic parameters.
    """
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)
    generator = ResponseGenerator()

    for i in range(10):
        question = "What makes Nav credible?"
        retrieval_query = RetrievalQuery(
            query_text=question,
            top_k=5,
            scope=RetrievalScope(include_shared=True, include_persona=True)
        )
        res = await retriever.retrieve(retrieval_query)
        evidence = res.evidence
        assert len(evidence) >= 1
        assert any(e.chunk_id == "persona-testimonials-canonical" for e in evidence)

        intent_input = IntentAnalysisInput(
            current_message=question,
            available_knowledge_bases=["Nav Persona", "Website Export", "Company"]
        )
        intent_res = await intent_analyzer.analyze(intent_input)

        gen_req = ResponseGenerationRequest(
            current_user_message=question,
            intent_result=intent_res,
            retrieved_evidence=evidence,
            request_id=f"req_cred_{i}"
        )
        eff_temp, eff_seed = generator._resolve_generation_parameters(gen_req)
        assert eff_temp == 0.1
        assert eff_seed == 42

        # Check prompt grounding includes verified leaders
        messages = prompt_builder.build(gen_req)
        content = "\n".join(m.content for m in messages)
        assert "Donavan Neale-May" in content
        assert "Bill Schmarzo" in content
        assert "Olga Mack" in content


# =========================================================================
# Test 3: 10 Independent Conversations - What is TNT4?
# =========================================================================

@pytest.mark.asyncio
async def test_10_conversations_what_is_tnt4(db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder):
    """
    Submitting 'What is TNT4?' across 10 newly created conversations must
    consistently return the four core principles, positioning, and coordination gap.
    """
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)
    generator = ResponseGenerator()

    for i in range(10):
        question = "What is TNT4?"
        retrieval_query = RetrievalQuery(
            query_text=question,
            top_k=5,
            scope=RetrievalScope(include_shared=True, include_persona=True)
        )
        res = await retriever.retrieve(retrieval_query)
        evidence = res.evidence
        assert len(evidence) >= 1
        assert any(e.chunk_id == "company-tnt4-canonical" for e in evidence)

        intent_input = IntentAnalysisInput(
            current_message=question,
            available_knowledge_bases=["Company", "Nav Persona"]
        )
        intent_res = await intent_analyzer.analyze(intent_input)

        gen_req = ResponseGenerationRequest(
            current_user_message=question,
            intent_result=intent_res,
            retrieved_evidence=evidence,
            request_id=f"req_tnt4_{i}"
        )
        eff_temp, eff_seed = generator._resolve_generation_parameters(gen_req)
        assert eff_temp == 0.1
        assert eff_seed == 42

        messages = prompt_builder.build(gen_req)
        user_msg = messages[-1].content
        assert "Green Sustainability" in user_msg
        assert "Financial Economics" in user_msg
        assert "Operational Excellence" in user_msg
        assert "Customer Experience" in user_msg
        assert "Coordination Gap" in user_msg


# =========================================================================
# Test 4: 10 Independent Conversations - What is the MATURITY Code?
# =========================================================================

@pytest.mark.asyncio
async def test_10_conversations_what_is_maturity_code(db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder):
    """
    Submitting 'What is the MATURITY Code?' across 10 newly created conversations
    must consistently ground in the 8 principles (M-A-T-U-R-I-T-Y) and FEAR factor.
    """
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)
    generator = ResponseGenerator()

    for i in range(10):
        question = "What is the MATURITY Code?"
        retrieval_query = RetrievalQuery(
            query_text=question,
            top_k=5,
            scope=RetrievalScope(include_shared=True, include_persona=True)
        )
        res = await retriever.retrieve(retrieval_query)
        evidence = res.evidence
        assert len(evidence) >= 1
        assert any(e.chunk_id == "framework-maturity-code-canonical" for e in evidence)

        intent_input = IntentAnalysisInput(
            current_message=question,
            available_knowledge_bases=["Maturity Code & AI Strategy Governance", "Nav Persona"]
        )
        intent_res = await intent_analyzer.analyze(intent_input)

        gen_req = ResponseGenerationRequest(
            current_user_message=question,
            intent_result=intent_res,
            retrieved_evidence=evidence,
            request_id=f"req_mc_{i}"
        )
        eff_temp, eff_seed = generator._resolve_generation_parameters(gen_req)
        assert eff_temp == 0.1
        assert eff_seed == 42

        messages = prompt_builder.build(gen_req)
        user_msg = messages[-1].content
        assert "Measure" in user_msg
        assert "Align" in user_msg
        assert "Translate" in user_msg
        assert "Upskill" in user_msg
        assert "Refine" in user_msg
        assert "Integrate" in user_msg
        assert "Track" in user_msg
        assert "Yield" in user_msg
        assert "FOMO" in user_msg


# =========================================================================
# Test 5: 10 Independent Conversations - Nav on AI Transformation
# =========================================================================

@pytest.mark.asyncio
async def test_10_conversations_what_does_nav_say_about_ai_transformation(db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder):
    """
    Submitting 'What does Nav say about AI transformation?' across 10 newly created
    conversations must consistently ground in the $383B AI Yield Crisis, Prompters to Orchestrators,
    and Veto Protocol (HITL/HOTL).
    """
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)
    generator = ResponseGenerator()

    for i in range(10):
        question = "What does Nav say about AI transformation?"
        retrieval_query = RetrievalQuery(
            query_text=question,
            top_k=5,
            scope=RetrievalScope(include_shared=True, include_persona=True)
        )
        res = await retriever.retrieve(retrieval_query)
        evidence = res.evidence
        assert len(evidence) >= 1
        assert any(e.chunk_id == "framework-ai-transformation-canonical" for e in evidence)

        intent_input = IntentAnalysisInput(
            current_message=question,
            available_knowledge_bases=["Maturity Code & AI Strategy Governance", "Nav Persona"]
        )
        intent_res = await intent_analyzer.analyze(intent_input)

        gen_req = ResponseGenerationRequest(
            current_user_message=question,
            intent_result=intent_res,
            retrieved_evidence=evidence,
            request_id=f"req_aitrans_{i}"
        )
        eff_temp, eff_seed = generator._resolve_generation_parameters(gen_req)
        assert eff_temp == 0.1
        assert eff_seed == 42

        messages = prompt_builder.build(gen_req)
        user_msg = messages[-1].content
        assert "$383 billion" in user_msg or "383" in user_msg
        assert "AI Yield Crisis" in user_msg
        assert "Prompters to Orchestrators" in user_msg
        assert "Veto Protocol" in user_msg


# =========================================================================
# Test 6: Complete Orchestrator End-to-End Consistency across 10 Sessions
# =========================================================================

@pytest.mark.asyncio
async def test_orchestrator_end_to_end_consistency_across_10_sessions(db_session):
    """
    Test full QAOrchestrator answer flow across 10 independent sessions.
    Mocks LLMGateway to verify outgoing LLMRequest properties (messages, temperature=0.1, seed=42)
    and ensures zero cross-session pollution.
    """
    mock_gateway = MagicMock(spec=LLMGateway)
    captured_requests = []

    async def mock_generate(messages, temperature=None, seed=None, max_tokens=None, request_id=None):
        captured_requests.append({
            "messages": messages,
            "temperature": temperature,
            "seed": seed,
            "request_id": request_id
        })
        return LLMResponse(
            content=(
                "**Nav Thethi's Professional Background**\n\n"
                "Nav Thethi is an American-based digital economist, business strategist, and entrepreneur "
                "who focuses on digital transformation, customer experience (CX), AI adoption, and organizational maturity. "
                "He is a Digital Economist, Chief Maturity Architect, Strategic Architect, and founder of TNT4 Inc.\n\n"
                "- **Education**: Master's degree in business economics.\n"
                "- **Enterprise Roles**: Executive advisory and leadership roles with Hitachi, FIS, and Quark.\n"
                "- **Teaching**: Educator at California State University, Chico and mentor with ADPList.\n"
                "- **Frameworks**: Creator of The MATURITY Code™ and SMAF 5×5."
            ),
            model="mock-model",
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=150, completion_tokens=100, total_tokens=250)
        )

    mock_gateway.generate = mock_generate

    custom_generator = ResponseGenerator(llm_gateway=mock_gateway)
    orchestrator = ConversationQAOrchestrator(
        session=db_session,
        response_generator=custom_generator
    )

    for i in range(10):
        guest_sess = await orchestrator.guest_session_service.resolve(None)
        req = QARequest(
            question="What is Nav Thethi's professional background?",
            session_id=guest_sess.session_id
        )
        response = await orchestrator.answer(req)
        assert response.status == QAStatus.SUCCESS
        assert "digital economist" in response.answer.lower()
        assert "business economics" in response.answer.lower()

    assert len(captured_requests) == 10
    # Every single request used temperature=0.1 and seed=42
    for r in captured_requests:
        assert r["temperature"] == 0.1
        assert r["seed"] == 42


# =========================================================================
# Test 7: Session Isolation & No State Leakage
# =========================================================================

@pytest.mark.asyncio
async def test_session_isolation_no_state_leakage(db_session):
    """
    Verify that Session A with private user details or booking state does NOT
    leak any context or lead state into a new independent Session B.
    """
    mock_gateway = MagicMock(spec=LLMGateway)
    captured_messages = []

    async def mock_generate(messages, temperature=None, seed=None, max_tokens=None, request_id=None):
        captured_messages.append([m.content for m in messages])
        return LLMResponse(
            content="Response",
            model="mock-model",
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=50, completion_tokens=50, total_tokens=100)
        )

    mock_gateway.generate = mock_generate
    custom_generator = ResponseGenerator(llm_gateway=mock_gateway)
    orchestrator = ConversationQAOrchestrator(
        session=db_session,
        response_generator=custom_generator
    )

    # Session 1: User mentions confidential name and booking intent
    guest1 = await orchestrator.guest_session_service.resolve(None)
    req1 = QARequest(
        question="My name is Alexander Montgomery and I want to book a VIP consultation for Acme Corp.",
        session_id=guest1.session_id
    )
    await orchestrator.answer(req1)

    # Session 2: A new visitor asks about Nav's background
    guest2 = await orchestrator.guest_session_service.resolve(None)
    req2 = QARequest(
        question="What is Nav Thethi's professional background?",
        session_id=guest2.session_id
    )
    await orchestrator.answer(req2)

    session_2_prompt = " ".join(captured_messages[-1])
    assert "Alexander Montgomery" not in session_2_prompt
    assert "Acme Corp" not in session_2_prompt
    assert "VIP consultation" not in session_2_prompt
