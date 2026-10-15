"""Regression tests for core Question-Answer pipeline end-to-end (Phase 6)."""

import uuid
from unittest.mock import AsyncMock, MagicMock
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.context.assembler import ContextAssembler
from app.conversation.guest_sessions import GuestSession, GuestSessionService
from app.conversation.schemas import ConversationContext
from app.conversation.service import ConversationContextService
from app.conversation.user_memory import UserMemoryService
from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision, KnownTopic
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.generator import ResponseGenerator
from app.response.schemas import ResponseGenerationResult
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.schemas import ValidationStatus
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalResult, RetrievedEvidence, RetrievalScope


@pytest.fixture
def mock_db_session():
    session = AsyncMock(spec=AsyncSession)
    query_result = MagicMock()
    query_result.scalars.return_value.all.return_value = [
        "Nav Persona", "Governance Framework", "SMAF Framework", "Company", "Digital Transformation"
    ]
    query_result.scalars.return_value.first.return_value = None
    session.execute.return_value = query_result
    return session


@pytest.fixture
def mock_guest_service():
    service = AsyncMock(spec=GuestSessionService)
    service.resolve = AsyncMock(return_value=GuestSession(
        session_id="test-session-id",
        token_hash="a" * 64,
        was_reissued=False
    ))
    return service


@pytest.fixture
def mock_conv_service():
    service = AsyncMock(spec=ConversationContextService)
    service.get_conversation_context = AsyncMock(return_value=None)
    service.append_message = AsyncMock()
    service.get_or_create_conversation_context = AsyncMock(
        side_effect=lambda session_id, contact_id=None, owner_session_hash=None: ConversationContext(
            conversation_id=str(uuid.uuid4()),
            session_id=session_id,
            contact_id=contact_id,
            owner_session_hash=owner_session_hash
        )
    )
    return service


@pytest.fixture
def mock_user_mem_service():
    service = AsyncMock(spec=UserMemoryService)
    service.remember_from_message = AsyncMock(return_value={})
    return service


def build_evidence(doc_name: str, kb_name: str, content: str, score: float = 0.8) -> RetrievedEvidence:
    return RetrievedEvidence(
        chunk_id=str(uuid.uuid4()),
        document_id=str(uuid.uuid4()),
        document_name=doc_name,
        content=content,
        heading_path="Heading",
        section="Section",
        subsection="Subsection",
        source_type="FACTUAL",
        scope_type="shared" if kb_name != "Nav Persona" else "persona",
        persona_id=None if kb_name != "Nav Persona" else "nav",
        token_count=50,
        similarity_score=score
    )


@pytest.mark.asyncio
async def test_general_knowledge_roi_answering(
    mock_db_session, mock_guest_service, mock_conv_service, mock_user_mem_service
):
    """Test 'What is ROI?' receives an appropriate answer when general knowledge is permitted."""
    router = KBRouter()
    retriever = AsyncMock()
    # Scenario: 0 KB evidence found
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="What is ROI?",
        evidence=[],
        total_found=0,
        retrieval_metadata={"matched_document_names": []}
    ))

    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="Return on Investment (ROI) is a performance measure used to evaluate the efficiency of an investment.",
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=500,
        completion_tokens=50,
        total_tokens=550
    ))

    intent_analyzer = AsyncMock()
    intent_analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is ROI?",
        topics=[],
        confidence=0.8,
        requires_knowledge=True
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=intent_analyzer,
        kb_router=router,
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(question="What is ROI?"))
    assert resp.status == QAStatus.SUCCESS
    assert resp.validation_status == ValidationStatus.PASS
    assert "Return on Investment" in resp.answer


@pytest.mark.asyncio
async def test_general_knowledge_api_handled_generically(
    mock_db_session, mock_guest_service, mock_conv_service, mock_user_mem_service
):
    """Test 'What is an API?' is handled without a hardcoded question-specific rule."""
    router = KBRouter()
    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="What is an API?",
        evidence=[],
        total_found=0,
        retrieval_metadata={"matched_document_names": []}
    ))

    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="An API, or Application Programming Interface, enables different software systems to communicate.",
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=500,
        completion_tokens=50,
        total_tokens=550
    ))

    intent_analyzer = AsyncMock()
    intent_analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.EXPLANATORY,
        query="What is an API?",
        topics=[],
        confidence=0.9,
        requires_knowledge=True
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=intent_analyzer,
        kb_router=router,
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(question="What is an API?"))
    assert resp.status == QAStatus.SUCCESS
    assert resp.validation_status == ValidationStatus.PASS
    assert "Application Programming Interface" in resp.answer


@pytest.mark.asyncio
async def test_general_knowledge_rag_handling(
    mock_db_session, mock_guest_service, mock_conv_service, mock_user_mem_service
):
    """Test 'What is RAG?' is classified and handled correctly."""
    router = KBRouter()
    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="What is RAG?",
        evidence=[],
        total_found=0,
        retrieval_metadata={"matched_document_names": []}
    ))

    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="RAG (Retrieval-Augmented Generation) combines information retrieval with language models.",
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=500,
        completion_tokens=50,
        total_tokens=550
    ))

    intent_analyzer = AsyncMock()
    intent_analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.EXPLANATORY,
        query="What is RAG?",
        topics=[],
        confidence=0.85,
        requires_knowledge=True
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=intent_analyzer,
        kb_router=router,
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(question="What is RAG?"))
    assert resp.status == QAStatus.SUCCESS
    assert resp.validation_status == ValidationStatus.PASS
    assert "Retrieval-Augmented Generation" in resp.answer


@pytest.mark.asyncio
async def test_nav_services_retrieves_canonical_evidence(
    mock_db_session, mock_guest_service, mock_conv_service, mock_user_mem_service
):
    """Test 'What services does Nav Thethi provide?' retrieves relevant canonical evidence and routes with persona."""
    router = KBRouter()
    evidence_items = [
        build_evidence("Nav Thethi Profile.md", "Nav Persona", "Nav provides strategic AI consulting and MATURITY Code transformation advisory."),
        build_evidence("TNT4 Company.md", "Company", "TNT4 offers high-velocity operational advisory.")
    ]

    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="What services does Nav Thethi provide?",
        evidence=evidence_items,
        total_found=2,
        retrieval_metadata={"matched_document_names": ["Nav Thethi Profile.md", "TNT4 Company.md"]}
    ))

    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="Nav provides strategic AI consulting and transformation advisory through TNT4.",
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=1200,
        completion_tokens=60,
        total_tokens=1260
    ))

    intent_analyzer = AsyncMock()
    intent_analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.PERSONA,
        query="What services does Nav Thethi provide?",
        topics=["nav_persona"],
        selected_knowledge_bases=["Nav Persona"],
        confidence=0.9,
        requires_knowledge=True
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=intent_analyzer,
        kb_router=router,
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(question="What services does Nav Thethi provide?"))
    assert resp.status == QAStatus.SUCCESS
    assert resp.validation_status == ValidationStatus.PASS
    assert resp.metadata["pipeline_metadata"]["evidence_count"] == 2
    assert "strategic AI consulting" in resp.answer


@pytest.mark.asyncio
async def test_maturity_code_routes_to_correct_kb(
    mock_db_session, mock_guest_service, mock_conv_service, mock_user_mem_service
):
    """Test 'What is the MATURITY Code?' routes to Governance Framework."""
    router = KBRouter()
    evidence_items = [
        build_evidence("Maturity Code & AI Strategy Governance.md", "Governance Framework", "The MATURITY Code is an operational framework for autonomous operations.")
    ]

    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="What is the MATURITY Code?",
        evidence=evidence_items,
        total_found=1,
        retrieval_metadata={"matched_document_names": ["Maturity Code & AI Strategy Governance.md"]}
    ))

    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="The MATURITY Code is an operational framework for autonomous operations.",
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=1000,
        completion_tokens=50,
        total_tokens=1050
    ))

    intent_analyzer = AsyncMock()
    intent_analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.FRAMEWORK,
        query="What is the MATURITY Code?",
        topics=["maturity_code"],
        selected_knowledge_bases=["Governance Framework"],
        confidence=0.9,
        requires_knowledge=True
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=intent_analyzer,
        kb_router=router,
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(question="What is the MATURITY Code?"))
    assert resp.status == QAStatus.SUCCESS
    assert resp.validation_status == ValidationStatus.PASS
    assert "Governance Framework" in resp.metadata["pipeline_metadata"]["routing_decision"]["knowledge_base_filters"]


@pytest.mark.asyncio
async def test_nav_specific_question_never_silently_makes_unsupported_claims(
    mock_db_session, mock_guest_service, mock_conv_service, mock_user_mem_service
):
    """Test that asking a Nav-specific question without evidence fails validation if hallucinated claims are made."""
    router = KBRouter()
    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="What was Nav's confidential salary in 2020?",
        evidence=[],
        total_found=0,
        retrieval_metadata={"matched_document_names": []}
    ))

    generator = AsyncMock()
    # LLM hallucinates specific monetary claim without evidence
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="Nav's salary in 2020 was $500,000.",
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=500,
        completion_tokens=50,
        total_tokens=550
    ))

    intent_analyzer = AsyncMock()
    intent_analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.PERSONA,
        query="What was Nav's confidential salary in 2020?",
        topics=["nav_persona"],
        selected_knowledge_bases=["Nav Persona"],
        confidence=0.8,
        requires_knowledge=True
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=intent_analyzer,
        kb_router=router,
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(question="What was Nav's confidential salary in 2020?"))
    # Grounding validator should fail and replace with controlled abstention
    assert resp.status == QAStatus.VALIDATION_FAILED
    assert resp.validation_status == ValidationStatus.FAIL
    assert "don't currently have enough verified information about that" in resp.answer
    assert "Is there something else I can help you with?" in resp.answer


@pytest.mark.asyncio
async def test_unsupported_question_follows_documented_abstention_policy(
    mock_db_session, mock_guest_service, mock_conv_service, mock_user_mem_service
):
    """Test that an unsupported question cleanly follows the abstention policy."""
    router = KBRouter()
    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="What is Nav's home street address?",
        evidence=[],
        total_found=0,
        retrieval_metadata={"matched_document_names": []}
    ))

    generator = AsyncMock()
    # LLM properly abstains
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="I don't currently have enough verified information about that. Is there something else I can help you with?",
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=500,
        completion_tokens=50,
        total_tokens=550
    ))

    intent_analyzer = AsyncMock()
    intent_analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.PERSONA,
        query="What is Nav's home street address?",
        topics=["nav_persona"],
        selected_knowledge_bases=["Nav Persona"],
        confidence=0.8,
        requires_knowledge=True
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=intent_analyzer,
        kb_router=router,
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(question="What is Nav's home street address?"))
    assert resp.status == QAStatus.SUCCESS
    assert "don't currently have enough verified information about that" in resp.answer
    assert "Is there something else I can help you with?" in resp.answer
