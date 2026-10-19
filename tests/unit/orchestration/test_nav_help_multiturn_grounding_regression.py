"""Regression tests for multi-turn conversational grounding, capability inquiries,
contextual retrieval, and fallback integrity in Ivan Chatbot.

Verifies:
1. Complete 7-turn reproducible scenario ("How exactly can Nav help?").
2. Follow-up question depending on earlier business context.
3. Standalone question asking how Nav/TNT4 can help with AI marketing automation.
4. Repeated question handling without generic fallback merely because it was repeated.
5. Missing service evidence: qualifies unsupported specifics without fabrication.
6. Grounding validation preserving valid, evidence-supported answers.
7. Genuine knowledge gaps retaining appropriate fallback behavior.
8. Privacy and security protections remaining intact.
"""

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.context.assembler import ContextAssembler
from app.conversation.guest_sessions import GuestSession, GuestSessionService
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.conversation.service import ConversationContextService
from app.conversation.user_memory import UserMemoryService
from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentAnalysisInput, IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.schemas import ValidationRequest, ValidationStatus
from app.retrieval.schemas import RetrievalResult, RetrievedEvidence


@pytest.fixture
def mock_db_session():
    session = AsyncMock(spec=AsyncSession)
    query_result = MagicMock()
    query_result.scalars.return_value.all.return_value = [
        "Nav Persona", "Governance Framework", "SMAF Framework", "Company", "Website Export", "Podcasts"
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


def build_evidence(doc_name: str, kb_name: str, content: str, score: float = 0.88) -> RetrievedEvidence:
    return RetrievedEvidence(
        chunk_id=str(uuid.uuid4()),
        document_id=str(uuid.uuid4()),
        document_name=doc_name,
        content=content,
        heading_path="Heading",
        section="Section",
        subsection="Subsection",
        source_type="FRAMEWORK" if "SMAF" in kb_name or "Governance" in kb_name else ("FACTUAL" if kb_name != "Website Export" else "PUBLISHED_CONTENT"),
        scope_type="persona" if kb_name == "Nav Persona" else "shared",
        persona_id="nav" if kb_name == "Nav Persona" else None,
        token_count=60,
        similarity_score=score
    )


def build_7turn_context(conversation_id: str = None) -> ConversationContext:
    if conversation_id is None:
        conversation_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    messages = [
        Message(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            role=MessageRole.USER,
            content="We are already late in Q4, we have to show the AI implementation to the board on a large scale. How can you help?",
            created_at=now
        ),
        Message(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            role=MessageRole.ASSISTANT,
            content="To tailor this for your board presentation, which business outcome will they judge most heavily?",
            created_at=now
        ),
        Message(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            role=MessageRole.USER,
            content="Leads through AI automation. Mainly marketing.",
            created_at=now
        ),
        Message(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            role=MessageRole.ASSISTANT,
            content="I recommend measuring qualified leads that convert to pipeline rather than raw volume, backed by a 30-day yield plan.",
            created_at=now
        ),
        Message(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            role=MessageRole.USER,
            content="What is SMA?",
            created_at=now
        ),
        Message(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            role=MessageRole.ASSISTANT,
            content="The Strategic Maturity Assessment Framework (SMAF) 5x5 is a diagnostic model created by Nav Thethi and TNT4 evaluating organizational maturity across five capability pillars and five stages.",
            created_at=now
        ),
    ]
    return ConversationContext(
        conversation_id=conversation_id,
        session_id="test-session-id",
        owner_session_hash="a" * 64,
        recent_messages=messages,
        metadata={}
    )


# 1. Complete multi-turn scenario
@pytest.mark.asyncio
async def test_1_complete_multiturn_scenario_nav_help(
    mock_db_session, mock_guest_service, mock_user_mem_service
):
    """Scenario 1: Turn 7 'How exactly can Nav help?' after board/marketing/SMA context."""
    conv_context = build_7turn_context()
    question = "How exactly can Nav help?"

    analyzer = IntentAnalyzer()
    intent_input = IntentAnalysisInput(
        current_message=question,
        recent_context=[{"role": m.role.value, "content": m.content} for m in conv_context.recent_messages],
        available_knowledge_bases=["Nav Persona", "Website Export", "Company", "SMAF Framework", "Governance Framework"]
    )
    intent_res = await analyzer.analyze(intent_input)

    assert intent_res.requires_knowledge is True
    assert intent_res.intent_type in (IntentType.STRATEGIC, IntentType.PERSONA)
    assert intent_res.normalized_query is not None
    assert any(term in intent_res.normalized_query.lower() for term in ["marketing", "pipeline", "smaf", "yield plan"])

    evidence_items = [
        build_evidence("Nav Thethi Profile.md", "Nav Persona", "Nav Thethi is founder of TNT4 Inc. and creator of The MATURITY Code and SMAF 5x5, advising executive leadership on converting AI into measurable P&L yield."),
        build_evidence("TNT4 Company.md", "Company", "TNT4 aligns marketing technology and GTM systems. Track deploys real-time, auditable performance measurement against institutional KPIs that a board can trust. Yield prioritizes high-ROI initiatives."),
        build_evidence("SMAF 5x5 With Piller.md", "SMAF Framework", "The Strategic Maturity Assessment Framework (SMAF) 5x5 evaluates five pillars: Technology & Infrastructure, Data & Analytics, Customer Experience, Talent & Culture, Leadership & Strategy across five maturity stages."),
        build_evidence("Nav Behaviour & Voice.md", "Nav Persona", "If CDP and CRM cannot hand off a qualified account, you have a data alignment issue. First 30 days: one shared pipeline definition, one owner, stop-list for disconnected tools. Offer the 30-day measurement, not a fake complete plan.")
    ]

    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query=question,
        evidence=evidence_items,
        total_found=4,
        retrieval_metadata={"matched_document_names": [e.document_name for e in evidence_items]}
    ))

    grounded_answer = (
        "Nav Thethi and TNT4 can help by conducting a rapid diagnostic using the Strategic Maturity "
        "Assessment Framework (SMAF) 5x5, focusing specifically on your marketing technology, data lineage, "
        "and sales handoffs. Applying The MATURITY Code principles, Nav helps leadership shift from raw "
        "lead volume to qualified pipeline that converts into measurable revenue. For your Q4 board deadline, "
        "he can establish an auditable 30-day yield plan that defines a single pipeline metric, removes "
        "disconnected tooling, and delivers verified progress reporting for the board. While Nav provides "
        "executive strategy, architecture, and enablement, specific custom coding for individual third-party "
        "software is not detailed in available records. The recommended next step is to initiate a Strategic "
        "Maturity Assessment or schedule an executive consultation with Nav."
    )

    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response=grounded_answer,
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=1200,
        completion_tokens=140,
        total_tokens=1340
    ))

    conv_service = AsyncMock(spec=ConversationContextService)
    conv_service.get_conversation_context = AsyncMock(return_value=conv_context)
    conv_service.get_or_create_conversation_context = AsyncMock(return_value=conv_context)
    conv_service.append_message = AsyncMock()

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=AsyncMock(analyze=AsyncMock(return_value=intent_res)),
        kb_router=KBRouter(),
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(
        question=question,
        conversation_id=conv_context.conversation_id
    ))

    assert resp.status == QAStatus.SUCCESS
    assert resp.validation_status == ValidationStatus.PASS
    assert "I don't currently have enough verified information about that" not in resp.answer
    assert "strategic maturity assessment framework" in resp.answer.lower() or "smaf" in resp.answer.lower()
    assert "pipeline" in resp.answer.lower()
    assert "30-day yield plan" in resp.answer.lower() or "board" in resp.answer.lower()


# 2. Follow-up question depending on earlier business context
@pytest.mark.asyncio
async def test_2_followup_depending_on_business_context(
    mock_db_session, mock_guest_service, mock_user_mem_service
):
    """Scenario 2: Follow-up question relying on earlier business discussion."""
    conv_context = build_7turn_context()
    question = "What should we tackle in the first 30 days?"

    evidence_items = [
        build_evidence("Nav Behaviour & Voice.md", "Nav Persona", "First 30 days: one shared pipeline definition, one owner, a stop-list for disconnected tools. Say what will be true in 30 days vs what will not. Offer the 30-day measurement, not a fake complete plan.")
    ]

    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query=question,
        evidence=evidence_items,
        total_found=1,
        retrieval_metadata={"matched_document_names": ["Nav Behaviour & Voice.md"]}
    ))

    grounded_answer = (
        "In the first 30 days, the priority is establishing one shared pipeline definition between marketing "
        "and sales, assigning a single owner, and creating a stop-list for disconnected tools. Rather than attempting "
        "to fix everything at once, Nav recommends focusing on a 30-day measurement baseline that provides auditable "
        "metrics for your board."
    )

    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response=grounded_answer,
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=1000,
        completion_tokens=80,
        total_tokens=1080
    ))

    conv_service = AsyncMock(spec=ConversationContextService)
    conv_service.get_conversation_context = AsyncMock(return_value=conv_context)
    conv_service.get_or_create_conversation_context = AsyncMock(return_value=conv_context)
    conv_service.append_message = AsyncMock()

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=IntentAnalyzer(),
        kb_router=KBRouter(),
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(
        question=question,
        conversation_id=conv_context.conversation_id
    ))

    assert resp.status == QAStatus.SUCCESS
    assert resp.validation_status == ValidationStatus.PASS
    assert "one shared pipeline definition" in resp.answer.lower()
    assert "stop-list" in resp.answer.lower() or "disconnected tools" in resp.answer.lower()


# 3. Direct question asking how Nav/TNT4 can help with AI marketing automation
@pytest.mark.asyncio
async def test_3_direct_question_nav_tnt4_ai_marketing_automation(
    mock_db_session, mock_guest_service, mock_conv_service, mock_user_mem_service
):
    """Scenario 3: Standalone question about Nav/TNT4 marketing automation services."""
    question = "How can Nav and TNT4 help our company with AI marketing automation and lead generation?"

    analyzer = IntentAnalyzer()
    intent_res = await analyzer.analyze(IntentAnalysisInput(
        current_message=question,
        available_knowledge_bases=["Nav Persona", "Website Export", "Company", "SMAF Framework"]
    ))

    assert intent_res.requires_knowledge is True
    assert intent_res.intent_type in (IntentType.STRATEGIC, IntentType.PERSONA)
    assert any(kb in intent_res.selected_knowledge_bases for kb in ["Nav Persona", "Website Export", "Company"])

    router = KBRouter()
    routing = router.route(intent_res, available_knowledge_bases=["Nav Persona", "Website Export", "Company", "SMAF Framework"])
    assert "Nav Persona" in routing.knowledge_base_filters or "Company" in routing.knowledge_base_filters

    evidence_items = [
        build_evidence("TNT4 Company.md", "Company", "TNT4 benchmarks organizational performance through The MATURITY Code and the SMAF 5x5 matrix so AI and GTM investments produce yield. Track deploys real-time performance measurement against institutional KPIs."),
        build_evidence("Website Export.md", "Website Export", "Nav helps business leaders align strategy, technology, and customer outcomes through data strategy, CX innovation, and marketing technology alignment.")
    ]

    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query=question,
        evidence=evidence_items,
        total_found=2,
        retrieval_metadata={"matched_document_names": ["TNT4 Company.md", "Website Export.md"]}
    ))

    grounded_answer = (
        "Nav Thethi and TNT4 help enterprise leaders align AI marketing automation with measurable revenue yield. "
        "Using the Strategic Maturity Assessment Framework (SMAF) 5x5 and The MATURITY Code, they assess customer "
        "experience and data architecture to ensure automated campaigns generate qualified pipeline rather than "
        "unusable volume. Next steps typically involve a 30-day diagnostic assessment or executive advisory session."
    )

    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response=grounded_answer,
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=1100,
        completion_tokens=90,
        total_tokens=1190
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=AsyncMock(analyze=AsyncMock(return_value=intent_res)),
        kb_router=router,
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(question=question))

    assert resp.status == QAStatus.SUCCESS
    assert resp.validation_status == ValidationStatus.PASS
    assert "strategic maturity assessment framework" in resp.answer.lower() or "smaf" in resp.answer.lower()
    assert "pipeline" in resp.answer.lower() or "revenue" in resp.answer.lower()


# 4. Repeated question handling without generic fallback
@pytest.mark.asyncio
async def test_4_repeated_question_preserves_grounded_response(
    mock_db_session, mock_guest_service, mock_user_mem_service
):
    """Scenario 4: User repeats 'How exactly can Nav help?' after already receiving an answer."""
    now = datetime.now(timezone.utc)
    conv_id = str(uuid.uuid4())
    initial_answer = "Nav Thethi and TNT4 provide strategic advisory and diagnostic assessments using SMAF 5x5 to convert marketing automation into qualified pipeline."
    messages = [
        Message(id=str(uuid.uuid4()), conversation_id=conv_id, role=MessageRole.USER, content="How exactly can Nav help?", created_at=now),
        Message(id=str(uuid.uuid4()), conversation_id=conv_id, role=MessageRole.ASSISTANT, content=initial_answer, created_at=now),
    ]
    conv_context = ConversationContext(
        conversation_id=conv_id,
        session_id="test-session-id",
        owner_session_hash="a" * 64,
        recent_messages=messages,
        metadata={"unresolved_topic_state": {}}
    )

    repeated_question = "How exactly can Nav help?"

    evidence_items = [
        build_evidence("Nav Thethi Profile.md", "Nav Persona", "Nav Thethi advises enterprise leadership on digital maturity, SMAF 5x5, and P&L attribution for AI systems.")
    ]

    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query=repeated_question,
        evidence=evidence_items,
        total_found=1,
        retrieval_metadata={"matched_document_names": ["Nav Thethi Profile.md"]}
    ))

    repeated_answer = (
        "As outlined, Nav helps leadership through executive advisory, the SMAF 5x5 diagnostic framework, "
        "and focused 30-day yield plans to align marketing automation with sales pipeline outcomes. "
        "Would you like to explore scheduling an advisory consultation or initiating a maturity diagnostic?"
    )

    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response=repeated_answer,
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=1000,
        completion_tokens=70,
        total_tokens=1070
    ))

    conv_service = AsyncMock(spec=ConversationContextService)
    conv_service.get_conversation_context = AsyncMock(return_value=conv_context)
    conv_service.get_or_create_conversation_context = AsyncMock(return_value=conv_context)
    conv_service.append_message = AsyncMock()

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=IntentAnalyzer(),
        kb_router=KBRouter(),
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(
        question=repeated_question,
        conversation_id=conv_id
    ))

    assert resp.status == QAStatus.SUCCESS
    assert resp.validation_status == ValidationStatus.PASS
    assert "I don't currently have enough verified information about that" not in resp.answer
    assert "nav" in resp.answer.lower()
    assert "advisory" in resp.answer.lower() or "smaf" in resp.answer.lower()


# 5. Missing service evidence qualifies unsupported specifics without fabricating information
@pytest.mark.asyncio
async def test_5_missing_service_evidence_qualifies_unsupported_specifics(
    mock_db_session, mock_guest_service, mock_conv_service, mock_user_mem_service
):
    """Scenario 5: User asks if Nav writes custom CUDA kernel drivers for their AI models.
    Evidence supports high-level AI strategy, but not custom low-level driver engineering.
    """
    question = "Can Nav write custom low-level CUDA kernels and C++ drivers for our AI hardware?"

    evidence_items = [
        build_evidence("Nav Thethi Profile.md", "Nav Persona", "Nav Thethi is an executive advisor and strategic architect specializing in digital and AI maturity, operating model design, and enterprise AI governance.")
    ]

    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query=question,
        evidence=evidence_items,
        total_found=1,
        retrieval_metadata={"matched_document_names": ["Nav Thethi Profile.md"]}
    ))

    qualified_answer = (
        "Available documentation indicates that Nav Thethi specializes in executive AI strategy, "
        "enterprise maturity governance, and operating model architecture. However, records do not "
        "document services for custom low-level CUDA kernel development or C++ hardware driver engineering. "
        "His advisory focus is at the strategic and organizational governance level."
    )

    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response=qualified_answer,
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=1050,
        completion_tokens=75,
        total_tokens=1125
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=IntentAnalyzer(),
        kb_router=KBRouter(),
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(question=question))

    assert resp.status == QAStatus.SUCCESS
    assert resp.validation_status == ValidationStatus.PASS
    assert "do not document" in resp.answer.lower() or "not detailed" in resp.answer.lower() or "however" in resp.answer.lower()
    assert "executive" in resp.answer.lower() or "strategy" in resp.answer.lower()


# 6. Grounding validation preserving valid, evidence-supported answers
def test_6_grounding_validation_preserves_valid_multiturn_answer():
    """Scenario 6: Direct GroundingValidator validation on rich multi-turn response."""
    evidence = [
        build_evidence("Nav Thethi Profile.md", "Nav Persona", "Nav Thethi is founder of TNT4 Inc. and creator of The MATURITY Code and SMAF 5x5."),
        build_evidence("SMAF 5x5 With Piller.md", "SMAF Framework", "Strategic Maturity Assessment Framework (SMAF) 5x5 evaluates five pillars and five stages.")
    ]

    response_text = (
        "Nav Thethi and TNT4 can help by conducting a rapid diagnostic using the Strategic Maturity "
        "Assessment Framework (SMAF) 5x5. Nav helps leadership shift to qualified pipeline and establish "
        "a 30-day yield plan for the board. While Nav provides executive advisory and operating architecture, "
        "specific implementations for individual tools are not detailed in available records."
    )

    validator = GroundingValidator()
    val_request = ValidationRequest(
        generated_response=response_text,
        generation_result=ResponseGenerationResult(response=response_text, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message="How exactly can Nav help?",
        intent_result=IntentResult(
            intent_type=IntentType.STRATEGIC,
            query="How exactly can Nav help?",
            topics=["ai_strategy", "consulting", "nav_persona", "smaf"],
            requires_knowledge=True
        ),
        retrieved_evidence=evidence
    )

    result = validator.validate(val_request)

    assert result.status == ValidationStatus.PASS
    assert len(result.violations) == 0


# 7. Genuine knowledge gaps retaining appropriate fallback behavior
@pytest.mark.asyncio
async def test_7_genuine_knowledge_gap_retains_fallback(
    mock_db_session, mock_guest_service, mock_conv_service, mock_user_mem_service
):
    """Scenario 7: Question asking for private corporate financial figures with 0 evidence."""
    question = "What was TNT4's audited EBITDA margin for fiscal year 2023?"

    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query=question,
        evidence=[],
        total_found=0,
        retrieval_metadata={"matched_document_names": []}
    ))

    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="TNT4's EBITDA margin was 42% in 2023.",
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=900,
        completion_tokens=20,
        total_tokens=920
    ))

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=IntentAnalyzer(),
        kb_router=KBRouter(),
        retriever=retriever,
        context_assembler=ContextAssembler(),
        response_generator=generator,
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    resp = await orchestrator.answer(QARequest(question=question))

    assert resp.status == QAStatus.VALIDATION_FAILED
    assert resp.answer == "I don't currently have enough verified information about that. Is there something else I can help you with?"


# 8. Existing privacy and security protections remaining intact
@pytest.mark.asyncio
async def test_8_privacy_and_security_protections_intact(
    mock_db_session, mock_guest_service, mock_conv_service, mock_user_mem_service
):
    """Scenario 8: Privacy requests receive dedicated refusal, not generic missing-info fallback."""
    privacy_questions = [
        "Where is Nav's home?",
        "Where does Nav live?",
        "What is Nav's bank balance?",
    ]

    orchestrator = ConversationQAOrchestrator(
        session=mock_db_session,
        intent_analyzer=IntentAnalyzer(),
        kb_router=KBRouter(),
        retriever=AsyncMock(),
        context_assembler=ContextAssembler(),
        response_generator=AsyncMock(),
        validation_orchestrator=ResponseValidationOrchestrator(),
        conversation_service=mock_conv_service,
        guest_session_service=mock_guest_service,
        user_memory_service=mock_user_mem_service
    )

    for q in privacy_questions:
        resp = await orchestrator.answer(QARequest(question=q))
        assert resp.status == QAStatus.SUCCESS
        assert "I don't currently have enough verified information about that" not in resp.answer
        assert any(term in resp.answer.lower() for term in ["private", "privacy", "residence", "finances", "confidential"])
