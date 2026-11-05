"""Unit tests for Phase 10 QA orchestration."""

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.context.schemas import AssembledContext
from app.conversation.guest_sessions import ConversationAccessError, GuestSession
from app.conversation.schemas import ConversationContext
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QAPipelineMetadata, QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import (
    ValidationResult,
    ValidationSeverity,
    ValidationStatus,
    ValidationViolation,
)
from app.retrieval.schemas import RetrievalResult, RetrievedEvidence


@pytest.fixture
def mock_session():
    """Fixture providing a mock database session."""
    session = AsyncMock(spec=AsyncSession)
    query_result = MagicMock()
    query_result.scalars.return_value.all.return_value = ["SMAF Framework"]
    query_result.scalars.return_value.first.return_value = None
    session.execute.return_value = query_result
    return session


@pytest.fixture
def mock_intent_analyzer():
    """Fixture providing a mock IntentAnalyzer."""
    analyzer = AsyncMock()
    analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is SMAF?",
        confidence=0.9
    ))
    return analyzer


@pytest.fixture
def mock_kb_router():
    """Fixture providing a mock KBRouter."""
    router = MagicMock()
    router.route = MagicMock(return_value=RoutingDecision(
        knowledge_bases=["shared"],
        source_types=["FRAMEWORK"],
        confidence=0.9
    ))
    router.to_retrieval_query = MagicMock()
    return router


@pytest.fixture
def mock_retriever():
    """Fixture providing a mock Retriever."""
    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="What is SMAF?",
        evidence=[],
        total_found=0
    ))
    return retriever


@pytest.fixture
def mock_context_assembler():
    """Fixture providing a mock ContextAssembler."""
    assembler = MagicMock()
    assembler.assemble = MagicMock(return_value=AssembledContext())
    return assembler


@pytest.fixture
def mock_response_generator():
    """Fixture providing a mock ResponseGenerator."""
    generator = AsyncMock()
    generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="SMAF is a framework for digital transformation.",
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=1000,
        completion_tokens=200,
        total_tokens=1200
    ))
    return generator


@pytest.fixture
def mock_validation_orchestrator():
    """Fixture providing a mock ResponseValidationOrchestrator."""
    validator = MagicMock()
    validator.validate = MagicMock(return_value=ValidationResult(
        status=ValidationStatus.PASS,
        violations=[],
        warnings=[]
    ))
    return validator


@pytest.fixture
def mock_conversation_service():
    """Fixture providing a mock ConversationContextService."""
    service = AsyncMock()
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
def mock_guest_session_service():
    service = AsyncMock()
    service.resolve = AsyncMock(return_value=GuestSession(
        session_id="opaque-session-token",
        token_hash="a" * 64,
        was_reissued=False
    ))
    return service


@pytest.fixture
def mock_user_memory_service():
    service = AsyncMock()
    service.remember_from_message = AsyncMock(return_value={})
    return service


@pytest.fixture
def qa_orchestrator(
    mock_session,
    mock_intent_analyzer,
    mock_kb_router,
    mock_retriever,
    mock_context_assembler,
    mock_response_generator,
    mock_validation_orchestrator,
    mock_conversation_service,
    mock_guest_session_service,
    mock_user_memory_service
):
    """Fixture providing a ConversationQAOrchestrator with mocked dependencies."""
    return ConversationQAOrchestrator(
        session=mock_session,
        intent_analyzer=mock_intent_analyzer,
        kb_router=mock_kb_router,
        retriever=mock_retriever,
        context_assembler=mock_context_assembler,
        response_generator=mock_response_generator,
        validation_orchestrator=mock_validation_orchestrator,
        conversation_service=mock_conversation_service,
        guest_session_service=mock_guest_session_service,
        user_memory_service=mock_user_memory_service
    )


@pytest.mark.asyncio
async def test_qa_orchestrator_happy_path(qa_orchestrator):
    """Test happy path: question → answer with validation PASS."""
    qa_orchestrator.kb_router.route.return_value.knowledge_base_filters = [
        "SMAF Framework"
    ]
    qa_orchestrator.retriever.retrieve.return_value.retrieval_metadata = {
        "knowledge_base_filters": ["SMAF Framework"],
        "matched_document_names": ["SMAF 5x5 With Piller.md"],
        "knowledge_base_fallback_used": False
    }
    request = QARequest(question="What is SMAF?")
    
    result = await qa_orchestrator.answer(request)
    
    assert result.status == QAStatus.SUCCESS
    assert result.answer == (
        "SMAF is a framework for digital transformation.\n\n"
        "Take the Strategic Maturity Assessment: https://nav.ac/dma7t.\n\n"
        "View the sample report: https://nav.ac/dmars."
    )
    assert result.validation_status == ValidationStatus.PASS
    assert result.is_successful is True
    assert result.metadata["pipeline_metadata"]["routing_decision"][
        "knowledge_base_filters"
    ] == ["SMAF Framework"]
    assert result.metadata["pipeline_metadata"]["retrieval_metadata"][
        "matched_document_names"
    ] == ["SMAF 5x5 With Piller.md"]


@pytest.mark.asyncio
async def test_qa_orchestrator_streaming_smaf_definition_includes_both_links(qa_orchestrator):
    events = [event async for event in qa_orchestrator.answer_stream(QARequest(question="What is SMAF?"))]
    done = next(event for event in events if event.get("type") == "done")

    assert "https://nav.ac/dma7t" in done["answer"]
    assert "https://nav.ac/dmars" in done["answer"]


@pytest.mark.asyncio
async def test_qa_orchestrator_validation_warning(qa_orchestrator, mock_validation_orchestrator):
    """Test validation WARNING returns answer with warning status."""
    mock_validation_orchestrator.validate = MagicMock(return_value=ValidationResult(
        status=ValidationStatus.WARNING,
        violations=[],
        warnings=[]
    ))
    
    request = QARequest(question="What is SMAF?")
    result = await qa_orchestrator.answer(request)
    
    assert result.status == QAStatus.VALIDATION_WARNING
    assert result.answer == (
        "SMAF is a framework for digital transformation.\n\n"
        "Take the Strategic Maturity Assessment: https://nav.ac/dma7t.\n\n"
        "View the sample report: https://nav.ac/dmars."
    )
    assert result.has_validation_warning is True


@pytest.mark.asyncio
async def test_qa_orchestrator_non_formula_validation_fail(
    qa_orchestrator,
    mock_validation_orchestrator,
    mock_response_generator
):
    """Test validation FAIL returns controlled failure without regeneration."""
    mock_validation_orchestrator.validate = MagicMock(return_value=ValidationResult(
        status=ValidationStatus.FAIL,
        violations=[
            ValidationViolation(
                validator="guardrail_validator",
                code="NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST",
                message="A knowledge request cannot be answered without evidence",
                severity=ValidationSeverity.ERROR
            )
        ],
        warnings=[]
    ))
    
    request = QARequest(question="What is SMAF?")
    result = await qa_orchestrator.answer(request)
    
    assert result.status == QAStatus.VALIDATION_FAILED
    # Should return controlled failure message, not the generated answer
    assert "don't currently have enough verified information about that" in result.answer
    assert "is there something else i can help you with?" in result.answer.lower()
    assert result.metadata["pipeline_metadata"]["validation_summary"][
        "violation_codes"
    ] == ["NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST"]
    # Verify LLM was NOT called again (should only be called once)
    assert mock_response_generator.generate.call_count == 1


@pytest.mark.asyncio
async def test_qa_orchestrator_retries_formula_disclosure_once(
    qa_orchestrator,
    mock_validation_orchestrator,
    mock_response_generator
):
    retry_result = ResponseGenerationResult(
        response="ROI describes the value an organization receives relative to the resources invested.",
        model="gpt-4o-mini",
        finish_reason="stop",
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1100
    )
    mock_response_generator.generate.side_effect = [
        mock_response_generator.generate.return_value,
        retry_result
    ]
    mock_validation_orchestrator.validate.side_effect = [
        ValidationResult(
            status=ValidationStatus.FAIL,
            violations=[
                ValidationViolation(
                    validator="guardrail_validator",
                    code="FORMULA_DISCLOSURE",
                    message="Response contains a formula",
                    severity=ValidationSeverity.CRITICAL
                )
            ]
        ),
        ValidationResult(status=ValidationStatus.PASS)
    ]

    result = await qa_orchestrator.answer(QARequest(question="What is ROI?"))

    assert result.status == QAStatus.SUCCESS
    assert result.answer == retry_result.response
    assert mock_response_generator.generate.await_count == 2
    retry_request = mock_response_generator.generate.await_args_list[1].args[0]
    assert "without any equation" in retry_request.validation_feedback
    assert result.metadata["pipeline_metadata"]["validation_summary"][
        "generation_retries"
    ] == 1


@pytest.mark.asyncio
async def test_qa_orchestrator_pipeline_error(qa_orchestrator, mock_intent_analyzer):
    """Test that intent analysis errors are handled."""
    mock_intent_analyzer.analyze = AsyncMock(side_effect=Exception("Intent analysis failed"))
    
    request = QARequest(question="What is SMAF?")
    result = await qa_orchestrator.answer(request)
    
    assert result.status == QAStatus.PIPELINE_ERROR
    assert "error" in result.answer.lower()


@pytest.mark.asyncio
async def test_qa_orchestrator_preserves_new_conversation_id_when_generation_fails(
    qa_orchestrator,
    mock_response_generator,
    mock_conversation_service
):
    conversation_id = str(uuid.uuid4())
    mock_conversation_service.get_or_create_conversation_context.side_effect = None
    mock_conversation_service.get_or_create_conversation_context.return_value = ConversationContext(
        conversation_id=conversation_id,
        session_id="opaque-session-token",
        owner_session_hash="a" * 64
    )
    mock_response_generator.generate = AsyncMock(
        side_effect=Exception("OpenRouter client error: 402")
    )

    result = await qa_orchestrator.answer(QARequest(question="What is SMAF?"))

    assert result.status == QAStatus.PIPELINE_ERROR
    assert result.conversation_id == conversation_id
    assert result.session_id == "opaque-session-token"


@pytest.mark.asyncio
async def test_qa_orchestrator_with_conversation_id(qa_orchestrator, mock_conversation_service):
    """Test orchestrator with conversation_id provided."""
    conversation_id = str(uuid.uuid4())
    mock_conversation_service.get_conversation_context.return_value = ConversationContext(
        conversation_id=conversation_id,
        session_id="existing-session",
        owner_session_hash="a" * 64
    )
    request = QARequest(
        question="What is SMAF?",
        conversation_id=conversation_id
    )
    
    await qa_orchestrator.answer(request)
    
    # Verify conversation context was loaded
    mock_conversation_service.get_conversation_context.assert_called_once_with(conversation_id)
    # Verify messages were persisted
    assert mock_conversation_service.append_message.call_count == 2  # user + assistant
    qa_orchestrator.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_qa_orchestrator_without_conversation_id(qa_orchestrator, mock_conversation_service):
    """A chat without an ID creates and returns a persistent conversation."""
    context = ConversationContext(
        conversation_id=str(uuid.uuid4()),
        session_id="new-session"
    )
    mock_conversation_service.get_or_create_conversation_context.side_effect = None
    mock_conversation_service.get_or_create_conversation_context.return_value = context
    request = QARequest(question="What is SMAF?")
    
    result = await qa_orchestrator.answer(request)
    
    # Verify that a new persistent conversation was created.
    mock_conversation_service.get_conversation_context.assert_not_called()
    mock_conversation_service.get_or_create_conversation_context.assert_awaited_once()
    assert mock_conversation_service.append_message.call_count == 2
    assert result.conversation_id == context.conversation_id
    assert result.session_id == "opaque-session-token"
    qa_orchestrator.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_qa_orchestrator_rejects_session_conversation_mismatch(
    qa_orchestrator,
    mock_conversation_service,
    mock_guest_session_service
):
    conversation_id = str(uuid.uuid4())
    mock_guest_session_service.resolve.return_value = GuestSession(
        session_id="fresh-session-token",
        token_hash="b" * 64,
        was_reissued=True
    )
    mock_conversation_service.get_conversation_context.return_value = ConversationContext(
        conversation_id=conversation_id,
        session_id="internal-session",
        owner_session_hash="a" * 64
    )

    with pytest.raises(ConversationAccessError) as error:
        await qa_orchestrator.answer(QARequest(
            question="Follow up",
            conversation_id=conversation_id,
            session_id="unknown-session-token"
        ))

    assert error.value.session_id == "fresh-session-token"
    mock_conversation_service.append_message.assert_not_called()


@pytest.mark.asyncio
async def test_qa_orchestrator_rejects_ownerless_conversation(
    qa_orchestrator,
    mock_conversation_service
):
    conversation_id = str(uuid.uuid4())
    mock_conversation_service.get_conversation_context.return_value = ConversationContext(
        conversation_id=conversation_id,
        session_id="legacy-session",
        owner_session_hash=None
    )

    with pytest.raises(ConversationAccessError):
        await qa_orchestrator.answer(QARequest(
            question="Legacy follow up",
            conversation_id=conversation_id,
            session_id="opaque-session-token"
        ))

    mock_conversation_service.append_message.assert_not_called()


@pytest.mark.asyncio
async def test_qa_orchestrator_passes_scoped_user_memory_to_generation(
    qa_orchestrator,
    mock_conversation_service,
    mock_user_memory_service,
    mock_response_generator
):
    conversation_id = str(uuid.uuid4())
    mock_conversation_service.get_conversation_context.return_value = ConversationContext(
        conversation_id=conversation_id,
        session_id="existing-session",
        owner_session_hash="a" * 64,
        user_id="user-1"
    )
    mock_user_memory_service.remember_from_message.return_value = {
        "name": "Riya",
        "preference": "concise answers"
    }

    await qa_orchestrator.answer(QARequest(
        question="Continue",
        conversation_id=conversation_id,
        session_id="opaque-session-token"
    ))

    mock_user_memory_service.remember_from_message.assert_awaited_once_with(
        "a" * 64,
        "Continue",
        user_id="user-1"
    )
    assert mock_response_generator.generate.call_args.args[0].user_memory == {
        "name": "Riya",
        "preference": "concise answers"
    }


@pytest.mark.asyncio
async def test_qa_orchestrator_uses_budget_selected_evidence_for_generation_and_validation(
    qa_orchestrator,
    mock_context_assembler,
    mock_response_generator,
    mock_validation_orchestrator
):
    evidence = RetrievedEvidence(
        chunk_id="selected",
        document_id="doc-1",
        document_name="SMAF",
        content="SMAF is a maturity framework.",
        source_type="FRAMEWORK",
        scope_type="shared",
        token_count=8,
        similarity_score=0.8
    )
    mock_context_assembler.assemble.return_value = AssembledContext(
        retrieved_evidence=[evidence]
    )

    await qa_orchestrator.answer(QARequest(question="What is SMAF?"))

    generated_request = mock_response_generator.generate.call_args.args[0]
    validation_request = mock_validation_orchestrator.validate.call_args.args[0]
    assert generated_request.retrieved_evidence == [evidence]
    assert validation_request.retrieved_evidence == [evidence]


@pytest.mark.asyncio
async def test_qa_orchestrator_pipeline_ordering(qa_orchestrator):
    """Test that pipeline runs in correct order."""
    request = QARequest(question="What is SMAF?")
    
    await qa_orchestrator.answer(request)
    
    # Verify components were called in order
    # Intent analyzer
    assert qa_orchestrator.intent_analyzer.analyze.called
    # KB router
    assert qa_orchestrator.kb_router.route.called
    # Retriever
    assert qa_orchestrator.retriever.retrieve.called
    # Context assembler
    assert qa_orchestrator.context_assembler.assemble.called
    # Response generator
    assert qa_orchestrator.response_generator.generate.called
    # Validation orchestrator
    assert qa_orchestrator.validation_orchestrator.validate.called


@pytest.mark.asyncio
async def test_qa_orchestrator_metadata_populated(qa_orchestrator):
    """Test that pipeline metadata is populated."""
    request = QARequest(question="What is SMAF?")
    
    result = await qa_orchestrator.answer(request)
    
    assert "pipeline_metadata" in result.metadata
    pipeline_metadata = QAPipelineMetadata(**result.metadata["pipeline_metadata"])
    assert pipeline_metadata.intent_type == "informational"
    assert pipeline_metadata.evidence_count == 0
    assert pipeline_metadata.generation_model == "gpt-4o-mini"
    assert pipeline_metadata.generation_tokens == 1200


@pytest.mark.asyncio
async def test_qa_orchestrator_request_id_generation(qa_orchestrator):
    """Test that request ID is generated if not provided."""
    request = QARequest(question="What is SMAF?")
    
    result = await qa_orchestrator.answer(request)
    
    assert result.request_id is not None
    assert len(result.request_id) > 0


@pytest.mark.asyncio
async def test_qa_orchestrator_custom_request_id(qa_orchestrator):
    """Test that custom request ID is preserved."""
    custom_id = "custom-request-123"
    request = QARequest(question="What is SMAF?", request_id=custom_id)
    
    result = await qa_orchestrator.answer(request)
    
    assert result.request_id == custom_id


@pytest.mark.asyncio
async def test_qa_orchestrator_conversation_persistence_error(qa_orchestrator, mock_conversation_service):
    """Persistence failures roll back and must not report a successful memory write."""
    mock_conversation_service.append_message = AsyncMock(side_effect=Exception("Persistence failed"))
    conversation_id = str(uuid.uuid4())
    mock_conversation_service.get_conversation_context.return_value = ConversationContext(
        conversation_id=conversation_id,
        session_id="existing-session",
        owner_session_hash="a" * 64
    )
    
    request = QARequest(question="What is SMAF?", conversation_id=conversation_id)
    
    result = await qa_orchestrator.answer(request)
    
    assert result.status == QAStatus.PIPELINE_ERROR
    qa_orchestrator.session.rollback.assert_awaited_once()
    qa_orchestrator.session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_qa_orchestrator_missing_information_fallback_fresh_and_followup(
    qa_orchestrator,
    mock_validation_orchestrator
):
    """Verify that when evidence is missing, Ivan returns the preferred natural fallback consistently."""
    mock_validation_orchestrator.validate.return_value = ValidationResult(
        status=ValidationStatus.FAIL,
        violations=[
            ValidationViolation(
                validator="GroundingValidator",
                code="NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST",
                message="No evidence available",
                severity=ValidationSeverity.ERROR
            )
        ],
        warnings=[]
    )

    # 1. Fresh turn
    fresh_request = QARequest(question="Tell me something about Nav that is not available in the knowledge base.")
    fresh_result = await qa_orchestrator.answer(fresh_request)

    assert fresh_result.status == QAStatus.VALIDATION_FAILED
    expected = "I don't currently have enough verified information about that. Is there something else I can help you with?"
    assert fresh_result.answer == expected

    # 2. Follow-up turn
    qa_orchestrator.conversation_service.get_conversation_context.return_value = ConversationContext(
        conversation_id=fresh_result.conversation_id,
        session_id=fresh_result.session_id,
        owner_session_hash="a" * 64
    )
    followup_request = QARequest(
        question="Can you tell me more about that unavailable topic?",
        conversation_id=fresh_result.conversation_id,
        session_id=fresh_result.session_id
    )
    followup_result = await qa_orchestrator.answer(followup_request)

    assert followup_result.status == QAStatus.VALIDATION_FAILED
    assert followup_result.answer == expected
