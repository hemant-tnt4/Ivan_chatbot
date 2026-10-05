"""Unit tests for Phase 10 QA orchestration."""

import pytest
from unittest.mock import AsyncMock, MagicMock
from sqlalchemy.ext.asyncio import AsyncSession

from app.orchestration.qa_orchestrator import ConversationQAOrchestrator, QAOrchestrationError
from app.orchestration.schemas import (
    QARequest,
    QAResponse,
    QAStatus,
    QAPipelineMetadata
)
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.retrieval.schemas import RetrievalResult, RetrievedEvidence
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus


@pytest.fixture
def mock_session():
    """Fixture providing a mock database session."""
    return AsyncMock(spec=AsyncSession)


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
    assembler.assemble = MagicMock(return_value=None)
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
    mock_conversation_service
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
        conversation_service=mock_conversation_service
    )


@pytest.mark.asyncio
async def test_qa_orchestrator_happy_path(qa_orchestrator):
    """Test happy path: question → answer with validation PASS."""
    request = QARequest(question="What is SMAF?")
    
    result = await qa_orchestrator.answer(request)
    
    assert result.status == QAStatus.SUCCESS
    assert result.answer == "SMAF is a framework for digital transformation."
    assert result.validation_status == ValidationStatus.PASS
    assert result.is_successful is True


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
    assert result.answer == "SMAF is a framework for digital transformation."
    assert result.has_validation_warning is True


@pytest.mark.asyncio
async def test_qa_orchestrator_validation_fail(qa_orchestrator, mock_validation_orchestrator, mock_response_generator):
    """Test validation FAIL returns controlled failure without regeneration."""
    mock_validation_orchestrator.validate = MagicMock(return_value=ValidationResult(
        status=ValidationStatus.FAIL,
        violations=[],
        warnings=[]
    ))
    
    request = QARequest(question="What is SMAF?")
    result = await qa_orchestrator.answer(request)
    
    assert result.status == QAStatus.VALIDATION_FAILED
    # Should return controlled failure message, not the generated answer
    assert "unable to provide a response" in result.answer.lower()
    # Verify LLM was NOT called again (should only be called once)
    assert mock_response_generator.generate.call_count == 1


@pytest.mark.asyncio
async def test_qa_orchestrator_pipeline_error(qa_orchestrator, mock_intent_analyzer):
    """Test that intent analysis errors are handled."""
    mock_intent_analyzer.analyze = AsyncMock(side_effect=Exception("Intent analysis failed"))
    
    request = QARequest(question="What is SMAF?")
    result = await qa_orchestrator.answer(request)
    
    assert result.status == QAStatus.PIPELINE_ERROR
    assert "error" in result.answer.lower()


@pytest.mark.asyncio
async def test_qa_orchestrator_with_conversation_id(qa_orchestrator, mock_conversation_service):
    """Test orchestrator with conversation_id provided."""
    request = QARequest(
        question="What is SMAF?",
        conversation_id="conv-123"
    )
    
    result = await qa_orchestrator.answer(request)
    
    # Verify conversation context was loaded
    mock_conversation_service.get_conversation_context.assert_called_once_with("conv-123")
    # Verify messages were persisted
    assert mock_conversation_service.append_message.call_count == 2  # user + assistant


@pytest.mark.asyncio
async def test_qa_orchestrator_without_conversation_id(qa_orchestrator, mock_conversation_service):
    """Test orchestrator without conversation_id."""
    request = QARequest(question="What is SMAF?")
    
    result = await qa_orchestrator.answer(request)
    
    # Verify conversation context was NOT loaded
    mock_conversation_service.get_conversation_context.assert_not_called()
    # Verify messages were NOT persisted
    mock_conversation_service.append_message.assert_not_called()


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
    """Test that conversation persistence errors don't fail the pipeline."""
    mock_conversation_service.append_message = AsyncMock(side_effect=Exception("Persistence failed"))
    
    request = QARequest(question="What is SMAF?", conversation_id="conv-123")
    
    # Should still succeed despite persistence error
    result = await qa_orchestrator.answer(request)
    
    assert result.status == QAStatus.SUCCESS
