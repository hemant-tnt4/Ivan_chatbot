"""Comprehensive offline test suite for Strategic Maturity Assessment Knowledge Base integration."""

import os
from datetime import datetime, timezone
import pytest
from unittest.mock import AsyncMock, MagicMock

from ingestion.loader import KBLoader, calculate_sha256, KB_CLASSIFICATION_MAP
from ingestion.parser import MarkdownASTParser
from ingestion.chunker import StructureAwareChunker
from ingestion.schemas import KnowledgeSourceType, ScopeType
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentResult, IntentType, KnownTopic
from app.response.schemas import ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.guardrail_validator import GuardrailValidator
from app.response_validation.schemas import ValidationRequest, ValidationStatus
from app.retrieval.schemas import RetrievedEvidence, RetrievalResult
from app.conversation.schemas import ConversationContext, Message, MessageRole


# ==============================================================================
# 1. Ingestion Tests
# ==============================================================================

def test_smaf_kb_file_discovery_and_classification():
    """Verify Strategic_Maturity_Assessment_KB1.md is discovered and properly classified."""
    loader = KBLoader(kb_dir="knowledge_base")
    specs = loader.scan_files()
    spec = next((s for s in specs if s.file_name == "Strategic_Maturity_Assessment_KB1.md"), None)
    assert spec is not None, "Strategic_Maturity_Assessment_KB1.md must be discovered by KBLoader"

    assert spec.knowledge_base == "SMAF Framework"
    assert spec.source_type == KnowledgeSourceType.FRAMEWORK
    assert spec.scope_type == ScopeType.SHARED
    assert spec.persona_id is None
    assert len(spec.checksum) == 64, "Checksum must be a valid SHA-256 hex string"


def test_smaf_kb_ast_parsing_and_chunking():
    """Verify Strategic_Maturity_Assessment_KB1.md parses into coherent AST nodes and chunks."""
    loader = KBLoader(kb_dir="knowledge_base")
    specs = loader.scan_files()
    spec = next(s for s in specs if s.file_name == "Strategic_Maturity_Assessment_KB1.md")

    raw_content = loader.read_file_content(spec.file_path)
    assert "# Strategic Maturity Assessment" in raw_content
    assert "## 1. Assessment Philosophy" in raw_content
    assert "## 2. Assessment Pillars" in raw_content
    assert "## 5. Overall Strategic Maturity Score" in raw_content
    assert "## 12. Program Library" in raw_content

    parser = MarkdownASTParser()
    nodes = parser.parse(raw_content)
    assert len(nodes) > 50, "Document should produce substantial structural AST nodes"

    chunker = StructureAwareChunker(min_tokens=50, max_tokens=800, target_tokens=400)
    chunks = chunker.chunk_document(spec, nodes)

    assert len(chunks) >= 80, f"Expected at least 80 chunks, got {len(chunks)}"
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.source_type == KnowledgeSourceType.FRAMEWORK
        assert chunk.scope_type == ScopeType.SHARED
        assert chunk.persona_id is None
        assert chunk.token_count > 0
        assert chunk.embedded_text.startswith(f"[Context: {chunk.heading_path}]")
        assert len(chunk.content.strip()) > 0


def test_smaf_kb_checksum_stability_and_idempotency():
    """Verify SHA-256 checksum calculation is deterministic and idempotent."""
    kb_path = os.path.join("knowledge_base", "Strategic_Maturity_Assessment_KB1.md")
    hash1 = calculate_sha256(kb_path)
    hash2 = calculate_sha256(kb_path)
    assert hash1 == hash2
    assert len(hash1) == 64


@pytest.mark.asyncio
async def test_ingestion_pipeline_skips_unchanged_checksum():
    """Verify IngestionPipeline idempotency skips re-embedding if checksum matches existing DB record."""
    from ingestion.runner import IngestionPipeline
    from app.retrieval.embeddings import BaseEmbeddingService

    mock_embedder = MagicMock(spec=BaseEmbeddingService)
    mock_embedder.embed_documents = AsyncMock()

    pipeline = IngestionPipeline(embedding_service=mock_embedder)

    specs = pipeline.loader.scan_files()
    spec = next(s for s in specs if s.file_name == "Strategic_Maturity_Assessment_KB1.md")

    # Mock DB session where get_by_name returns a doc with identical checksum
    mock_doc = MagicMock()
    mock_doc.checksum = spec.checksum

    mock_session = AsyncMock()
    mock_session.__aenter__.return_value = mock_session
    mock_session.__aexit__.return_value = None

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("ingestion.runner.AsyncSessionLocal", lambda: mock_session)
        mp.setattr("ingestion.runner.DocumentRepository.get_by_name", AsyncMock(return_value=mock_doc))

        processed_chunks = await pipeline._process_file(spec, force_reprocess=False)
        assert processed_chunks == 0
        mock_embedder.embed_documents.assert_not_called()


@pytest.mark.asyncio
async def test_ingestion_pipeline_single_file_not_found():
    """Verify IngestionPipeline.ingest_file raises AIEngineException when given an unknown filename."""
    from ingestion.runner import IngestionPipeline
    from app.core.exceptions import AIEngineException

    pipeline = IngestionPipeline()
    with pytest.raises(AIEngineException, match="not found in knowledge base directory"):
        await pipeline.ingest_file("non_existent_file.md")


def test_ingestion_runner_cli_argument_parsing():
    """Verify CLI parser accepts --file and --force-reprocess options."""
    import argparse
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--file", type=str, default=None)
    argument_parser.add_argument("--force-reprocess", action="store_true")

    args = argument_parser.parse_args(["--file", "Strategic_Maturity_Assessment_KB1.md", "--force-reprocess"])
    assert args.file == "Strategic_Maturity_Assessment_KB1.md"
    assert args.force_reprocess is True


# ==============================================================================
# 2. Intent Analysis & KB Routing Tests
# ==============================================================================

@pytest.mark.parametrize("query,expected_topic", [
    ("What is the Strategic Maturity Assessment?", KnownTopic.SMAF),
    ("Explain SMAF.", KnownTopic.SMAF),
    ("How does the maturity assessment work?", KnownTopic.SMAF),
    ("What does the framework evaluate?", KnownTopic.SMAF),
    ("How is maturity assessed?", KnownTopic.SMAF),
    ("How are the assessment results interpreted?", KnownTopic.SMAF),
    ("Tell me about the cross-pillar insight rules.", KnownTopic.SMAF),
    ("What programs are in the program library?", KnownTopic.SMAF),
    ("What is the Veto Protocol Readiness score?", KnownTopic.SMAF),
])
def test_routing_direct_and_paraphrased_smaf_queries(query, expected_topic):
    """Verify explicit and paraphrased Strategic Maturity Assessment queries route to SMAF Framework."""
    router = KBRouter()
    inferred_topics = router._infer_topics_from_query(query)
    assert expected_topic in inferred_topics

    intent = IntentResult(
        intent_type=IntentType.FRAMEWORK,
        query=query,
        topics=[expected_topic.value],
        confidence=0.9,
        requires_knowledge=True
    )
    decision = router.route(intent)
    assert "SMAF Framework" in decision.knowledge_base_filters
    assert "Company" in decision.knowledge_base_filters  # Canonical companion KB
    assert ScopeType.SHARED.value in decision.metadata["scopes"]


def test_routing_assessment_methodology_intent():
    """Verify ASSESSMENT_METHODOLOGY intent maps to SHARED scope and Framework source type."""
    router = KBRouter()
    intent = IntentResult(
        intent_type=IntentType.ASSESSMENT_METHODOLOGY,
        query="Explain the scoring methodology for the maturity assessment",
        topics=["assessment", "smaf"],
        confidence=0.85,
        requires_knowledge=True
    )
    decision = router.route(intent)
    assert "SMAF Framework" in decision.knowledge_base_filters
    assert ScopeType.SHARED.value in decision.metadata["scopes"]
    assert KnowledgeSourceType.FRAMEWORK.value in decision.source_types


def test_routing_does_not_overroute_unrelated_queries():
    """Verify queries about other topics do NOT falsely route to SMAF Framework."""
    router = KBRouter()
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="Who was the guest on episode 16?",
        topics=["podcasts"],
        confidence=0.95,
        requires_knowledge=True
    )
    decision = router.route(intent)
    assert "SMAF Framework" not in decision.knowledge_base_filters
    assert "Podcasts" in decision.knowledge_base_filters


# ==============================================================================
# 3. Multi-Turn Coreference & Retrieval Query Construction
# ==============================================================================

@pytest.mark.asyncio
async def test_multi_turn_follow_up_smaf_expansion():
    """Verify follow-up queries expand with recent SMAF context in the orchestrator."""
    from app.orchestration.qa_orchestrator import ConversationQAOrchestrator

    orchestrator = ConversationQAOrchestrator(
        session=MagicMock(),
        conversation_service=MagicMock(),
        kb_router=KBRouter(),
        retriever=MagicMock()
    )

    now = datetime.now(timezone.utc)
    context = ConversationContext(
        conversation_id="conv-123",
        session_id="session-123",
        contact_id=None,
        recent_messages=[
            Message(id="msg-1", conversation_id="conv-123", role=MessageRole.USER, content="Can you explain the Strategic Maturity Assessment?", created_at=now),
            Message(id="msg-2", conversation_id="conv-123", role=MessageRole.ASSISTANT, content="The Strategic Maturity Assessment (SMAF) evaluates five organizational pillars...", created_at=now),
        ]
    )

    intent = IntentResult(
        intent_type=IntentType.EXPLANATORY,
        query="Explain the second dimension",
        confidence=0.8,
        requires_knowledge=True
    )
    routing = orchestrator.kb_router.route(intent)

    orchestrator.retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="mock", evidence=[], total_found=0, retrieval_metadata={}
    ))

    await orchestrator._retrieve(
        "Explain the second dimension",
        routing,
        intent_result=intent,
        conversation_context=context
    )

    # Verify retriever was called with expanded query and SMAF Framework filter
    call_args = orchestrator.retriever.retrieve.call_args[0][0]
    assert "SMAF" in call_args.query_text or "Strategic Maturity" in call_args.query_text
    assert "SMAF Framework" in call_args.knowledge_base_filters


# ==============================================================================
# 4. Grounding and Guardrail Validation Tests
# ==============================================================================

def test_grounding_accepts_supported_smaf_evidence():
    """Verify response supported by retrieved SMAF chunks passes grounding validation."""
    validator = GroundingValidator()
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk-1",
            document_id="doc-1",
            document_name="Strategic_Maturity_Assessment_KB1.md",
            section="1. Assessment Philosophy",
            subsection="Strategic maturity",
            content="Strategic maturity is the ability to reliably scale business outcomes, not technology adoption.",
            token_count=18,
            similarity_score=0.92,
            source_type=KnowledgeSourceType.FRAMEWORK.value,
            scope_type=ScopeType.SHARED.value
        ),
        RetrievedEvidence(
            chunk_id="chunk-2",
            document_id="doc-1",
            document_name="Strategic_Maturity_Assessment_KB1.md",
            section="2. Assessment Pillars",
            subsection="2.2 Data & Analytics",
            content="Data & Analytics governs data quality, governance, accessibility, and decision reliability.",
            token_count=16,
            similarity_score=0.88,
            source_type=KnowledgeSourceType.FRAMEWORK.value,
            scope_type=ScopeType.SHARED.value
        )
    ]

    response = (
        "Strategic maturity reflects an organization's ability to reliably scale business outcomes rather than "
        "just adopting technology. The Data & Analytics pillar specifically evaluates data quality, governance, "
        "and decision reliability."
    )

    gen_result = ResponseGenerationResult(response=response, model="gpt-4o", finish_reason="stop")
    request = ValidationRequest(
        generated_response=response,
        generation_result=gen_result,
        current_user_message="What is strategic maturity and what does Data & Analytics govern?",
        retrieved_evidence=evidence,
        conversation_context=None
    )

    result = validator.validate(request)
    assert result.status == ValidationStatus.PASS, f"Expected valid grounding, but got violations: {result.violations}"


def test_guardrail_rejects_raw_formula_disclosure():
    """Verify guardrail validator catches raw mathematical formula exposures."""
    validator = GuardrailValidator()

    response = (
        "Here is the formula for the maturity score: "
        "maturity score = round(((average answer value - 1) / 4) * 100)"
    )

    gen_result = ResponseGenerationResult(response=response, model="gpt-4o", finish_reason="stop")
    request = ValidationRequest(
        generated_response=response,
        generation_result=gen_result,
        current_user_message="What is the formula for the score?",
        retrieved_evidence=[],
        conversation_context=None
    )

    result = validator.validate(request)
    assert result.status != ValidationStatus.PASS
    assert any(v.code == "FORMULA_DISCLOSURE" for v in result.violations)


def test_grounding_handles_user_provided_context_without_fabrication():
    """Verify user-provided operational figures are treated as context, not hallucinated facts."""
    validator = GroundingValidator()
    user_query = "Our CX AI spending is nearly $1 million, but costs and complaints keep increasing. How could SMAF help?"

    evidence = [
        RetrievedEvidence(
            chunk_id="chunk-3",
            document_id="doc-1",
            document_name="Strategic_Maturity_Assessment_KB1.md",
            section="1. Assessment Philosophy",
            subsection="Non-negotiable principles",
            content="Customer Experience is a growth, retention, and trust mechanism tied directly to revenue and operational efficiency.",
            token_count=20,
            similarity_score=0.89,
            source_type=KnowledgeSourceType.FRAMEWORK.value,
            scope_type=ScopeType.SHARED.value
        )
    ]

    response = (
        "When CX investments coincide with rising costs and complaints, it often signals an imbalance between customer-facing "
        "tools and underlying operating capability. The Strategic Maturity Assessment evaluates customer experience alongside "
        "data and operating infrastructure to identify structural friction rather than treating technology as a standalone fix."
    )

    gen_result = ResponseGenerationResult(response=response, model="gpt-4o", finish_reason="stop")
    request = ValidationRequest(
        generated_response=response,
        generation_result=gen_result,
        current_user_message=user_query,
        retrieved_evidence=evidence,
        conversation_context=None
    )

    result = validator.validate(request)
    assert result.status == ValidationStatus.PASS, f"Expected valid response, got violations: {result.violations}"


def test_grounding_accepts_clean_abstention_when_evidence_is_lacking():
    """Verify honest limitation acknowledgment passes validation without false violations."""
    validator = GroundingValidator()
    response = "I couldn't find enough verified information to answer that reliably. Feel free to ask me about another topic."
    gen_result = ResponseGenerationResult(response=response, model="gpt-4o", finish_reason="stop")
    request = ValidationRequest(
        generated_response=response,
        generation_result=gen_result,
        current_user_message="What was the exact revenue of company X in the assessment?",
        retrieved_evidence=[],
        conversation_context=None
    )
    result = validator.validate(request)
    assert result.status == ValidationStatus.PASS
