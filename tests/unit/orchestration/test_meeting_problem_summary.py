import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.conversation.semantic_engagement import SemanticEngagementTracker
from app.orchestration.schemas import QARequest
from app.response_validation.schemas import ValidationStatus
from app.context.schemas import ConversationContext
from app.intelligence.schemas import IntentResult, RoutingDecision, IntentType

@pytest.mark.parametrize("input_topic, expected", [
    # Clean, valid noun phrases
    ("lack of team ownership", "lack of team ownership"),
    ("operational bottlenecks", "operational bottlenecks"),
    
    # First-person rejections
    ("I am struggling with my team", ""),
    ("our silos are causing issues", ""),
    ("we need better governance", ""),
    
    # Punctuation / Grammar rejections
    ("operational silos.", ""),
    ("what is the problem?", ""),
    
    # URL rejections
    ("check out https://nav.ac/dma7t", ""),
    
    # Length rejections (Max 90 chars / 10 words)
    ("a very long explanation of the problem that exceeds the maximum word and character limits to ensure it gets rejected safely", ""),
    
    # Null/Empty
    (None, ""),
    ("", ""),
    ("   ", ""),
])
def test_topic_label_validation(input_topic, expected):
    """Test the deterministic constraints on the topic label extraction."""
    assert SemanticEngagementTracker._validate_topic_label(input_topic) == expected


def test_derive_topic_never_uses_raw_message():
    """Ensure _derive_topic safely falls back to empty rather than using raw user input."""
    # Mock an intent result with missing or invalid labels
    mock_intent = MagicMock()
    mock_intent.topic_label = None
    mock_intent.metadata = {"topic_label": "I want to fix my company"}  # Invalid (first person)
    
    signals = {"topic": "We have low ROI"}  # Invalid (first person)
    metadata = {"original_problem_statement": "My team is struggling"}  # Invalid
    raw_message = "I'm running a growing business but I am struggling." # Invalid
    
    derived = SemanticEngagementTracker._derive_topic(mock_intent, metadata, signals, raw_message)
    
    # Should safely reject all and return empty string, NOT the raw message
    assert derived == ""


@pytest.mark.asyncio
@patch("app.orchestration.qa_orchestrator.DocumentRepository")
async def test_accepted_offer_parity_answer_and_stream(mock_doc_repo):
    """Integration test ensuring Stage 8 override parity between answer and answer_stream."""
    # Prevent DB hit for knowledge bases
    mock_repo_instance = MagicMock()
    mock_repo_instance.list_knowledge_bases = AsyncMock(return_value=["Nav Persona", "SMAF Framework"])
    mock_doc_repo.return_value = mock_repo_instance

    orchestrator = ConversationQAOrchestrator(session=AsyncMock())
    
    mock_guest_session = MagicMock(session_id="test_session_id", token_hash="test_hash")
    orchestrator.guest_session_service = AsyncMock()
    orchestrator.guest_session_service.resolve = AsyncMock(return_value=mock_guest_session)
    
    # Instantiate actual Pydantic schema to bypass validation errors in answer_stream
    mock_conversation_context = ConversationContext(
        conversation_id="test_conversation_id",
        contact_id="test_contact_id",
        user_id="test_user_id",
        session_id="test_session_id",
        metadata={},
        recent_messages=[]
    )
    
    orchestrator.context_manager = AsyncMock()
    orchestrator.context_manager.load_context = AsyncMock(return_value=mock_conversation_context)
    orchestrator.context_manager.process_user_turn = AsyncMock()
    
    orchestrator.fact_ledger_service = AsyncMock()
    orchestrator.fact_ledger_service.get_facts_for_conversation = AsyncMock(return_value=[])
    
    orchestrator.user_memory_service = AsyncMock()
    orchestrator.user_memory_service.remember_from_message = AsyncMock(return_value={})
    
    # Instantiate actual Pydantic schemas
    mock_intent_result = IntentResult(intent_type=IntentType.CONVERSATIONAL, query="yes", metadata={})
    orchestrator._analyze_intent = AsyncMock(return_value=mock_intent_result)
    
    orchestrator._retrieve = AsyncMock(return_value=MagicMock(evidence=[], retrieval_metadata={}))
    
    # Mocking QAResponse dependencies cleanly
    orchestrator._generate_response = AsyncMock(return_value=MagicMock(response="LLM generated answer.", model="test", cached_tokens=0, cost_usd=0))
    
    mock_validation = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
    orchestrator._validate_response = AsyncMock(return_value=mock_validation)
    
    orchestrator._persist_conversation = AsyncMock()
    orchestrator._handle_chat_email_otp = AsyncMock(return_value=None)
    
    orchestrator.kb_router = MagicMock()
    mock_routing_decision = RoutingDecision(
        knowledge_bases=[], knowledge_base_filters=[], source_types=[], persona_id=None, confidence=1.0, metadata={}
    )
    orchestrator.kb_router.route = MagicMock(return_value=mock_routing_decision)
    
    orchestrator.context_assembler = MagicMock()
    orchestrator.context_assembler.assemble = MagicMock(return_value=MagicMock(retrieved_evidence=[]))
    
    # Force the assessment state to 'accepted' with a standalone reply
    mock_decision = MagicMock()
    mock_decision.classification = "accepted"
    mock_decision.standalone_reply = True
    
    orchestrator._prepare_assessment_engagement_turn = AsyncMock(return_value={
        "is_general_access_query": False,
        "has_assessment_objection": False,
        "is_org_business_problem": True,
        "sensitive_engagement_context": False,
        "explicit_assessment_request": False,
        "engagement_suppressed": False,
        "assessment_decision": mock_decision,
        "assessment_offer_reply": "accepted",
        "assessment_consent": True,
        "assessment_eligible": True,
        "assessment_suppressed": False,
    })

    req = QARequest(question="yes", session_id="test_session")
    
    # Test answer()
    response = await orchestrator.answer(req)
    assert "Excellent. You can access the Strategic Maturity Assessment here" in response.answer
    assert "https://nav.ac/dma7t" in response.answer
    assert "LLM generated answer." not in response.answer

    # Test answer_stream()
    stream_generator = orchestrator.answer_stream(req)
    streamed_response = ""
    async for event in stream_generator:
        if event["type"] == "token":
            streamed_response += event["token"]
            
    assert "Excellent. You can access the Strategic Maturity Assessment here" in streamed_response
    assert "https://nav.ac/dma7t" in streamed_response

    assert "LLM generated answer." not in streamed_response