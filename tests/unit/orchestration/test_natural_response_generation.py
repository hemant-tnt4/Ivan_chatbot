from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.conversation.schemas import ConversationContext, ConversationSummary, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.response.schemas import ExternalState, ResponseGenerationResult
from app.retrieval.schemas import RetrievedEvidence


@pytest.mark.asyncio
async def test_normal_conversation_uses_response_generator_with_existing_context():
    orchestrator = object.__new__(ConversationQAOrchestrator)
    orchestrator.response_generator = SimpleNamespace(generate=AsyncMock(return_value=ResponseGenerationResult(
        response="Let's start with the workflow that creates the most friction.", model="test", finish_reason="stop"
    )))
    message = Message(
        id="m1", conversation_id="c1", role=MessageRole.USER,
        content="We want to improve our service workflow.", metadata={}, created_at=datetime.now(timezone.utc),
    )
    context = ConversationContext(
        conversation_id="c1", session_id="s1", recent_messages=[message],
        summary=ConversationSummary(summary_text="Objective: improve service operations"),
        metadata={"workflow_state": "advisory"},
    )
    intent = IntentResult(intent_type=IntentType.CONVERSATIONAL, query="service workflow", assessment_relevance="potential")
    routing = RoutingDecision(knowledge_base_filters=["Company"])
    evidence = [RetrievedEvidence(
        chunk_id="chunk-1", document_id="doc-1", document_name="Service guidance",
        content="Map the service workflow before selecting tools.", source_type="WEBSITE", scope_type="shared",
        token_count=10, similarity_score=0.9,
    )]
    state = ExternalState()
    memory = {"company": "Example Co"}

    result = await orchestrator._generate_response(
        "How should we approach it?", intent, routing, evidence, context,
        external_state=state, user_memory=memory,
    )

    assert result.response.startswith("Let's start")
    orchestrator.response_generator.generate.assert_awaited_once()
    request = orchestrator.response_generator.generate.await_args.args[0]
    assert request.current_user_message == "How should we approach it?"
    assert request.conversation_context is context
    assert request.intent_result is intent
    assert request.routing_decision is routing
    assert request.retrieved_evidence == evidence
    assert request.external_state is state
    assert request.user_memory == memory
