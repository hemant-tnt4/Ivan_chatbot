"""Regression tests for the three verified pipeline fixes.

Covers:
- Test A: Missing import and zero-evidence fallback (regular and streaming).
- Test B: General explanatory question with default knowledge base filters.
- Test C: Proprietary information remains protected when evidence is missing.
- Test D: Multi-turn organizational context preservation.
- Test E: Unrelated follow-up does not force SMAF context.
- Test F: Assessment objection persists across subsequent turns.
- Test G: Direct assessment access remains functional with verified URL.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
import pytest

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import ValidationRequest, ValidationStatus
from app.retrieval.schemas import RetrievedEvidence
from tests.unit.orchestration.conftest import MockDatabaseSession


# ==============================================================================
# Test A — Missing import and zero-evidence fallback
# ==============================================================================

@pytest.mark.asyncio
async def test_regression_test_a_zero_evidence_fallback_no_nameerror():
    """Verify orchestration can construct RetrievedEvidence fallback without NameError."""
    session = MockDatabaseSession()
    orch = ConversationQAOrchestrator(session)
    orch.guest_session_service = session.guest_svc
    orch.conversation_service = session.conv_svc
    orch.context_manager.conversation_service = session.conv_svc

    # 1. Regular answer path with zero vector evidence for direct org problem
    orch._retrieve = AsyncMock(return_value=MagicMock(evidence=[], retrieval_metadata={}))
    orch.response_generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="Technology investments often fail when silos disconnect teams.",
        model="gpt-4o",
        finish_reason="stop"
    ))

    q = "Our company has invested heavily in technology, but our teams still work in silos."
    res = await orch.answer(QARequest(question=q))
    assert res.status == QAStatus.SUCCESS
    assert "name 'RetrievedEvidence' is not defined" not in str(res.answer)

    # 2. Streaming answer path
    orch.response_generator.generate_stream = AsyncMock()
    async def mock_stream(*args, **kwargs):
        yield {"type": "content", "content": "Technology investments often fail"}
        yield {"type": "content", "content": " when silos disconnect teams."}
    orch.response_generator.generate_stream = mock_stream

    chunks = []
    async for event in orch.answer_stream(QARequest(question=q)):
        chunks.append(event)
    
    assert any(c.get("type") in ("token", "done") for c in chunks)
    assert not any("RetrievedEvidence" in str(c.get("message", "")) for c in chunks)


# ==============================================================================
# Test B — General explanatory question
# ==============================================================================

def test_regression_test_b_general_explanatory_question_with_default_filters():
    """Verify validator does not reject general explanatory answer solely due to default filters."""
    validator = GroundingValidator()
    intent = IntentResult(
        intent_type=IntentType.EXPLANATORY,
        query="What is the difference between revenue and profit?",
        requires_knowledge=True
    )
    routing = RoutingDecision(
        knowledge_bases=["nav"],
        knowledge_base_filters=["Podcasts", "Website Export", "Company"],
        fallback_used=True,
        confidence=0.8
    )
    answer = (
        "Revenue is the total amount of money a company earns from sales before expenses are deducted. "
        "Profit is what remains after expenses have been subtracted from revenue."
    )
    gen_result = ResponseGenerationResult(response=answer, model="gpt-4o-mini", finish_reason="stop")
    req = ValidationRequest(
        generated_response=answer,
        generation_result=gen_result,
        retrieved_evidence=[],
        intent_result=intent,
        routing_decision=routing,
        current_user_message="What is the difference between revenue and profit?"
    )

    result = validator.validate(req)
    assert result.status == ValidationStatus.PASS
    assert not any(v.code == "NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST" for v in result.violations)


# ==============================================================================
# Test C — Proprietary information remains protected
# ==============================================================================

def test_regression_test_c_proprietary_information_remains_protected():
    """Verify question requiring unverified proprietary data still fails validation without evidence."""
    validator = GroundingValidator()
    
    # 1. Targeted question about TNT4 proprietary company details
    intent = IntentResult(
        intent_type=IntentType.COMPANY,
        query="What was TNT4's annual revenue in 2024?",
        requires_knowledge=True
    )
    routing = RoutingDecision(
        knowledge_bases=["nav"],
        knowledge_base_filters=["Company"],
        fallback_used=False,
        confidence=0.9
    )
    unsupported_answer = "TNT4's annual revenue in 2024 was $12,500,000."
    gen_result = ResponseGenerationResult(response=unsupported_answer, model="gpt-4o", finish_reason="stop")
    req = ValidationRequest(
        generated_response=unsupported_answer,
        generation_result=gen_result,
        retrieved_evidence=[],
        intent_result=intent,
        routing_decision=routing,
        current_user_message="What was TNT4's annual revenue in 2024?"
    )

    result = validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code in ("NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST", "NO_EVIDENCE_FOR_CLAIMS") for v in result.violations)


# ==============================================================================
# Test D — Relevant multi-turn organizational context
# ==============================================================================

@pytest.mark.asyncio
async def test_regression_test_d_multi_turn_organizational_context():
    """Verify follow-up retains organizational context and attaches SMAF fallback without validation failure."""
    session = MockDatabaseSession()
    orch = ConversationQAOrchestrator(session)
    orch.guest_session_service = session.guest_svc
    orch.conversation_service = session.conv_svc
    orch.context_manager.conversation_service = session.conv_svc

    guest = await orch.guest_session_service.resolve(None)
    sid = guest.session_id
    conv = await session.conv_svc.create_conversation(session_id=sid, owner_session_hash=guest.token_hash)
    cid = conv.conversation_id

    now = datetime.now(timezone.utc)
    # Pre-populate Turns 1 & 2
    await session.conv_svc.append_message(cid, "user", "We struggle to turn our technology investments into business outcomes.")
    await session.conv_svc.append_message(cid, "assistant", "That is a common problem between tools and workflows.")
    await session.conv_svc.append_message(cid, "user", "How can we identify where the problem is?")
    await session.conv_svc.append_message(cid, "assistant", "We examine alignment, readiness, and leadership.")

    # Contextual Turn 3
    orch._retrieve = AsyncMock(return_value=MagicMock(evidence=[], retrieval_metadata={}))
    orch.response_generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response="On the leadership side, setting vision, decision accountability, and culture is critical.",
        model="gpt-4o",
        finish_reason="stop"
    ))

    t3 = "Tell me more about the leadership side of this."
    req3 = QARequest(question=t3, session_id=sid, conversation_id=cid)
    res3 = await orch.answer(req3)

    assert res3.status == QAStatus.SUCCESS
    assert res3.validation_status == ValidationStatus.PASS
    assert "leadership side" in res3.answer.lower()


# ==============================================================================
# Test E — Unrelated follow-up does not force SMAF
# ==============================================================================

@pytest.mark.asyncio
async def test_regression_test_e_unrelated_follow_up():
    """Verify asking an unrelated question after an organizational problem does not force SMAF."""
    session = MockDatabaseSession()
    orch = ConversationQAOrchestrator(session)
    orch.guest_session_service = session.guest_svc
    orch.conversation_service = session.conv_svc
    orch.context_manager.conversation_service = session.conv_svc

    guest = await orch.guest_session_service.resolve(None)
    sid = guest.session_id
    conv = await session.conv_svc.create_conversation(
        session_id=sid,
        owner_session_hash=guest.token_hash,
        metadata={"org_problem_active": True}
    )
    cid = conv.conversation_id

    await session.conv_svc.append_message(cid, "user", "We struggle to turn our technology investments into business outcomes.")
    await session.conv_svc.append_message(cid, "assistant", "That points to an organizational maturity gap.")

    q_unrelated = "What is the difference between revenue and profit?"
    conv_ctx = await session.conv_svc.get_conversation_context(cid)
    conv_meta = dict(conv_ctx.metadata or {})

    is_general, has_obj, is_org = orch._evaluate_org_context(q_unrelated, conv_ctx, conv_meta)
    assert not is_org, "General definition question must not be classified as an organizational problem"
    assert not conv_meta.get("org_problem_active"), "Unrelated question should deactivate org problem flag"


# ==============================================================================
# Test F — Assessment objection persists
# ==============================================================================

def test_regression_test_f_assessment_objection_persists():
    """Verify assessment objection persists across subsequent turns without re-pitching link."""
    from app.response.prompt_loader import PromptLoader
    prompt_builder = ResponsePromptBuilder(ivan_prompt=PromptLoader().load())
    now = datetime.now(timezone.utc)
    context = ConversationContext(
        conversation_id="conv-f",
        session_id="sess-f",
        metadata={"assessment_objection_active": True},
        recent_messages=[
            Message(
                id="m1",
                conversation_id="conv-f",
                role=MessageRole.USER,
                content="I don't think an assessment will help us. We already know our problems.",
                created_at=now
            ),
            Message(
                id="m2",
                conversation_id="conv-f",
                role=MessageRole.ASSISTANT,
                content="Understood. Let's discuss your specific operational challenges directly.",
                created_at=now
            )
        ]
    )

    turn2_msg = "Then help me understand how to fix the issue."
    req = ResponseGenerationRequest(
        current_user_message=turn2_msg,
        conversation_context=context,
        intent_result=IntentResult(intent_type=IntentType.STRATEGIC, requires_knowledge=False, query=turn2_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=[]),
        retrieved_evidence=[]
    )

    messages = prompt_builder.build(req)
    prompt_text = messages[-1].content

    assert "CRITICAL DIRECTIVE - USER ASSESSMENT OBJECTION RESPECTED:" in prompt_text
    assert "https://nav.ac/dma7t" not in prompt_text
    assert "Do NOT provide the assessment link." in prompt_text
    assert "Do NOT push, defend, or recommend the assessment." in prompt_text


# ==============================================================================
# Test G — Direct assessment access remains functional
# ==============================================================================

@pytest.mark.asyncio
async def test_regression_test_g_direct_assessment_access():
    """Verify direct question for assessment access provides verified URL https://nav.ac/dma7t."""
    validator = GroundingValidator()
    user_msg = "Where can I fill the Strategic Maturity Assessment?"
    
    evidence = [
        RetrievedEvidence(
            chunk_id="assessment-smaf-authoritative",
            document_id="doc-strategic-maturity-assessment",
            document_name="Strategic Maturity Assessment Framework (SMAF)",
            content="Official Assessment Tool URL: https://nav.ac/dma7t\nSample Report URL: https://nav.ac/dmars",
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            similarity_score=1.0,
            token_count=50
        )
    ]
    response = "You can take the Strategic Maturity Assessment directly here: https://nav.ac/dma7t."
    gen_result = ResponseGenerationResult(response=response, model="gpt-4o", finish_reason="stop")
    req = ValidationRequest(
        generated_response=response,
        generation_result=gen_result,
        current_user_message=user_msg,
        retrieved_evidence=evidence,
        intent_result=IntentResult(intent_type=IntentType.FRAMEWORK, query=user_msg, requires_knowledge=True)
    )

    res = validator.validate(req)
    assert res.status == ValidationStatus.PASS
    assert "https://nav.ac/dma7t" in response
