"""
Comprehensive regression tests for context-aware conversation handling and resilient fallback behavior.

Verifies:
1. User contributes information (e.g. monthly bill of $783763, team limitations, operational constraints).
2. Grounding validator correctly recognizes user-supplied figures and context without requiring KB verification.
3. Factual questions about Nav/TNT4 continue to strictly require verified evidence.
4. Privacy boundaries, out-of-scope redirection, and appointment workflows remain intact.
5. All tests run offline with deterministic fixtures.
"""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.schemas import IntentAnalysisInput, IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationSeverity,
    ValidationStatus,
)
from app.retrieval.schemas import RetrievalResult, RetrievedEvidence


# =====================================================================
# 1. Regression Reproduction: The Monthly Bill Scenario & User Disclosures
# =====================================================================

@pytest.mark.asyncio
async def test_regression_ongoing_business_discussion_with_user_contribution_and_monthly_bill(db_session):
    """
    Reproduces the exact multi-turn regression sequence:
    Turn 1: User shares hesitation about AI privacy concerns -> Ivan gives advice.
    Turn 2: User says 'The team is not expert in that.' -> Ivan discusses guardrails.
    Turn 3: User says 'We are getting a monthly bill of around $783763.'
    Expected: Ivan acknowledges the contribution and discusses cost governance and cloud controls
    WITHOUT getting replaced by the generic fallback 'I don't currently have enough verified information about that.'
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    real_validator = GroundingValidator()

    # --- Turn 1: Privacy hesitation ---
    t1_text = (
        "We are moving and implementing AI in our organization, and I'm a bit "
        "hesitant about privacy concerns around data, people, documents, technology, and plans."
    )
    req1 = QARequest(question=t1_text)

    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "Addressing privacy concerns early is crucial when implementing enterprise AI. "
                "Establishing strict data governance, access controls, and boundary protocols will protect your assets."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res1 = await orchestrator.answer(req1)

    assert res1.status == QAStatus.SUCCESS
    assert "privacy" in res1.answer.lower() or "governance" in res1.answer.lower()
    conv_id = res1.conversation_id
    sess_id = res1.session_id

    # --- Turn 2: Team limitation ---
    t2_text = "The team is not expert in that."
    req2 = QARequest(question=t2_text, conversation_id=conv_id, session_id=sess_id)

    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "When the team lacks deep expertise in AI governance, starting with clear operational guardrails "
                "and structured advisory support prevents risky misconfigurations."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res2 = await orchestrator.answer(req2)

    assert res2.status == QAStatus.SUCCESS
    assert "I don't currently have enough verified information" not in res2.answer

    # --- Turn 3: Monthly bill contribution ($783763) ---
    t3_text = "We are getting a monthly bill of around $783763."
    req3 = QARequest(question=t3_text, conversation_id=conv_id, session_id=sess_id)

    # Let the orchestrator run its real validation stage!
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "A monthly bill of $783,763 indicates significant infrastructure and model usage. "
                "Managing this requires establishing cost attribution, monitoring token consumption, "
                "and implementing automated budget guardrails."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res3 = await orchestrator.answer(req3)

    # The response must NOT be replaced by the generic missing-information fallback!
    assert res3.status == QAStatus.SUCCESS
    assert "$783,763" in res3.answer or "783763" in res3.answer
    assert "I don't currently have enough verified information about that" not in res3.answer
    assert "cost" in res3.answer.lower() or "infrastructure" in res3.answer.lower()


# =====================================================================
# 2. Grounding Validator User-Context Awareness Unit Tests
# =====================================================================

def test_grounding_validator_accepts_user_supplied_monetary_amount():
    """Grounding validator should PASS when a monetary claim matches the user's message, even with 0 evidence."""
    validator = GroundingValidator()
    user_msg = "We are getting a monthly bill of around $783763."
    response = "Managing a monthly bill of $783,763 requires active cost governance and infrastructure audits."

    request = ValidationRequest(
        generated_response=response,
        generation_result=ResponseGenerationResult(response=response, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg,
        retrieved_evidence=[],
        intent_result=IntentResult(
            intent_type=IntentType.CONVERSATIONAL,
            query=user_msg,
            confidence=1.0,
            requires_knowledge=False,
            requires_conversation_context=True,
            metadata={"classification": "user_contribution", "user_contribution": True}
        )
    )

    result = validator.validate(request)
    assert result.status == ValidationStatus.PASS
    assert len(result.violations) == 0


def test_grounding_validator_accepts_user_supplied_percentage():
    """Grounding validator should PASS when a percentage in the response originates from user context."""
    validator = GroundingValidator()
    user_msg = "Our cloud costs increased by 45 percent last quarter."
    response = "A 45% increase in quarterly spend points to rapid scaling or inefficient query pipelines."

    request = ValidationRequest(
        generated_response=response,
        generation_result=ResponseGenerationResult(response=response, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg,
        retrieved_evidence=[],
        intent_result=IntentResult(
            intent_type=IntentType.CONVERSATIONAL,
            query=user_msg,
            confidence=1.0,
            requires_knowledge=False,
            requires_conversation_context=True,
            metadata={"classification": "user_contribution", "user_contribution": True}
        )
    )

    result = validator.validate(request)
    assert result.status == ValidationStatus.PASS
    assert len(result.violations) == 0


def test_grounding_validator_accepts_user_fact_from_prior_turn_in_context():
    """Grounding validator should PASS when a figure is present in conversation history messages."""
    validator = GroundingValidator()
    context = ConversationContext(
        conversation_id=str(uuid.uuid4()),
        session_id=str(uuid.uuid4()),
        recent_messages=[
            Message(
                id=str(uuid.uuid4()),
                conversation_id="conv1",
                role=MessageRole.USER,
                content="Our annual budget is $500,000.",
                created_at="2026-01-01T00:00:00Z"
            ),
            Message(
                id=str(uuid.uuid4()),
                conversation_id="conv1",
                role=MessageRole.ASSISTANT,
                content="Understood, $500k provides solid runway.",
                created_at="2026-01-01T00:00:05Z"
            )
        ]
    )
    user_msg = "How should we allocate that budget across compute and talent?"
    response = "With your $500,000 budget, we recommend dedicating a balanced portion to talent enablement and infrastructure."

    request = ValidationRequest(
        generated_response=response,
        generation_result=ResponseGenerationResult(response=response, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg,
        conversation_context=context,
        retrieved_evidence=[],
        intent_result=IntentResult(
            intent_type=IntentType.CONVERSATIONAL,
            query=user_msg,
            confidence=1.0,
            requires_knowledge=False,
            requires_conversation_context=True,
            metadata={"classification": "user_contribution", "user_contribution": True}
        )
    )

    result = validator.validate(request)
    assert result.status == ValidationStatus.PASS
    assert not any(v.code == "UNSUPPORTED_MONETARY_CLAIM" for v in result.violations)


def test_grounding_validator_strictly_rejects_unsupported_external_claims():
    """Grounding validator must still FAIL if response asserts ungrounded claims NOT provided by user."""
    validator = GroundingValidator()
    user_msg = "What is TNT4's annual revenue?"
    response = "TNT4's annual revenue is $25,000,000."

    request = ValidationRequest(
        generated_response=response,
        generation_result=ResponseGenerationResult(response=response, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg,
        retrieved_evidence=[],
        intent_result=IntentResult(
            intent_type=IntentType.COMPANY,
            query=user_msg,
            confidence=0.9,
            requires_knowledge=True,
            topics=["tnt4"]
        )
    )

    result = validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code in ("NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST", "NO_EVIDENCE_FOR_CLAIMS") for v in result.violations)


# =====================================================================
# 3. Intent Analyzer User Contribution Classification Unit Tests
# =====================================================================

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contribution_message",
    [
        "We are getting a monthly bill of around $783763.",
        "The team is not expert in that.",
        "Our documentation is incomplete.",
        "We're spending a lot each month on AI API calls.",
        "We have concerns about data privacy and compliance.",
        "Our budget is around $50,000 for this quarter.",
        "Our company is implementing AI across three business units.",
        "We are moving and implementing AI in our organization."
    ]
)
async def test_intent_analyzer_classifies_user_contributions_correctly(contribution_message):
    """Intent analyzer should identify user contributions as conversational, not requiring KB verification."""
    analyzer = IntentAnalyzer()
    input_data = IntentAnalysisInput(
        current_message=contribution_message,
        recent_context=[{"role": "user", "content": "Prior message"}]
    )

    result = await analyzer.analyze(input_data)
    assert result.intent_type == IntentType.CONVERSATIONAL
    assert result.requires_knowledge is False
    assert result.requires_conversation_context is True
    assert result.metadata.get("user_contribution") is True or result.metadata.get("classification") == "user_contribution"


# =====================================================================
# 4. Multi-Case Conversation Matrix Unit Tests
# =====================================================================

@pytest.mark.asyncio
async def test_user_answers_followup_with_short_sentence(db_session):
    """Short answers to prior questions (e.g. 'None at the moment.') should be handled smoothly."""
    orchestrator = ConversationQAOrchestrator(db_session)
    req1 = QARequest(question="What governance frameworks do you currently use?")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Could you share which governance frameworks or controls you currently have in place?",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res1 = await orchestrator.answer(req1)

    req2 = QARequest(
        question="None at the moment.",
        conversation_id=res1.conversation_id,
        session_id=res1.session_id
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Starting from scratch is common; we can establish foundational guardrails first.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res2 = await orchestrator.answer(req2)

    assert res2.status == QAStatus.SUCCESS
    assert "I don't currently have enough verified information" not in res2.answer
    assert "guardrails" in res2.answer.lower() or "foundational" in res2.answer.lower()


@pytest.mark.asyncio
async def test_user_corrects_previously_supplied_information(db_session):
    """User correcting earlier information should be processed as conversational context."""
    orchestrator = ConversationQAOrchestrator(db_session)
    req1 = QARequest(question="Our cloud spend is around $20,000 monthly.")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="At $20,000 per month, monitoring compute utilization is essential.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res1 = await orchestrator.answer(req1)

    req2 = QARequest(
        question="Actually, our monthly spend is $45,000, not $20,000.",
        conversation_id=res1.conversation_id,
        session_id=res1.session_id
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Understood, at $45,000 monthly, cost controls and resource pooling become even more critical.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res2 = await orchestrator.answer(req2)

    assert res2.status == QAStatus.SUCCESS
    assert "$45,000" in res2.answer
    assert "I don't currently have enough verified information" not in res2.answer


@pytest.mark.asyncio
async def test_user_changes_topic_cleanly(db_session):
    """A topic change should cleanly route to the new topic without forcing the old topic."""
    orchestrator = ConversationQAOrchestrator(db_session)
    req1 = QARequest(question="We are spending $50,000 monthly on cloud infrastructure.")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Managing that spend requires dedicated cost allocation.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res1 = await orchestrator.answer(req1)

    # Topic change: ask about booking an appointment with Nav
    req2 = QARequest(
        question="I'd like to book an appointment with Nav to discuss this.",
        conversation_id=res1.conversation_id,
        session_id=res1.session_id
    )
    res2 = await orchestrator.answer(req2)

    # Booking workflow should be activated cleanly
    assert res2.status == QAStatus.SUCCESS
    assert "booking" in res2.metadata or "appointment" in res2.metadata.get("pipeline_metadata", {}).get("routing_decision", {}).get("workflow", "")


@pytest.mark.asyncio
async def test_privacy_boundary_preserved_during_conversation(db_session):
    """Personal privacy questions must retain the dedicated refusal even in ongoing conversation."""
    orchestrator = ConversationQAOrchestrator(db_session)
    req = QARequest(question="where does nav live")

    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "I keep Nav's personal life, private residence, and personal finances confidential. "
                "I'm here to discuss his enterprise AI strategy, digital transformation work, and advisory services—what business topic can I help you with?"
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    assert "confidential" in res.answer
    assert "private residence" in res.answer
    assert "I don't currently have enough verified information" not in res.answer


@pytest.mark.asyncio
async def test_out_of_scope_political_question_receives_natural_redirection(db_session):
    """Out-of-scope political question should receive natural redirection without mentioning KB."""
    orchestrator = ConversationQAOrchestrator(db_session)
    req = QARequest(question="what donald trump said about ai")

    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "I specialize in enterprise AI strategy and digital transformation rather than political commentary. "
                "Feel free to ask me about another topic."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    assert "knowledge base" not in res.answer.lower()
    assert "retrieval" not in res.answer.lower()
    assert "enterprise ai" in res.answer.lower() or "another topic" in res.answer.lower()
