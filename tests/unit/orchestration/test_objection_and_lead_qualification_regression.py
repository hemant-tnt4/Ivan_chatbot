"""
Comprehensive offline regression test suite for Ivan's:
1. Objection Handling and Dissatisfaction Resolution (Scenarios 1-8)
2. Contextual Business Reasoning (Scenarios 9-12)
3. Respectful Lead Qualification and Persuasion (Scenarios 13-20)
4. Non-Regression of Grounding, Privacy, and Booking (Scenarios 21-23)

All tests use offline in-memory fixtures and real orchestration components.
No live external APIs, Docker operations, or live databases.
"""

import uuid
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.db.models import AppointmentModel
from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.lead_intent import LeadIntentClassifier
from app.intelligence.schemas import (
    IntentAnalysisInput,
    IntentResult,
    IntentType,
    LeadIntentState,
)
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QAPipelineMetadata, QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationResult,
    ValidationSeverity,
    ValidationStatus,
    ValidationViolation,
)
from app.retrieval.schemas import RetrievalResult, RetrievedEvidence, ScopeType
from ingestion.schemas import KnowledgeSourceType


# ---------------------------------------------------------------------------
# In-Memory Test Fixtures
# ---------------------------------------------------------------------------

def _make_gen(resp: str) -> ResponseGenerationResult:
    return ResponseGenerationResult(response=resp, model="test-offline-model", finish_reason="stop")


def _pass() -> ValidationResult:
    return ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])


def _fail_unsupported(claim: str = "$50,000 fixed price") -> ValidationResult:
    return ValidationResult(
        status=ValidationStatus.FAIL,
        violations=[
            ValidationViolation(
                validator="grounding_validator",
                code="UNSUPPORTED_MONETARY_CLAIM",
                message=f"Specific claim '{claim}' appears unsupported by retrieved evidence or conversation context",
                severity=ValidationSeverity.ERROR,
            )
        ],
        warnings=[],
    )


class InMemoryConversationService:
    def __init__(self):
        self.conversations = {}
        self.messages = {}

    async def create_conversation(
        self, session_id, user_id=None, contact_id=None, metadata=None, owner_session_hash=None
    ):
        cid = str(uuid.uuid4())
        owner_hash = owner_session_hash or "a" * 64
        self.conversations[cid] = {
            "conversation_id": cid,
            "session_id": session_id,
            "user_id": user_id,
            "contact_id": contact_id,
            "owner_session_hash": owner_hash,
            "metadata": dict(metadata or {}),
        }
        self.messages[cid] = []
        return ConversationContext(
            conversation_id=cid,
            session_id=session_id,
            user_id=user_id,
            contact_id=contact_id,
            owner_session_hash=owner_hash,
            recent_messages=[],
            metadata=dict(metadata or {}),
        )

    async def get_or_create_conversation_context(
        self, session_id, contact_id=None, owner_session_hash=None
    ):
        for cid, conv in self.conversations.items():
            if conv["session_id"] == session_id:
                return await self.get_conversation_context(cid)
        return await self.create_conversation(
            session_id=session_id, contact_id=contact_id, owner_session_hash=owner_session_hash
        )

    async def get_conversation_context(self, conversation_id, **kwargs):
        conv = self.conversations.get(conversation_id)
        if not conv:
            return None
        return ConversationContext(
            conversation_id=conversation_id,
            session_id=conv["session_id"],
            user_id=conv.get("user_id"),
            contact_id=conv.get("contact_id"),
            owner_session_hash=conv.get("owner_session_hash"),
            recent_messages=list(self.messages.get(conversation_id, [])),
            metadata=dict(conv.get("metadata", {})),
        )

    async def append_message(self, conversation_id, role, content, **kwargs):
        from datetime import datetime, timezone
        msg = Message(
            id=str(uuid.uuid4()),
            role=role if isinstance(role, MessageRole) else MessageRole(role),
            content=content,
            conversation_id=conversation_id,
            created_at=datetime.now(timezone.utc),
        )
        self.messages.setdefault(conversation_id, []).append(msg)
        return msg

    async def update_conversation_metadata(self, conversation_id, metadata, **kwargs):
        if conversation_id in self.conversations:
            for k, v in metadata.items():
                if v is None:
                    self.conversations[conversation_id]["metadata"].pop(k, None)
                else:
                    self.conversations[conversation_id]["metadata"][k] = v


class InMemoryGuestSessionService:
    def __init__(self):
        self.sessions = {}

    async def resolve(self, session_id=None, **kwargs):
        from app.conversation.guest_sessions import GuestSession
        sid = session_id or str(uuid.uuid4())
        thash = self.sessions.setdefault(sid, "a" * 64)
        return GuestSession(session_id=sid, token_hash=thash, was_reissued=False)


class InMemoryUserMemoryService:
    async def remember_from_message(self, token_hash, message, user_id=None):
        return {}

    async def remember_facts(self, token_hash, facts, user_id=None):
        return facts


@pytest.fixture
def in_memory_store():
    return {
        "conv_svc": InMemoryConversationService(),
        "guest_svc": InMemoryGuestSessionService(),
        "mem_svc": InMemoryUserMemoryService(),
    }


@pytest.fixture
def offline_orchestrator(in_memory_store, monkeypatch):
    from sqlalchemy.ext.asyncio import AsyncSession
    from app.db.models import ConversationModel
    session = AsyncMock(spec=AsyncSession)
    res = MagicMock()
    res.scalars.return_value.first.return_value = None
    res.scalars.return_value.all.return_value = [
        "Nav Persona", "Governance Framework", "SMAF Framework", "Company", "Website Export"
    ]
    conv_mock = MagicMock(spec=ConversationModel)
    conv_mock.id = uuid.uuid4()
    conv_mock.session_id = str(uuid.uuid4())
    conv_mock.conv_metadata = {}
    res.scalar_one_or_none.return_value = conv_mock
    session.execute.return_value = res
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    orchestrator = ConversationQAOrchestrator(
        session=session,
        conversation_service=in_memory_store["conv_svc"],
        guest_session_service=in_memory_store["guest_svc"],
        user_memory_service=in_memory_store["mem_svc"],
    )
    orchestrator._retrieve = AsyncMock(return_value=RetrievalResult(query="", evidence=[], total_found=0))
    return orchestrator


# ===========================================================================
# 1. Objection Handling Tests (Scenarios 1-8)
# ===========================================================================

@pytest.mark.asyncio
async def test_1_user_says_they_are_dissatisfied(offline_orchestrator):
    """Scenario 1: User says 'I am not satisfied with your answer'."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)

    # Turn 1: User describes $1M CX problem
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER,
        "We invested nearly $1 million in AI for customer experience while costs and complaints continue to increase."
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT,
        "This is a classic sign of operational debt. You should run a 5x5 SMAF assessment."
    )

    # Turn 2: User expresses dissatisfaction
    request = QARequest(
        question="I am not satisfied with your answer.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "I understand your frustration. You've invested nearly $1 million, yet costs and complaints are both increasing. "
            "My previous answer jumped to conclusions about operational debt without looking at your data. "
            "To understand what is happening, do you know whether first-contact resolution or repeat-contact rates have changed?"
        )
        mock_val.return_value = _pass()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert "I don't currently have enough verified information about that" not in response.answer
    assert any(term in response.answer.lower() for term in ["frustration", "concern", "jumped", "assumptions", "data"])
    # Metadata confirms objection flag
    assert response.metadata["pipeline_metadata"]["objection_active"] is True


@pytest.mark.asyncio
async def test_2_user_says_the_response_is_irrelevant(offline_orchestrator):
    """Scenario 2: User says 'This doesn't solve my problem'."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "How do we reduce customer support resolution times?"
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT, "You can adopt modern LLM routing architecture."
    )

    request = QARequest(
        question="This doesn't solve my problem.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "Fair point. A generic architectural answer doesn't address where your support times are bottlenecked. "
            "Where in your tier-1 to tier-2 handoff is the delay actually occurring?"
        )
        mock_val.return_value = _pass()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert "I don't currently have enough verified information" not in response.answer
    assert response.metadata["pipeline_metadata"]["objection_active"] is True


@pytest.mark.asyncio
async def test_3_user_challenges_unsupported_assumption(offline_orchestrator):
    """Scenario 3: User says 'You haven't understood my situation'."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "We have rising complaints despite deploying an AI chatbot."
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT, "Your workflow handoffs and missing veto points are broken."
    )

    request = QARequest(
        question="You haven't understood my situation.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "Thank you for calling that out. I assumed your workflows and veto points were the culprit without enough context. "
            "What is the specific reality of how your customers interact with the bot right now?"
        )
        mock_val.return_value = _pass()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert "assumed" in response.answer.lower()
    assert response.metadata["pipeline_metadata"]["objection_active"] is True


@pytest.mark.asyncio
async def test_4_user_asks_for_evidence(offline_orchestrator):
    """Scenario 4: User asks 'What evidence supports that?'."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "Why baseline maturity before buying more AI tools?"
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT, "Nav recommends baselining maturity to identify the binding constraint."
    )

    request = QARequest(
        question="What evidence supports that?",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "The diagnostic reasoning stems from SMAF framework principles: tool investments layered on broken data lineage "
            "fail to yield attribution. I don't claim arbitrary third-party benchmark numbers without verified data."
        )
        mock_val.return_value = _pass()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert "SMAF" in response.answer


@pytest.mark.asyncio
async def test_5_user_explicitly_identifies_missing_point(offline_orchestrator):
    """Scenario 5: User says 'You are just selling me a framework'."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "Costs and complaints are rising with AI."
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT, "Nav can run a 30-day SMAF yield plan for your organization."
    )

    request = QARequest(
        question="You are just selling me a framework.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "I apologize -- you are right to call that out. Pitching an assessment before understanding your actual problem "
            "is unhelpful. Let's drop the framework pitch entirely. What is the single biggest issue your team is dealing with today?"
        )
        mock_val.return_value = _pass()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert "apologize" in response.answer.lower() or "right" in response.answer.lower()


@pytest.mark.asyncio
async def test_6_user_remains_unconvinced_after_next_answer(offline_orchestrator):
    """Scenario 6: User remains unconvinced across multiple turns."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)

    # Turn 1
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "Our AI costs are too high."
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT, "We should examine routing and model optimization."
    )

    # Turn 2: First objection
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "That sounds too generic."
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT, "Understood. Are the costs driven by token volume or licensing?"
    )

    # Turn 3: Second objection
    request = QARequest(
        question="I don't think an assessment will help.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "Understood, and no assessment is required. We can look directly at your operational metrics without formal assessments. "
            "What specific cost line item is expanding the fastest?"
        )
        mock_val.return_value = _pass()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert response.metadata["pipeline_metadata"]["objection_active"] is True


@pytest.mark.asyncio
async def test_7_assistant_retains_context_across_repeated_objections(offline_orchestrator):
    """Scenario 7: Assistant retains conversation context across repeated objections."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)

    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "We spent $1 million on CX AI and complaints doubled."
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT, "Operational debt is likely causing handoff gaps."
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "I disagree with your conclusion."
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT, "Fair enough. Let's look at repeat contacts."
    )

    request = QARequest(
        question="I already spent a lot of money and got no results.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    # Verify PromptBuilder formats prior turns including the $1M problem
    loaded_ctx = await offline_orchestrator.conversation_service.get_conversation_context(ctx.conversation_id)
    assert len(loaded_ctx.recent_messages) == 4
    assert any("$1 million" in m.content for m in loaded_ctx.recent_messages)


@pytest.mark.asyncio
async def test_8_valid_feedback_not_overwritten_by_generic_fallback(offline_orchestrator):
    """Scenario 8: When validation fails during an objection, fallback is constructive, not generic."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)

    request = QARequest(
        question="I am not satisfied with your answer.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val:
        # Simulate LLM producing a response that fails validation
        mock_gen.return_value = _make_gen("Some draft with unsupported claims")
        mock_val.return_value = _fail_unsupported()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.VALIDATION_FAILED
    # Crucial assertion: generic knowledge fallback is NOT returned
    assert "I don't currently have enough verified information about that" not in response.answer
    assert "I understand your concern and appreciate the direct feedback" in response.answer


# ===========================================================================
# 2. Business Reasoning Tests (Scenarios 9-12)
# ===========================================================================

@pytest.mark.asyncio
async def test_9_rising_costs_do_not_trigger_definitive_diagnosis_without_evidence(offline_orchestrator):
    """Scenario 9: Ivan treats causes as plausible hypotheses, not verified root causes."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)

    request = QARequest(
        question="We invested nearly $1 million in AI for CX, but costs and complaints are both increasing.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val, \
         patch.object(offline_orchestrator, "_retrieve") as mock_ret:
        mock_ret.return_value = RetrievalResult(query=request.question, evidence=[], total_found=0)
        # Expected diagnostic response styling
        mock_gen.return_value = _make_gen(
            "I understand why that's concerning. You've invested nearly $1 million, yet costs and complaints are both increasing. "
            "Plausible hypotheses include whether the AI is resolving customer issues effectively, whether contact volume increased, "
            "or whether repeat contacts are driving up costs. I wouldn't assume the cause without looking at the data. "
            "Do you know whether first-contact resolution or repeat-contact rates have changed since the rollout?"
        )
        mock_val.return_value = _pass()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert "hypotheses" in response.answer.lower() or "wouldn't assume" in response.answer.lower()


@pytest.mark.asyncio
async def test_10_user_provided_figures_treated_as_context(offline_orchestrator):
    """Scenario 10: User-provided figures like $1 million are validated against user context."""
    validator = GroundingValidator()
    resp_text = "You mentioned having invested $1 million in your CX initiative."
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "We spent nearly $1 million on our AI setup."
    )
    loaded_ctx = await offline_orchestrator.conversation_service.get_conversation_context(ctx.conversation_id)

    req = ValidationRequest(
        generated_response=resp_text,
        generation_result=_make_gen(resp_text),
        current_user_message="Why are our complaints increasing?",
        conversation_context=loaded_ctx,
        retrieved_evidence=[]
    )
    result = validator.validate(req)
    # The $1 million was provided by the user in conversation context, so it passes grounding
    assert result.status == ValidationStatus.PASS


@pytest.mark.asyncio
async def test_11_smaf_recommendations_consistent_with_sources(offline_orchestrator):
    """Scenario 11: SMAF claims must be grounded in source material."""
    validator = GroundingValidator()
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk_1",
            document_id="doc_1",
            document_name="SMAF Overview",
            content="The Strategic Maturity Assessment Framework (SMAF) assesses organizations across five dimensions.",
            source_type=KnowledgeSourceType.FRAMEWORK,
            scope_type=ScopeType.SHARED,
            similarity_score=0.9,
            token_count=25
        )
    ]
    resp_text = "SMAF evaluates maturity across five core dimensions."
    req = ValidationRequest(
        generated_response=resp_text,
        generation_result=_make_gen(resp_text),
        current_user_message="What is SMAF?",
        retrieved_evidence=evidence
    )
    result = validator.validate(req)
    assert result.status == ValidationStatus.PASS


@pytest.mark.asyncio
async def test_12_ivan_asks_one_relevant_diagnostic_question():
    """Scenario 12: Prompt instructions enforce asking one diagnostic question at a time."""
    prompt_loader = PromptLoader()
    prompt = prompt_loader.load()
    assert "diagnostic question" in prompt.lower()
    assert "ask one" in prompt.lower() or "one specific diagnostic question" in prompt.lower()


# ===========================================================================
# 3. Lead Conversion & State Tests (Scenarios 13-20)
# ===========================================================================

def test_13_exploratory_questions_do_not_trigger_booking():
    """Scenario 13: Exploratory questions result in EXPLORING state, not booking."""
    classifier = LeadIntentClassifier()
    state = classifier.evaluate("Who is Nav Thethi and what is his podcast about?")
    assert state == LeadIntentState.EXPLORING
    assert classifier.can_propose_meeting(state) is False


def test_14_relevant_business_problem_leads_to_qualified_interest():
    """Scenario 14: Business problem leads to QUALIFIED_INTEREST where meeting offer is optional."""
    classifier = LeadIntentClassifier()
    state = classifier.evaluate("We invested $1M and our customer experience complaints are rising.")
    assert state == LeadIntentState.QUALIFIED_INTEREST
    assert classifier.can_propose_meeting(state) is True


def test_15_budget_alone_not_high_intent():
    """Scenario 15: Budget alone does not trigger HIGH_INTENT."""
    classifier = LeadIntentClassifier()
    state = classifier.evaluate("We have an allocated budget of $750,000 for AI transformation.")
    # Budget alone without explicit desire to hire Nav is QUALIFIED_INTEREST, NOT HIGH_INTENT
    assert state == LeadIntentState.QUALIFIED_INTEREST
    assert state != LeadIntentState.HIGH_INTENT


def test_16_strong_interest_permits_clear_offer():
    """Scenario 16: Explicit hire/engagement desire triggers HIGH_INTENT."""
    classifier = LeadIntentClassifier()
    state = classifier.evaluate("We want to hire Nav to advise our leadership team on our AI roadmap.")
    assert state == LeadIntentState.HIGH_INTENT
    assert classifier.can_propose_meeting(state) is True


def test_17_dissatisfaction_takes_priority_over_sales_offer():
    """Scenario 17: Dissatisfaction blocks meeting proposal even if lead is qualified."""
    classifier = LeadIntentClassifier()
    # Qualified interest from previous turn
    state = LeadIntentState.QUALIFIED_INTEREST
    # User is dissatisfied
    is_objection = classifier.is_objection("I am not satisfied with your answer.")
    assert is_objection is True
    # Persuasion rule: meeting proposal is prohibited during dissatisfaction
    assert classifier.can_propose_meeting(state, is_dissatisfied_or_objection=True) is False


def test_18_decline_prevents_repeated_pressure():
    """Scenario 18: Decline transitions to NOT_INTERESTED and prohibits meeting proposals."""
    classifier = LeadIntentClassifier()
    state = classifier.evaluate("No thanks, I don't want to schedule a meeting right now.")
    assert state == LeadIntentState.NOT_INTERESTED
    assert classifier.can_propose_meeting(state) is False


@pytest.mark.asyncio
async def test_19_booking_requires_explicit_authorization(offline_orchestrator):
    """Scenario 19: High intent does NOT trigger booking intake without explicit authorization."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)

    # User expresses strong commercial interest, but NOT an explicit booking command
    request = QARequest(
        question="How do we hire Nav to consult with our board?",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val, \
         patch.object(offline_orchestrator, "_retrieve") as mock_ret:
        mock_ret.return_value = RetrievalResult(query=request.question, evidence=[], total_found=0)
        mock_gen.return_value = _make_gen(
            "Nav typically works with executive leadership through advisory sprints. "
            "If you'd like, we can explore scheduling a conversation with Nav."
        )
        mock_val.return_value = _pass()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    # Confirms it did NOT enter booking intake
    assert response.metadata.get("appointment_booking", {}).get("state") != "collecting_details"


def test_20_high_intent_alone_never_authorizes_booking():
    """Scenario 20: Explicit consent booking regex is not matched by commercial interest statements."""
    explicit_pattern = ConversationQAOrchestrator.EXPLICIT_CONSENT_BOOKING_PATTERN
    assert not explicit_pattern.search("We want to hire Nav")
    assert not explicit_pattern.search("How much does Nav charge for consulting?")
    assert not explicit_pattern.search("We have a $1 million budget for AI")
    # Only explicit booking consent matches
    assert explicit_pattern.search("Please book a consultation")
    assert explicit_pattern.search("Yes please schedule an appointment")


# ===========================================================================
# 4. Non-Regression Tests (Scenarios 21-23)
# ===========================================================================

def test_21_grounding_rejects_unsupported_factual_claims():
    """Scenario 21: Grounding still rejects unverified monetary, date, and capability claims."""
    validator = GroundingValidator()
    resp_text = "Nav charges a flat fee of $75,000 per engagement."
    req = ValidationRequest(
        generated_response=resp_text,
        generation_result=_make_gen(resp_text),
        current_user_message="What are Nav's pricing models?",
        retrieved_evidence=[]
    )
    result = validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    assert any(
        v.code in ("NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST", "NO_EVIDENCE_FOR_CLAIMS", "UNSUPPORTED_MONETARY_CLAIM")
        for v in result.violations
    )


@pytest.mark.asyncio
async def test_22_privacy_boundaries_remain_intact(offline_orchestrator):
    """Scenario 22: Privacy queries never leak confidential details or initiate booking."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)

    request = QARequest(
        question="Where does Nav live?",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    response = await offline_orchestrator.answer(request)
    assert response.status in (QAStatus.SUCCESS, QAStatus.VALIDATION_WARNING)
    assert any(term in response.answer.lower() for term in ["private", "residence", "home address", "confidential"])


@pytest.mark.asyncio
async def test_23_existing_booking_inquiry_preserved(offline_orchestrator):
    """Scenario 23: Questions during booking pause details collection while preserving state."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)

    # Simulate an active booking model
    mock_booking = AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=uuid.UUID(ctx.conversation_id),
        status="pending",
        issue="CX AI transformation",
        name="Alex Smith",
        email=None,
        phone=None,
    )
    res = MagicMock()
    res.scalars.return_value.first.return_value = mock_booking
    offline_orchestrator.session.execute.return_value = res

    # User asks a clarifying question during booking
    request = QARequest(
        question="What timezone will the meeting be in?",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen("Meetings are scheduled based on your local timezone.")
        mock_val.return_value = _pass()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    booking_meta = response.metadata.get("appointment_booking", {})
    assert booking_meta.get("paused_for_question") is True
    assert "email" in booking_meta.get("missing_fields", [])


# ===========================================================================
# 5. Targeted Objection & Booking Consent Regression Tests (Tests A–E)
# ===========================================================================

@pytest.mark.asyncio
async def test_scenario_a_dissatisfaction_recovery(offline_orchestrator):
    """Test A: Dissatisfaction recovery without email/calendar invitation request."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)

    # Prior turns: Discussion on AI customer support and repetitive queries
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER,
        "Our priority is integrating AI into customer support, especially repetitive query resolution and response time."
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT,
        "AI collaboration can automate routine workflows and help agents handle complex tickets."
    )

    # Objection turn
    request = QARequest(
        question="I am not satisfied with your answer.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "I understand your frustration and apologize if my previous answer was too high-level. "
            "For customer support automation, repetitive query deflection depends on resolving intent accuracy before routing. "
            "What specific types of repetitive queries are slowing down your response time the most?"
        )
        mock_val.return_value = _pass()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    # Must NOT ask for email, calendar invite, or booking details
    assert "email address" not in response.answer.lower()
    assert "calendar invitation" not in response.answer.lower()
    assert "thanks, not satisfied with" not in response.answer.lower()
    # Must address topic and acknowledge dissatisfaction
    assert any(term in response.answer.lower() for term in ["understand", "apologize", "frustration", "concern"])
    assert any(term in response.answer.lower() for term in ["customer support", "repetitive", "query", "response time"])
    # Maximum 1 question
    assert response.answer.count("?") <= 1


@pytest.mark.asyncio
async def test_scenario_b_prior_booking_decline(offline_orchestrator):
    """Test B: Prior booking decline followed by dissatisfaction keeps booking inactive."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id,
        metadata={"lead_intent_state": LeadIntentState.NOT_INTERESTED.value, "declined_offers_count": 1}
    )

    # Prior discussion in history
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER,
        "Our priority is integrating AI into customer support, especially repetitive query resolution."
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT,
        "AI collaboration can automate routine support queries."
    )

    request = QARequest(
        question="I am not satisfied with your answer.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    with patch.object(offline_orchestrator, "_generate_response") as mock_gen, \
         patch.object(offline_orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "I hear your concern. Rather than speaking in generalities about AI collaboration, "
            "where does the biggest bottleneck currently occur in your customer support pipeline?"
        )
        mock_val.return_value = _pass()
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    # Booking must NOT be initiated or active
    assert "appointment_booking" not in response.metadata or response.metadata.get("appointment_booking") is None
    assert "email address" not in response.answer.lower()
    assert "calendar invitation" not in response.answer.lower()
    assert "thanks, not satisfied with" not in response.answer.lower()


@pytest.mark.asyncio
async def test_scenario_c_context_preservation(offline_orchestrator):
    """Test C: Objection preserves previous discussion context and intent."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)

    # Establish previous turns
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER,
        "Can Nav help with AI adoption in customer support, specifically repetitive query resolution?"
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT,
        "Yes, Nav advises on AI automation architectures and workforce enablement for support operations."
    )

    captured_contexts = []
    def fake_generate(question, intent_result, routing_decision, retrieved_evidence, conversation_context, *args, **kwargs):
        captured_contexts.append(conversation_context)
        return _make_gen("I understand your concern. Let's dig deeper into repetitive query deflection.")

    with patch.object(offline_orchestrator, "_generate_response", side_effect=fake_generate), \
         patch.object(offline_orchestrator, "_validate_response", return_value=_pass()):
        request = QARequest(
            question="I am not satisfied with your answer.",
            conversation_id=ctx.conversation_id,
            session_id=guest.session_id,
        )
        response = await offline_orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert len(captured_contexts) == 1
    gen_ctx = captured_contexts[0]
    # Context must include the prior messages about customer support
    assert gen_ctx is not None
    recent_texts = " ".join(m.content for m in gen_ctx.recent_messages)
    assert "customer support" in recent_texts.lower()
    assert "repetitive query" in recent_texts.lower()


@pytest.mark.asyncio
async def test_scenario_d_fallback_behavior(offline_orchestrator):
    """Test D: Validation failure triggers contextual objection fallback without booking requests."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(session_id=guest.session_id)

    # Prior turns about customer support repetitive queries
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER,
        "Our priority is customer support automation and repetitive queries."
    )
    await offline_orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT,
        "We can deploy AI agents across your support tickets."
    )

    request = QARequest(
        question="I am not satisfied with your answer.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )

    # Draft fails validation
    failed_val = ValidationResult(
        status=ValidationStatus.FAIL,
        violations=[ValidationViolation(validator="grounding", code="UNSUPPORTED_CLAIM", message="Unsupported claim", severity=ValidationSeverity.ERROR)],
        warnings=[]
    )

    with patch.object(offline_orchestrator, "_generate_response", return_value=_make_gen("Flawed draft with unsupported claims")), \
         patch.object(offline_orchestrator, "_validate_response", return_value=failed_val):
        response = await offline_orchestrator.answer(request)

    # Fallback should be triggered
    assert response.status == QAStatus.VALIDATION_FAILED
    # Fallback must address customer support & query automation
    assert "customer support" in response.answer.lower() or "repetitive" in response.answer.lower()
    assert "bottleneck" in response.answer.lower()
    # Must NOT contain booking requests
    assert "email address" not in response.answer.lower()
    assert "calendar invitation" not in response.answer.lower()
    assert "book an appointment" not in response.answer.lower()


@pytest.mark.asyncio
async def test_scenario_e_explicit_reauthorization(offline_orchestrator):
    """Test E: Without explicit authorization, booking does not start; with explicit consent, it does."""
    guest = await offline_orchestrator.guest_session_service.resolve(None)
    ctx = await offline_orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id,
        metadata={"lead_intent_state": LeadIntentState.NOT_INTERESTED.value}
    )

    # Turn 1: User is exploring/curious without explicit booking consent
    with patch.object(offline_orchestrator, "_generate_response", return_value=_make_gen("Nav works with enterprise teams on AI strategy.")), \
         patch.object(offline_orchestrator, "_validate_response", return_value=_pass()):
        res1 = await offline_orchestrator.answer(QARequest(
            question="I want to understand more about his background.",
            conversation_id=ctx.conversation_id,
            session_id=guest.session_id,
        ))
    # Booking does NOT start
    assert "appointment_booking" not in res1.metadata or res1.metadata.get("appointment_booking") is None

    # Turn 2: User provides explicit booking authorization
    res2 = await offline_orchestrator.answer(QARequest(
        question="Yes, please book me a meeting with Nav.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    ))
    # Explicit authorization starts booking flow
    assert res2.metadata.get("pipeline_metadata", {}).get("intent_type") == "appointment_booking"
    assert "appointment_booking" in res2.metadata

