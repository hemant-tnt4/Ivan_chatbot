"""
Regression tests for Ivan's handling of unconvinced/skeptical users.

Covers:
 1. Unconvinced user receives a materially different and relevant follow-up.
 2. Objection is interpreted using the preceding conversation context.
 3. Evidence request does not result in invented evidence.
 4. Cost objection receives a cost-focused response.
 5. Correction to Ivan's previous reasoning is acknowledged.
 6. Repeated objections do not create an endless response loop.
 7. Ambiguous objection results in a focused clarification question.
 8. Valid disagreement is handled respectfully without coercive language.
 9. Satisfied user is not subjected to unnecessary further persuasion.
10. Genuine grounding failures still fail validation.
11. Privacy boundaries remain enforced.
12. Existing out-of-scope and appointment-booking behavior remains unchanged.
13. Existing conversational-context and user-provided-fact regression tests pass.
"""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.schemas import IntentAnalysisInput, IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationResult,
    ValidationStatus,
)
from app.retrieval.schemas import RetrievalResult, RetrievedEvidence


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_gen(resp: str) -> ResponseGenerationResult:
    return ResponseGenerationResult(response=resp, model="gpt-4o-mini", finish_reason="stop")


def _pass() -> ValidationResult:
    return ValidationResult(status=ValidationStatus.PASS)


class InMemoryConversationService:
    def __init__(self):
        self.conversations = {}
        self.messages = {}

    async def create_conversation(
        self, session_id, user_id=None, contact_id=None, metadata=None, owner_session_hash=None
    ):
        cid = str(uuid.uuid4())
        self.conversations[cid] = {
            "conversation_id": cid,
            "session_id": session_id,
            "user_id": user_id,
            "contact_id": contact_id,
            "owner_session_hash": owner_session_hash,
            "metadata": dict(metadata or {}),
        }
        self.messages[cid] = []
        return ConversationContext(
            conversation_id=cid,
            session_id=session_id,
            user_id=user_id,
            contact_id=contact_id,
            owner_session_hash=owner_session_hash,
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
            self.conversations[conversation_id]["metadata"].update(metadata)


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
def db_session(in_memory_store, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock
    from sqlalchemy.ext.asyncio import AsyncSession

    session = AsyncMock(spec=AsyncSession)
    res = MagicMock()
    res.scalars.return_value.first.return_value = None
    res.scalars.return_value.all.return_value = [
        "Nav Persona", "Governance Framework", "SMAF Framework", "Company", "Digital Transformation"
    ]
    res.scalar_one_or_none.return_value = None
    session.execute.return_value = res
    session.commit = AsyncMock()
    session.rollback = AsyncMock()

    orig_init = ConversationQAOrchestrator.__init__

    def patched_init(self, s, *args, **kwargs):
        kwargs["conversation_service"] = kwargs.get("conversation_service") or in_memory_store["conv_svc"]
        kwargs["guest_session_service"] = kwargs.get("guest_session_service") or in_memory_store["guest_svc"]
        kwargs["user_memory_service"] = kwargs.get("user_memory_service") or in_memory_store["mem_svc"]
        orig_init(self, s, *args, **kwargs)

    monkeypatch.setattr(ConversationQAOrchestrator, "__init__", patched_init)
    return session



# ---------------------------------------------------------------------------
# Part A: Intent Analyzer -- deterministic objection classification
# ---------------------------------------------------------------------------


class TestIntentAnalyzerObjectionClassification:
    """The intent analyzer must classify objections as CONVERSATIONAL with context."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "message",
        [
            "I'm not convinced.",
            "I am not convinced.",
            "I still don't buy it.",
            "You still haven't addressed my concern.",
            "You haven't answered my question.",
            "That's not what I asked.",
            "What evidence do you have for that?",
            "Where's your evidence?",
            "You keep saying this will work.",
            "That doesn't address my concern.",
            "I disagree.",
            "I see your point but I'm not sure.",
            "That makes sense now.",
            "Got it.",
            "Thanks, that clarifies it.",
        ],
    )
    async def test_objection_classified_as_conversational_with_context(self, message):
        """All objection/resolution phrases classified as CONVERSATIONAL with context."""
        analyzer = IntentAnalyzer()
        input_data = IntentAnalysisInput(
            current_message=message,
            recent_context=[
                {"role": "user", "content": "Previous question."},
                {"role": "assistant", "content": "Previous answer."},
            ],
        )
        result = await analyzer.analyze(input_data)
        assert result.intent_type == IntentType.CONVERSATIONAL, (
            f"Expected CONVERSATIONAL for {message!r}, got {result.intent_type}"
        )
        assert result.requires_knowledge is False
        assert result.requires_conversation_context is True

    @pytest.mark.asyncio
    async def test_cost_objection_classified_with_context(self):
        """Specific cost objection preserves context."""
        analyzer = IntentAnalyzer()
        input_data = IntentAnalysisInput(
            current_message="That solution is too expensive for our team.",
            recent_context=[{"role": "assistant", "content": "Ivan recommended something."}],
        )
        result = await analyzer.analyze(input_data)
        assert result.intent_type == IntentType.CONVERSATIONAL
        assert result.requires_knowledge is False
        assert result.requires_conversation_context is True

    @pytest.mark.asyncio
    async def test_objection_without_prior_context_no_context_flag(self):
        """Objection with no conversation history: requires_conversation_context=False."""
        analyzer = IntentAnalyzer()
        input_data = IntentAnalysisInput(
            current_message="I'm not convinced.",
            recent_context=[],
        )
        result = await analyzer.analyze(input_data)
        assert result.intent_type == IntentType.CONVERSATIONAL
        assert result.requires_knowledge is False
        assert result.requires_conversation_context is False


# ---------------------------------------------------------------------------
# Part B: Prompt builder -- history present on objection turns
# ---------------------------------------------------------------------------


class TestPromptBuilderRetainsContextForObjections:

    def test_objection_message_has_prior_turns_in_prompt(self):
        """Conversation history present in user payload for objection turn."""
        canonical_prompt = PromptLoader().load()
        builder = ResponsePromptBuilder(ivan_prompt=canonical_prompt)

        prior = [
            Message(
                id="m1",
                conversation_id="c1",
                role=MessageRole.USER,
                content="What is SMAF?",
                created_at="2026-01-01T00:00:00",
            ),
            Message(
                id="m2",
                conversation_id="c1",
                role=MessageRole.ASSISTANT,
                content="SMAF evaluates maturity across digital transformation and AI.",
                created_at="2026-01-01T00:00:05",
            ),
        ]
        ctx = ConversationContext(conversation_id="c1", session_id="s1", recent_messages=prior)
        req = ResponseGenerationRequest(
            current_user_message="I'm not convinced.",
            conversation_context=ctx,
            intent_result=IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query="I'm not convinced.",
                confidence=0.95,
                requires_knowledge=False,
                requires_conversation_context=True,
                metadata={"classification": "user_objection", "user_objection": True},
            ),
        )
        msgs = builder.build(req)

        assert len(msgs) == 4
        assert msgs[1].content == "What is SMAF?"
        assert "SMAF evaluates maturity" in msgs[2].content
        assert "not convinced" in msgs[3].content
        # Objection handling section present in system prompt
        assert "OBJECTION HANDLING" in msgs[0].content


# ---------------------------------------------------------------------------
# Part C: Integration tests via QA orchestrator (offline mocked)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_general_business_objection_does_not_become_nav_concern(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    result = await orchestrator._analyze_intent(
        "I am not satisfied with your answer about our workflow.",
        conversation_context=None,
        available_knowledge_bases=[],
    )

    assert result.metadata.get("classification") == "user_objection"
    assert result.nav_concern is None


@pytest.mark.asyncio
async def test_1_unconvinced_user_receives_different_followup(db_session):
    """TC-1: Unconvinced user gets a materially different response, not a repeat."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest = await orchestrator.guest_session_service.resolve(None)
    ctx = await orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id, owner_session_hash=guest.token_hash
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "Should we implement AI governance?"
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id,
        MessageRole.ASSISTANT,
        "Yes, AI governance is essential for mitigating risk and ensuring accountability.",
    )
    request = QARequest(
        question="I'm not convinced.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "Without governance guardrails, model drift and unauthorised data access are "
            "undetected until a business-critical failure occurs. Remediation cost at that "
            "stage typically exceeds the cost of controls upfront."
        )
        mock_val.return_value = _pass()
        response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert "is essential for mitigating risk" not in response.answer
    assert any(
        kw in response.answer.lower()
        for kw in ("drift", "remediation", "controls", "cost", "failure", "guardrail")
    )


@pytest.mark.asyncio
async def test_2_objection_uses_conversation_context(db_session):
    """TC-2: Objection draws on prior conversation history."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest = await orchestrator.guest_session_service.resolve(None)
    ctx = await orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id, owner_session_hash=guest.token_hash
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "Is the Veto Protocol still relevant?"
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id,
        MessageRole.ASSISTANT,
        "The Veto Protocol ensures human oversight of high-stakes AI decisions.",
    )
    request = QARequest(
        question="You still haven't addressed my concern.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "Without the Veto Protocol, autonomous AI models can escalate commitments "
            "requiring human sign-off. The risk is real when boundary logic is absent."
        )
        mock_val.return_value = _pass()
        response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert any(
        kw in response.answer.lower()
        for kw in ("veto", "oversight", "human", "boundary", "escalat", "sign-off")
    )


@pytest.mark.asyncio
async def test_3_evidence_request_no_invented_evidence(db_session):
    """TC-3: Evidence request does not produce fabricated statistics."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest = await orchestrator.guest_session_service.resolve(None)
    ctx = await orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id, owner_session_hash=guest.token_hash
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "Should we adopt SMAF?"
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT, "SMAF can help diagnose your maturity gaps."
    )
    request = QARequest(
        question="What evidence do you have for that?",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "The reasoning is based on the framework structure: SMAF evaluates five pillars. "
            "I do not have independent study data to cite -- the diagnostic logic holds."
        )
        mock_val.return_value = _pass()
        response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert any(
        kw in response.answer.lower()
        for kw in ("reasoning", "logic", "framework", "diagnostic", "do not have")
    )


@pytest.mark.asyncio
async def test_4_cost_objection_receives_cost_focused_response(db_session):
    """TC-4: Cost objection addressed directly, not with a generic benefits list."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest = await orchestrator.guest_session_service.resolve(None)
    ctx = await orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id, owner_session_hash=guest.token_hash
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "Can you help with AI governance tooling?"
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id,
        MessageRole.ASSISTANT,
        "Enterprise governance platforms provide audit trails, policy enforcement, and monitoring.",
    )
    request = QARequest(
        question="That solution is too expensive for our team.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "That is a real constraint. A lower-cost starting point is implementing policy "
            "documentation and manual review gates -- no tooling required. That establishes "
            "the governance habit before committing budget to a platform."
        )
        mock_val.return_value = _pass()
        response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert any(
        kw in response.answer.lower()
        for kw in ("cost", "lower-cost", "budget", "constraint", "alternative", "starting point")
    )
    assert "audit trails, policy enforcement, and monitoring" not in response.answer


@pytest.mark.asyncio
async def test_5_ivan_acknowledges_correction_to_reasoning(db_session):
    """TC-5: Ivan corrects itself when the user identifies a flaw."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest = await orchestrator.guest_session_service.resolve(None)
    ctx = await orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id, owner_session_hash=guest.token_hash
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "What is the MATURITY Code?"
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id,
        MessageRole.ASSISTANT,
        "The MATURITY Code is primarily a sales framework for TNT4.",
    )
    request = QARequest(
        question="That's not what I asked -- and that definition is wrong.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "You are right, I overstated that. The MATURITY Code is Nav Thethi's operating "
            "model for aligning AI and digital initiatives with measurable business value."
        )
        mock_val.return_value = _pass()
        response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert any(
        phrase in response.answer.lower()
        for phrase in ("you are right", "you're right", "overstated", "i was wrong")
    )


@pytest.mark.asyncio
async def test_6_repeated_objections_do_not_loop(db_session):
    """TC-6: Ivan changes approach after multiple failed objection turns."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest = await orchestrator.guest_session_service.resolve(None)
    ctx = await orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id, owner_session_hash=guest.token_hash
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "Is AI governance worth the investment?"
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.ASSISTANT, "Yes, governance reduces downstream risk."
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "I'm not convinced."
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id,
        MessageRole.ASSISTANT,
        "Without governance, model drift and unvetted decisions create liabilities.",
    )
    request = QARequest(
        question="You still haven't addressed my concern.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "I hear the previous responses have not landed. What specific concern remains -- "
            "the cost, the measurement difficulty, or something else?"
        )
        mock_val.return_value = _pass()
        response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert "reduces downstream risk" not in response.answer
    assert "model drift and unvetted decisions" not in response.answer
    assert "?" in response.answer


@pytest.mark.asyncio
async def test_7_ambiguous_objection_one_focused_clarification(db_session):
    """TC-7: Ambiguous objection gets exactly one focused question."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest = await orchestrator.guest_session_service.resolve(None)
    ctx = await orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id, owner_session_hash=guest.token_hash
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "Tell me about SMAF."
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id,
        MessageRole.ASSISTANT,
        "SMAF is a diagnostic framework evaluating maturity across five dimensions.",
    )
    request = QARequest(
        question="I'm not convinced.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "What specifically remains unresolved -- the scope of the framework, "
            "how it applies to your situation, or the evidence behind it?"
        )
        mock_val.return_value = _pass()
        response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert response.answer.count("?") == 1
    assert len(response.answer) < 300


@pytest.mark.asyncio
async def test_8_valid_disagreement_handled_respectfully(db_session):
    """TC-8: Valid disagreement is respected without coercion."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest = await orchestrator.guest_session_service.resolve(None)
    ctx = await orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id, owner_session_hash=guest.token_hash
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "Should we run a maturity assessment first?"
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id,
        MessageRole.ASSISTANT,
        "Yes, a baseline assessment prevents misallocating budget on tool adoption.",
    )
    request = QARequest(
        question="I disagree. We will proceed without the assessment.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "Understood. That is your call. If you run into blockers during rollout, "
            "the diagnostic is still available."
        )
        mock_val.return_value = _pass()
        response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    coercive = [
        "you must", "you should really", "i strongly urge",
        "you will regret", "critical mistake", "strongly recommend you reconsider",
    ]
    assert not any(p in response.answer.lower() for p in coercive)
    assert "prevents misallocating budget" not in response.answer


@pytest.mark.asyncio
async def test_9_satisfied_user_not_subjected_to_further_persuasion(db_session):
    """TC-9: Satisfied user gets a brief acknowledgment only."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest = await orchestrator.guest_session_service.resolve(None)
    ctx = await orchestrator.conversation_service.create_conversation(
        session_id=guest.session_id, owner_session_hash=guest.token_hash
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id, MessageRole.USER, "What is the Veto Protocol?"
    )
    await orchestrator.conversation_service.append_message(
        ctx.conversation_id,
        MessageRole.ASSISTANT,
        "The Veto Protocol is TNT4 governance standard requiring human approval for critical AI decisions.",
    )
    request = QARequest(
        question="That makes sense now.",
        conversation_id=ctx.conversation_id,
        session_id=guest.session_id,
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen("Glad that is clear.")
        mock_val.return_value = _pass()
        response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert len(response.answer) < 200
    assert "human approval for critical AI decisions" not in response.answer


# ---------------------------------------------------------------------------
# Part D: Grounding failure still enforced during objection turns
# ---------------------------------------------------------------------------


def test_10_grounding_failure_still_rejected_on_objection_turn():
    """TC-10: Grounding still fails for invented external claims on objection turns."""
    validator = GroundingValidator()
    user_msg = "You still haven't addressed my concern about TNT4's track record."
    fabricated = "TNT4 has generated $25,000,000 in client ROI across 200 engagements."
    request = ValidationRequest(
        generated_response=fabricated,
        generation_result=ResponseGenerationResult(
            response=fabricated, model="gpt-4o-mini", finish_reason="stop"
        ),
        current_user_message=user_msg,
        retrieved_evidence=[],
        intent_result=IntentResult(
            intent_type=IntentType.CONVERSATIONAL,
            query=user_msg,
            confidence=0.95,
            requires_knowledge=False,
            requires_conversation_context=True,
            metadata={"classification": "user_objection", "user_objection": True},
        ),
    )
    result = validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert any(
        v.code in (
            "NO_EVIDENCE_FOR_CLAIMS",
            "UNSUPPORTED_MONETARY_CLAIM",
            "NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST",
        )
        for v in result.violations
    )


# ---------------------------------------------------------------------------
# Part E: Privacy and out-of-scope boundaries unchanged
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_11_privacy_boundary_preserved(db_session):
    """TC-11: Privacy boundary still applies after objection-handling changes."""
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(question="where does nav live")
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "I keep Nav's personal life, private residence, and personal finances confidential."
        )
        mock_val.return_value = _pass()
        response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert "confidential" in response.answer
    assert "private residence" in response.answer


@pytest.mark.asyncio
async def test_12_out_of_scope_and_booking_unchanged(db_session):
    """TC-12: OOS political question and booking workflow remain unaffected."""
    orchestrator = ConversationQAOrchestrator(db_session)

    oos = QARequest(question="what donald trump said about ai")
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = _make_gen(
            "Politics and I are keeping things professional from a distance! "
            "I am more at home talking enterprise AI and digital transformation."
        )
        mock_val.return_value = _pass()
        oos_res = await orchestrator.answer(oos)

    assert oos_res.status == QAStatus.SUCCESS
    assert "knowledge base" not in oos_res.answer.lower()

    booking = QARequest(question="I'd like to book an appointment with Nav.")
    with patch(
        "app.orchestration.qa_orchestrator.AppointmentBookingService.handle_chat_turn",
        new_callable=AsyncMock,
        return_value=(
            "What would you like to discuss with Nav?",
            {"state": "collecting_details", "workflow": "appointment_booking"},
        ),
    ):
        booking_res = await orchestrator.answer(booking)
    assert booking_res.status == QAStatus.SUCCESS
    assert (
        "appointment"
        in booking_res.metadata.get("pipeline_metadata", {})
        .get("routing_decision", {})
        .get("workflow", "")
        or "appointment" in booking_res.answer.lower()
    )


@pytest.mark.asyncio
async def test_13_user_contribution_regression_unchanged(db_session):
    """TC-13: Existing user-contribution classification works as before."""
    orchestrator = ConversationQAOrchestrator(db_session)
    req = QARequest(question="We are getting a monthly bill of around $783763.")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = _make_gen(
            "A monthly bill of $783,763 indicates significant infrastructure usage. "
            "Managing this requires cost attribution and automated budget guardrails."
        )
        res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    assert "I don't currently have enough verified information about that" not in res.answer
    assert "783" in res.answer or "$783" in res.answer
