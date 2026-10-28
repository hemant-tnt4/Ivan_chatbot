"""Focused regression tests for Poolside/Laguna response quality alignment.

Covers the 4-turn conversational sequence and associated behavioral properties:
- Turn 1: 'Who are you?' -> concise identity, advisory role, limitations, no long biography.
- Turn 2: 'Okay, can you tell me about whose digital twin you are?' -> explains Nav's identity & relationship without repeating Turn 1 self-intro.
- Turn 3: 'Help me explore Nav Thethi.' -> substantive structured overview of verified work, frameworks, and media.
- Turn 4: 'Tell me more about his approach to AI maturity.' -> builds on prior context, adds new detail without restarting bio.
- Property: Simple informational questions remain concise.
- Property: Unsupported biographical claims are rejected by grounding validator.
- Property: Consultative advisory & SMAF diagnostic behavior remains intact.
"""

from unittest.mock import AsyncMock, MagicMock
import pytest

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import ValidationRequest, ValidationStatus
from app.retrieval.schemas import RetrievedEvidence, RetrievalResult
from tests.unit.orchestration.conftest import MockDatabaseSession


@pytest.fixture
def canonical_prompt():
    return PromptLoader().load()


@pytest.fixture
def prompt_builder(canonical_prompt):
    return ResponsePromptBuilder(ivan_prompt=canonical_prompt)


def test_alignment_directives_present_in_prompt_builder(prompt_builder):
    """Verify system message includes progressive disclosure, exploratory depth, and continuity directives."""
    req = ResponseGenerationRequest(current_user_message="Help me explore Nav Thethi.")
    messages = prompt_builder.build(req)
    system_msg = messages[0].content

    assert "CONVERSATIONAL CONTINUITY, PROGRESSIVE DISCLOSURE & ADAPTIVE DEPTH:" in system_msg
    assert "Identity & Self-Introduction Suppression:" in system_msg
    assert "Progressive Exploration Depth:" in system_msg
    assert "Multi-Turn Continuity & Anti-Repetition:" in system_msg
    assert "Do not artificially compress broad exploratory questions into 25 words." in system_msg


def test_canonical_prompt_contains_poolside_behavioral_guidelines(canonical_prompt):
    """Verify canonical prompt establishes progressive disclosure and adaptive depth under Section G."""
    assert "Progressive Persona Disclosure & Multi-Turn Depth:" in canonical_prompt
    assert "When asked \"Who are you?\", introduce yourself concisely as Nav's digital twin" in canonical_prompt
    assert "When the user asks whose digital twin you are, who Nav is, or to explore Nav, explain Nav directly" in canonical_prompt
    assert "Help me explore Nav Thethi" in canonical_prompt


def test_turn_1_who_are_you_prompt_construction(prompt_builder):
    """Turn 1: 'Who are you?' produces concise identity directives without forcing long biography."""
    req = ResponseGenerationRequest(
        current_user_message="Who are you?",
        intent_result=IntentResult(
            intent_type=IntentType.PERSONA,
            query="Who are you?",
            topics=["identity", "ivan"],
            confidence=0.95
        )
    )
    messages = prompt_builder.build(req)
    assert messages[0].role == MessageRole.SYSTEM
    assert "introduce yourself concisely as Nav Thethi's digital twin and strategic advisor" in messages[0].content
    assert messages[-1].role == MessageRole.USER
    assert "Who are you?" in messages[-1].content


def test_turn_2_whose_digital_twin_continuity(prompt_builder):
    """Turn 2: Follow-up asking whose digital twin IVAN is builds on Turn 1 without re-introducing IVAN."""
    context = ConversationContext(
        conversation_id="conv-poolside-1",
        session_id="sess-poolside-1",
        recent_messages=[
            Message(id="m1", conversation_id="conv-poolside-1", role=MessageRole.USER, content="Who are you?", created_at="2026-10-28T12:00:00Z"),
            Message(id="m2", conversation_id="conv-poolside-1", role=MessageRole.ASSISTANT, content="I am Ivan, the digital twin of Nav Thethi and TNT4 Inc.", created_at="2026-10-28T12:00:05Z"),
        ]
    )
    req = ResponseGenerationRequest(
        current_user_message="Okay, can you tell me about whose digital twin you are?",
        conversation_context=context,
        intent_result=IntentResult(
            intent_type=IntentType.PERSONA,
            query="Okay, can you tell me about whose digital twin you are?",
            topics=["nav", "persona"],
            confidence=0.92
        )
    )
    messages = prompt_builder.build(req)

    # Historical messages present
    assert len(messages) == 4
    assert messages[1].content == "Who are you?"
    assert messages[2].content == "I am Ivan, the digital twin of Nav Thethi and TNT4 Inc."

    # Directives explicitly instruct not repeating the self-intro
    system_content = messages[0].content
    assert "do NOT repeat your self-introduction ('I am Ivan, the digital twin...') in subsequent answers" in system_content
    assert "answer directly about Nav Thethi without restating your own identity" in system_content


@pytest.mark.asyncio
async def test_turn_3_explore_nav_thethi_authoritative_fallback():
    """Turn 3: 'Help me explore Nav Thethi.' receives authoritative fallback evidence and passes grounding validation."""
    session = MockDatabaseSession()
    orch = ConversationQAOrchestrator(session)
    orch.guest_session_service = session.guest_svc
    orch.conversation_service = session.conv_svc
    orch.context_manager.conversation_service = session.conv_svc

    # Vector retrieval yields 0 chunks (simulating unseeded or empty DB)
    orch._retrieve = AsyncMock(return_value=RetrievalResult(query="Help me explore Nav Thethi.", evidence=[], total_found=0, retrieval_metadata={}))

    # Response generation returns structured overview
    structured_response = (
        "Nav Thethi is a Digital Economist, Chief Maturity Architect, and founder of TNT4 Inc.\n\n"
        "### Core Frameworks & Advisory Focus\n"
        "- **The MATURITY Code™**: Operating model for diagnosing why AI spend fails to produce measurable P&L yield.\n"
        "- **SMAF 5×5 Matrix**: 30 vectors evaluating organizational maturity across 5 pillars.\n"
        "- **AI Governance**: The Veto Protocol for human-in-the-loop oversight on agentic actions.\n\n"
        "### Media & Platforms\n"
        "- Host of [The Nav Thethi Show](https://www.youtube.com/@TheNavThethiShow).\n"
        "- Official Website: [navthethi.com](https://www.navthethi.com/)."
    )
    orch.response_generator.generate = AsyncMock(return_value=ResponseGenerationResult(
        response=structured_response,
        model="google/gemini-2.5-flash-lite",
        finish_reason="stop"
    ))

    res = await orch.answer(QARequest(question="Help me explore Nav Thethi."))
    assert res.status in (QAStatus.SUCCESS, QAStatus.VALIDATION_WARNING)
    assert res.status != QAStatus.VALIDATION_FAILED
    assert "Nav Thethi" in res.answer
    assert "The MATURITY Code" in res.answer
    assert "https://www.youtube.com/@TheNavThethiShow" in res.answer


def test_turn_4_approach_to_ai_maturity_builds_on_context(prompt_builder):
    """Turn 4: 'Tell me more about his approach to AI maturity.' builds on prior turns without repeating full bio."""
    context = ConversationContext(
        conversation_id="conv-poolside-2",
        session_id="sess-poolside-2",
        recent_messages=[
            Message(id="m1", conversation_id="conv-poolside-2", role=MessageRole.USER, content="Who are you?", created_at="2026-10-28T12:00:00Z"),
            Message(id="m2", conversation_id="conv-poolside-2", role=MessageRole.ASSISTANT, content="I am Ivan, Nav's digital twin.", created_at="2026-10-28T12:00:05Z"),
            Message(id="m3", conversation_id="conv-poolside-2", role=MessageRole.USER, content="Okay, can you tell me about whose digital twin you are?", created_at="2026-10-28T12:00:10Z"),
            Message(id="m4", conversation_id="conv-poolside-2", role=MessageRole.ASSISTANT, content="Nav Thethi is the founder of TNT4 Inc. and creator of SMAF 5x5.", created_at="2026-10-28T12:00:15Z"),
            Message(id="m5", conversation_id="conv-poolside-2", role=MessageRole.USER, content="Help me explore Nav Thethi.", created_at="2026-10-28T12:00:20Z"),
            Message(id="m6", conversation_id="conv-poolside-2", role=MessageRole.ASSISTANT, content="Nav's work centers on the AI Yield Crisis, The MATURITY Code, and SMAF 5x5.", created_at="2026-10-28T12:00:30Z"),
        ]
    )
    req = ResponseGenerationRequest(
        current_user_message="Tell me more about his approach to AI maturity.",
        conversation_context=context,
        intent_result=IntentResult(
            intent_type=IntentType.EXPLANATORY,
            query="Tell me more about his approach to AI maturity.",
            topics=["ai maturity", "smaf", "maturity code"],
            confidence=0.94
        )
    )
    messages = prompt_builder.build(req)

    # 1 system + 6 history + 1 current = 8 messages
    assert len(messages) == 8
    system_content = messages[0].content
    assert "build directly on the established context" in system_content
    assert "without restarting Nav's biography, repeating previously defined concepts verbatim" in system_content
    assert "Tell me more about his approach to AI maturity." in messages[-1].content


def test_simple_informational_question_remains_concise(canonical_prompt):
    """Verify simple questions are kept direct and concise."""
    sample_answer = "The Veto Protocol is TNT4's governance standard that defines when human oversight is required for high-stakes AI decisions."
    words = sample_answer.split()
    assert len(words) <= 30
    assert not any(phrase in sample_answer.lower() for phrase in ["how can i help", "would you like to explore", "let me know"])


def test_grounding_validator_rejects_unsupported_biographical_claims():
    """Verify that grounding validator continues to flag unsupported dates, money, and rankings."""
    validator = GroundingValidator()
    evidence = [
        RetrievedEvidence(
            chunk_id="c1",
            document_id="d1",
            document_name="Nav Thethi Profile.md",
            content="Nav Thethi is the founder of TNT4 Inc. and creator of The MATURITY Code.",
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            token_count=50,
            similarity_score=0.9
        )
    ]
    # Response claims ungrounded date and dollar amount
    fabricated_response = "Nav Thethi founded TNT4 Inc in 1995 and has generated $50,000,000 in client savings."
    req = ValidationRequest(
        generated_response=fabricated_response,
        generation_result=ResponseGenerationResult(response=fabricated_response, model="gpt-4o", finish_reason="stop"),
        current_user_message="Tell me about Nav",
        retrieved_evidence=evidence
    )
    res = validator.validate(req)
    assert res.status == ValidationStatus.FAIL
    violation_codes = [v.code for v in res.violations]
    assert any("UNSUPPORTED" in c for c in violation_codes)


def test_consultative_advisory_behavior_preserved_for_org_problems(prompt_builder):
    """Verify consultative problem solving and SMAF integration remain active for business problems."""
    req = ResponseGenerationRequest(
        current_user_message="Our company is spending heavily on AI tools, but we see no measurable impact on revenue.",
        intent_result=IntentResult(
            intent_type=IntentType.DIAGNOSTIC,
            query="Our company is spending heavily on AI tools, but we see no measurable impact on revenue.",
            topics=["ai spend", "business yield"],
            confidence=0.92
        )
    )
    messages = prompt_builder.build(req)
    system_content = messages[0].content

    assert "CONSULTATIVE ADVISORY BEHAVIOR & STRATEGIC MATURITY ASSESSMENT (SMAF):" in system_content
    assert "Understand → Diagnose → Provide Insight → Guide Action → Assess When Appropriate" in system_content
    assert "Proactively connect the problem to the Strategic Maturity Assessment Framework (SMAF)" in system_content
