"""Tests for Assessment Metrics, Progressive Qualification (Scenario 13), and Context Preservation (Scenario 14)."""

import uuid
from unittest.mock import AsyncMock, patch
import pytest

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalResult, RetrievedEvidence
from app.retrieval.youtube_service import YouTubePodcastService


@pytest.fixture
def mock_session():
    session = AsyncMock()
    session.execute = AsyncMock()
    return session


@pytest.fixture
def mock_embedding_service():
    service = AsyncMock()
    service.embed_text = AsyncMock(return_value=[0.1] * 1536)
    return service


# ==============================================================================
# Test 1: Assessment Metrics Accuracy
# ==============================================================================

@pytest.mark.asyncio
async def test_assessment_metrics_retrieval_and_prompt_accuracy(mock_session, mock_embedding_service):
    """Verify that assessment metrics queries return all 3 metrics with accurate governance definitions."""
    yt_service = AsyncMock(spec=YouTubePodcastService)
    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=yt_service)

    queries = [
        "Explain the assessment metrics and report structure",
        "What are the assessment metrics?",
        "What metrics does the report contain?",
        "How is the assessment scoring system structured?"
    ]

    for q in queries:
        evidence = await retriever._lookup_assessment(q)
        assert evidence is not None, f"Failed for query: {q}"
        content = evidence.content

        # 1. Overall Strategic Maturity Score (0-100) across 5 stages
        assert "Overall Strategic Maturity Score (0–100)" in content
        assert "Awareness" in content
        assert "Transformation" in content

        # 2. Pillar-Wise Scores (1-5 scale) across all 5 pillars
        assert "Pillar-Wise Scores (1–5 scale)" in content
        assert "Technology & Infrastructure (1–5)" in content
        assert "Leadership & Strategy (1–5)" in content

        # 3. Veto Readiness Score: governance metric for AI oversight, HITL/HOTL, delegation boundaries
        assert "Veto Readiness Score" in content
        assert "HITL (Human-in-the-Loop)" in content
        assert "HOTL (Human-on-the-Loop)" in content
        assert "human ownership" in content
        assert "veto protocols" in content

        # Caveat: designed metric, check active veto_protocol, no invented formulas
        assert "designed governance metric" in content
        assert "formulas" in content.lower()


def test_prompt_builder_assessment_metrics_directive():
    """Verify ResponsePromptBuilder injects accurate metrics guidance without formula disclosure."""
    builder = ResponsePromptBuilder(PromptLoader().load())
    request = ResponseGenerationRequest(
        current_user_message="Explain the assessment metrics and report structure"
    )
    messages = builder.build(request)
    prompt_text = "\n".join(m.content for m in messages)

    assert "Overall Strategic Maturity Score (0–100)" in prompt_text
    assert "Pillar-Wise Scores (1–5 scale)" in prompt_text
    assert "Veto Readiness Score" in prompt_text
    assert "HITL" in prompt_text
    assert "HOTL" in prompt_text
    assert "veto_protocol" in prompt_text
    assert "Proprietary mathematical formulas" in prompt_text


# ==============================================================================
# Test 2: Progressive Qualification (Multi-Turn Scenario 13)
# ==============================================================================

@pytest.mark.asyncio
async def test_scenario_13_progressive_qualification_multiturn(db_session):
    """
    Scenario 13: As user repeatedly engages with the same organizational challenge,
    Ivan recognizes increasing intent, promotes to ENGAGED_QUALIFICATION,
    and guides them toward the relevant conversion without hard-selling.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    conv_metadata = {}

    # Turn 1: User shares an organizational problem
    t1_q = "Our AI implementations are causing team friction and misalignment."
    _, _, is_org1 = orchestrator._evaluate_org_context(t1_q, None, conv_metadata)
    assert is_org1 is True
    assert conv_metadata["original_problem_statement"] == t1_q
    assert conv_metadata["warm_lead_active"] is True
    assert conv_metadata["topic_engagement_count"] == 1
    assert conv_metadata["user_intent_stage"] == "EXPLORATION"

    # Turn 2: User asks a follow-up exploring the alignment gap
    t2_q = "How do organizations usually resolve this alignment gap?"
    _, _, is_org2 = orchestrator._evaluate_org_context(t2_q, None, conv_metadata)
    assert is_org2 is True
    assert conv_metadata["original_problem_statement"] == t1_q
    assert conv_metadata["topic_engagement_count"] == 2
    assert conv_metadata["user_intent_stage"] == "ENGAGED_QUALIFICATION"

    # Turn 3: User provides additional context about leadership vs managers
    t3_q = "Leadership is pushing tools, but middle managers don't know who has the final say."
    _, _, is_org3 = orchestrator._evaluate_org_context(t3_q, None, conv_metadata)
    assert is_org3 is True
    assert conv_metadata["topic_engagement_count"] == 3
    assert conv_metadata["user_intent_stage"] == "ENGAGED_QUALIFICATION"

    # Verify PromptBuilder injects the PROGRESSIVE QUALIFICATION DIRECTIVE
    builder = ResponsePromptBuilder(PromptLoader().load())
    gen_req = ResponseGenerationRequest(
        current_user_message=t3_q,
        conversation_context=ConversationContext(
            conversation_id="conv-qual-1",
            session_id="sess-qual-1",
            metadata=conv_metadata
        )
    )
    llm_msgs = builder.build(gen_req)
    user_prompt = llm_msgs[-1].content

    assert "PROGRESSIVE QUALIFICATION DIRECTIVE" in user_prompt
    assert "https://nav.ac/dma7t" in user_prompt
    assert "Strategic Consultation" in user_prompt
    assert "Contact Information Capture" in user_prompt
    assert "STRICT ANTI-PUSHINESS RULES" in user_prompt


# ==============================================================================
# Test 3: Problem Preservation Across 4 Turns (Scenario 14)
# ==============================================================================

@pytest.mark.asyncio
async def test_scenario_14_preserve_original_problem_across_four_turns(db_session):
    """
    Scenario 14: If a user shares a problem (e.g. assess leadership strength) and remains engaged,
    treat them as a warm lead, reinforce that goal across 4 turns without expiring it,
    and connect back to the assessment.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    conv_metadata = {}

    # Turn 1: User states original problem
    turn1 = "We want to assess our leadership strength."
    _, _, is_org1 = orchestrator._evaluate_org_context(turn1, None, conv_metadata)
    assert is_org1 is True
    assert conv_metadata["original_problem_statement"] == turn1
    assert conv_metadata["warm_lead_active"] is True
    assert conv_metadata["problem_turn_counter"] == 1

    # Turn 2: User asks about metrics
    turn2 = "What metrics do you look at?"
    _, _, is_org2 = orchestrator._evaluate_org_context(turn2, None, conv_metadata)
    assert conv_metadata["original_problem_statement"] == turn1
    assert conv_metadata["warm_lead_active"] is True
    assert conv_metadata["problem_turn_counter"] == 2

    # Turn 3: User asks about AI decision impact
    turn3 = "How does AI change executive decisions?"
    _, _, is_org3 = orchestrator._evaluate_org_context(turn3, None, conv_metadata)
    assert conv_metadata["original_problem_statement"] == turn1
    assert conv_metadata["warm_lead_active"] is True
    assert conv_metadata["problem_turn_counter"] == 3

    # Turn 4: User asks where to begin
    turn4 = "Where should we begin?"
    _, _, is_org4 = orchestrator._evaluate_org_context(turn4, None, conv_metadata)
    assert conv_metadata["original_problem_statement"] == turn1
    assert conv_metadata["warm_lead_active"] is True
    assert conv_metadata["problem_turn_counter"] == 4

    # Verify PromptBuilder retains and reinforces the original goal on Turn 4
    builder = ResponsePromptBuilder(PromptLoader().load())
    gen_req = ResponseGenerationRequest(
        current_user_message=turn4,
        conversation_context=ConversationContext(
            conversation_id="conv-pres-1",
            session_id="sess-pres-1",
            metadata=conv_metadata
        )
    )
    llm_msgs = builder.build(gen_req)
    user_prompt = llm_msgs[-1].content

    assert "CONTEXT PRESERVATION DIRECTIVE" in user_prompt
    assert "We want to assess our leadership strength." in user_prompt
    assert "https://nav.ac/dma7t" in user_prompt


# ==============================================================================
# Test 4: Negative & Guardrail Scenarios
# ==============================================================================

@pytest.mark.asyncio
async def test_negative_scenario_unrelated_technical_resets_engagement(db_session):
    """
    Verify that an unrelated technical question resets active topic engagement
    without erasing the stored original_problem_statement.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    conv_metadata = {
        "original_problem_statement": "Our customer service escalations take too long.",
        "warm_lead_active": True,
        "problem_turn_counter": 2,
        "topic_engagement_count": 2,
        "user_intent_stage": "ENGAGED_QUALIFICATION"
    }

    unrelated_q = "How does transformer attention work?"
    _, _, is_org = orchestrator._evaluate_org_context(unrelated_q, None, conv_metadata)

    # Active org problem is False for this turn
    assert is_org is False
    # Active engagement count is reset to 0 and stage to EXPLORATION
    assert conv_metadata["topic_engagement_count"] == 0
    assert conv_metadata["user_intent_stage"] == "EXPLORATION"
    # Original problem statement is preserved and NOT erased
    assert conv_metadata["original_problem_statement"] == "Our customer service escalations take too long."
    assert conv_metadata["warm_lead_active"] is True


@pytest.mark.asyncio
async def test_negative_scenario_topic_change_resets_engagement(db_session):
    """
    Verify that an explicit topic change resets active topic engagement
    without erasing the stored original_problem_statement.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    conv_metadata = {
        "original_problem_statement": "Our company has siloed data.",
        "warm_lead_active": True,
        "problem_turn_counter": 1,
        "topic_engagement_count": 1,
        "user_intent_stage": "EXPLORATION"
    }

    topic_change_q = "Let's talk about something else: tell me about Nav's podcast."
    _, _, is_org = orchestrator._evaluate_org_context(topic_change_q, None, conv_metadata)

    assert is_org is False
    assert conv_metadata["topic_engagement_count"] == 0
    assert conv_metadata["original_problem_statement"] == "Our company has siloed data."


@pytest.mark.asyncio
async def test_negative_scenario_assessment_objection_respected(db_session):
    """
    Verify that an assessment objection is respected:
    Assessment is NOT recommended and link is NOT included.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    conv_metadata = {
        "original_problem_statement": "We are struggling with inconsistent customer experience.",
        "warm_lead_active": True,
        "problem_turn_counter": 2,
        "topic_engagement_count": 2,
        "user_intent_stage": "ENGAGED_QUALIFICATION"
    }

    objection_q = "I don't think an assessment will help us right now."
    _, has_objection, is_org = orchestrator._evaluate_org_context(objection_q, None, conv_metadata)

    assert has_objection is True
    assert conv_metadata["assessment_objection_active"] is True

    # Prompt builder must not include the progressive qualification assessment pitch
    builder = ResponsePromptBuilder(PromptLoader().load())
    gen_req = ResponseGenerationRequest(
        current_user_message=objection_q,
        conversation_context=ConversationContext(
            conversation_id="conv-obj-1",
            session_id="sess-obj-1",
            metadata=conv_metadata
        )
    )
    llm_msgs = builder.build(gen_req)
    prompt_text = "\n".join(m.content for m in llm_msgs)

    assert "USER ASSESSMENT OBJECTION RESPECTED" in prompt_text
    assert "PROGRESSIVE QUALIFICATION DIRECTIVE" not in prompt_text



# ==============================================================================
# Requirement 15: Do Not Change Context Without User Direction
# ==============================================================================

@pytest.mark.asyncio
async def test_scenario_15_keep_subsequent_questions_connected_without_user_direction(db_session):
    """
    Requirement 15:
    Keep subsequent questions connected to the user's original problem
    unless the user explicitly changes direction.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    conv_metadata = {
        "original_problem_statement": "We want to assess our leadership strength.",
        "warm_lead_active": True,
        "problem_turn_counter": 1,
        "topic_engagement_count": 1,
        "user_intent_stage": "EXPLORATION"
    }

    turn2_q = "Where should we begin looking for symptoms?"
    _, _, is_org = orchestrator._evaluate_org_context(turn2_q, None, conv_metadata)

    assert is_org is True
    assert conv_metadata.get("is_explicit_topic_change") is False

    builder = ResponsePromptBuilder(PromptLoader().load())
    gen_req = ResponseGenerationRequest(
        current_user_message=turn2_q,
        conversation_context=ConversationContext(
            conversation_id="conv-15-1",
            session_id="sess-15-1",
            metadata=conv_metadata
        )
    )
    llm_msgs = builder.build(gen_req)
    prompt_text = "\n".join(m.content for m in llm_msgs)

    assert "CONTEXT PRESERVATION DIRECTIVE" in prompt_text
    assert "DO NOT CHANGE CONTEXT WITHOUT USER DIRECTION" in prompt_text
    assert "We want to assess our leadership strength." in prompt_text
    assert "USER-DIRECTED TOPIC CHANGE DIRECTIVE" not in prompt_text


@pytest.mark.asyncio
async def test_scenario_15_user_direction_change_leave_leadership_for_human_ai(db_session):
    """
    Requirement 15:
    When user explicitly changes direction (e.g. 'I want to leave leadership and discuss the human-AI aspect'),
    Ivan follows the user's direction cleanly without dragging leadership into the new topic.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    conv_metadata = {
        "original_problem_statement": "We want to assess our leadership strength.",
        "warm_lead_active": True,
        "problem_turn_counter": 2,
        "topic_engagement_count": 2,
        "user_intent_stage": "ENGAGED_QUALIFICATION"
    }

    change_q = "I want to leave leadership and discuss the human-AI aspect."
    _, _, is_org = orchestrator._evaluate_org_context(change_q, None, conv_metadata)

    assert is_org is False
    assert conv_metadata["is_explicit_topic_change"] is True
    assert conv_metadata["topic_engagement_count"] == 0

    builder = ResponsePromptBuilder(PromptLoader().load())
    gen_req = ResponseGenerationRequest(
        current_user_message=change_q,
        conversation_context=ConversationContext(
            conversation_id="conv-15-2",
            session_id="sess-15-2",
            metadata=conv_metadata
        )
    )
    llm_msgs = builder.build(gen_req)
    prompt_text = "\n".join(m.content for m in llm_msgs)

    assert "USER-DIRECTED TOPIC CHANGE DIRECTIVE" in prompt_text
    assert "Do NOT drag the previous topic into this response" in prompt_text
    assert "focus on human oversight, HITL/HOTL boundaries, and decision authority" in prompt_text
    assert "CONTEXT PRESERVATION & CONTINUITY DIRECTIVE" not in prompt_text


@pytest.mark.asyncio
async def test_scenario_15_user_direction_change_podcast_inquiry(db_session):
    """
    Requirement 15:
    When user asks about Nav's podcast, Ivan follows the topic change cleanly
    without forcing connections back to the original operational problem.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    conv_metadata = {
        "original_problem_statement": "Our customer service escalations take too long.",
        "warm_lead_active": True,
        "problem_turn_counter": 2,
        "topic_engagement_count": 2,
        "user_intent_stage": "ENGAGED_QUALIFICATION"
    }

    podcast_q = "Does Nav do a podcast? What is his recent podcast?"
    _, _, is_org = orchestrator._evaluate_org_context(podcast_q, None, conv_metadata)

    assert is_org is False
    assert conv_metadata["is_explicit_topic_change"] is True

    builder = ResponsePromptBuilder(PromptLoader().load())
    gen_req = ResponseGenerationRequest(
        current_user_message=podcast_q,
        conversation_context=ConversationContext(
            conversation_id="conv-15-3",
            session_id="sess-15-3",
            metadata=conv_metadata
        )
    )
    llm_msgs = builder.build(gen_req)
    prompt_text = "\n".join(m.content for m in llm_msgs)

    assert "USER-DIRECTED TOPIC CHANGE DIRECTIVE" in prompt_text
    assert "CONTEXT PRESERVATION & CONTINUITY DIRECTIVE" not in prompt_text


@pytest.mark.asyncio
async def test_scenario_15_user_direction_change_nav_expertise_inquiry(db_session):
    """
    Requirement 15:
    When user asks about Nav's expertise and background, Ivan addresses it cleanly
    without forcing questions back to the earlier problem statement.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    conv_metadata = {
        "original_problem_statement": "Our company has siloed data.",
        "warm_lead_active": True,
        "problem_turn_counter": 2,
        "topic_engagement_count": 2,
        "user_intent_stage": "ENGAGED_QUALIFICATION"
    }

    expertise_q = "What is Nav's background and expertise?"
    _, _, is_org = orchestrator._evaluate_org_context(expertise_q, None, conv_metadata)

    assert is_org is False
    assert conv_metadata["is_explicit_topic_change"] is True

    builder = ResponsePromptBuilder(PromptLoader().load())
    gen_req = ResponseGenerationRequest(
        current_user_message=expertise_q,
        conversation_context=ConversationContext(
            conversation_id="conv-15-4",
            session_id="sess-15-4",
            metadata=conv_metadata
        )
    )
    llm_msgs = builder.build(gen_req)
    prompt_text = "\n".join(m.content for m in llm_msgs)

    assert "USER-DIRECTED TOPIC CHANGE DIRECTIVE" in prompt_text
    assert "CONTEXT PRESERVATION & CONTINUITY DIRECTIVE" not in prompt_text
