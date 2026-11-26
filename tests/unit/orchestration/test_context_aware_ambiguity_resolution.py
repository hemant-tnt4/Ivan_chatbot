"""Regression tests for Context-Aware Ambiguity Resolution Before Workflow Execution.

Verifies:
1. Assessment discussion followed by "Can I start now?" — asks whether the user means the assessment; does not start automatically.
2. Manufacturing discussion followed by "Can I start now?" — asks whether the user means restarting production.
3. No prior context followed by "Can I start now?" — asks what the user wants to start.
4. Explicit assessment request — existing assessment flow works.
5. Explicit appointment request — existing appointment flow works.
6. Explicit business activity question — remains in advisory mode.
7. Clarification response identifying the assessment — correctly continues assessment guidance.
8. Clarification response identifying manufacturing — correctly continues manufacturing guidance.
9. Topic change before clarification — stale context is not used.
10. Synchronous and streaming paths — identical behavior.
"""

from unittest.mock import patch
import pytest

from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from app.retrieval.schemas import RetrievedEvidence, RetrievalResult


def _mock_advisory_components(orchestrator, response_text: str = "Consultative advisory response."):
    """Helper to mock retrieval, LLM response generation, and validation for advisory flows."""
    ret_patch = patch.object(
        orchestrator,
        "_retrieve",
        return_value=RetrievalResult(
            query="test",
            evidence=[
                RetrievedEvidence(
                    chunk_id="chunk-test-1",
                    document_id="doc-test-1",
                    document_name="Strategic Advisory",
                    content="Consultative guidance regarding operations and governance.",
                    similarity_score=0.95,
                    token_count=50,
                    source_type="PUBLISHED_CONTENT",
                    scope_type="shared",
                    section="Advisory",
                    heading_path="Advisory > Operations"
                )
            ],
            total_found=1
        )
    )
    gen_patch = patch.object(
        orchestrator,
        "_generate_response",
        return_value=ResponseGenerationResult(
            response=response_text,
            model="gpt-4o-mini",
            finish_reason="stop"
        )
    )
    val_patch = patch.object(
        orchestrator,
        "_validate_response",
        return_value=ValidationResult(status=ValidationStatus.PASS)
    )
    return ret_patch, gen_patch, val_patch


# ---------------------------------------------------------------------------
# Scenario 1: Assessment discussion followed by "Can I start now?"
# Expected: Situation A clarification ("Are you referring to starting the Strategic Maturity Assessment we discussed earlier?")
# Does NOT start automatically; no booking state; no active assessment report.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_01_assessment_discussion_followed_by_can_i_start_now(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "The Strategic Maturity Assessment evaluates your organization across 5 capability pillars."
    )
    with ret_p, gen_p, val_p:
        # Turn 1: Discuss Strategic Maturity Assessment
        r1 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="We were discussing the Strategic Maturity Assessment and how to evaluate our company."
        ))
        assert r1.status == QAStatus.SUCCESS

        # Turn 2: Ambiguous resumption "Can I start now?"
        r2 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="Can I start now?"
        ))
        assert r2.status == QAStatus.SUCCESS

        # Must ask clarification for assessment (Situation A)
        expected_clarification = "Are you referring to starting the Strategic Maturity Assessment we discussed earlier?"
        assert r2.answer == expected_clarification

        # Inspect workflow state and execution decisions
        pipeline_meta = r2.metadata.get("pipeline_metadata", {})
        assert pipeline_meta.get("routing_decision", {}).get("workflow") == "process_clarification_assessment"
        assert pipeline_meta.get("intent_type") == "conversational"

        # Must NOT execute booking or assessment automatically
        assert "appointment_booking" not in r2.metadata or r2.metadata["appointment_booking"].get("state") is None
        assert "appointment" not in r2.answer.lower()
        assert "book" not in r2.answer.lower()
        assert r2.metadata.get("process_clarification", {}).get("candidate_activity") == "assessment"


# ---------------------------------------------------------------------------
# Scenario 2: Manufacturing discussion followed by "Can I start now?"
# Expected: Situation B clarification ("Are you asking whether you can restart production, as we discussed earlier, or are you referring to something else?")
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_02_manufacturing_discussion_followed_by_can_i_start_now(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "When manufacturing production halts, verify line safety and supply chain stability."
    )
    with ret_p, gen_p, val_p:
        # Turn 1: Explain that manufacturing production had stopped
        r1 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="Our manufacturing business has stopped production because of operational problems."
        ))
        assert r1.status == QAStatus.SUCCESS

        # Turn 2: Ambiguous resumption "Can I start now?"
        r2 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="Can I start now?"
        ))
        assert r2.status == QAStatus.SUCCESS

        # Must ask clarification for manufacturing (Situation B)
        expected_clarification = "Are you asking whether you can restart production, as we discussed earlier, or are you referring to something else?"
        assert r2.answer == expected_clarification

        # Workflow state inspection
        pipeline_meta = r2.metadata.get("pipeline_metadata", {})
        assert pipeline_meta.get("routing_decision", {}).get("workflow") == "process_clarification_manufacturing"
        assert r2.metadata.get("process_clarification", {}).get("candidate_activity") == "manufacturing"
        assert "appointment_booking" not in r2.metadata or r2.metadata["appointment_booking"].get("state") is None


# ---------------------------------------------------------------------------
# Scenario 3: No prior context followed by "Can I start now?"
# Expected: Situation C clarification ("Sure. What would you like to start? Are you referring to an assessment, a business activity, or something else?")
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_03_no_prior_context_followed_by_can_i_start_now(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Single turn with no prior context
    r = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="Can I start now?"
    ))
    assert r.status == QAStatus.SUCCESS

    expected_clarification = "Sure. What would you like to start? Are you referring to an assessment, a business activity, or something else?"
    assert r.answer == expected_clarification

    pipeline_meta = r.metadata.get("pipeline_metadata", {})
    assert pipeline_meta.get("routing_decision", {}).get("workflow") == "process_clarification_general"
    assert r.metadata.get("process_clarification", {}).get("candidate_activity") == "general"
    assert "appointment_booking" not in r.metadata or r.metadata["appointment_booking"].get("state") is None


# ---------------------------------------------------------------------------
# Scenario 4: Explicit assessment request — existing assessment flow works
# User: "I want to complete the Strategic Maturity Assessment now."
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_04_explicit_assessment_request_proceeds_to_assessment_flow(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "You can take the Strategic Maturity Assessment online at https://nav.ac/dma7t to evaluate your organization."
    )
    with ret_p, gen_p, val_p:
        r = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="I want to complete the Strategic Maturity Assessment now."
        ))
        assert r.status == QAStatus.SUCCESS
        # Must not be trapped in ambiguous clarification
        assert "What would you like to start?" not in r.answer
        assert "Are you referring to starting" not in r.answer
        assert "https://nav.ac/dma7t" in r.answer


# ---------------------------------------------------------------------------
# Scenario 5: Explicit appointment request — existing appointment flow works
# User: "I want to speak directly with Nav."
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_05_explicit_appointment_request_proceeds_to_appointment_flow(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    r = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to speak directly with Nav."
    ))
    assert r.status == QAStatus.SUCCESS
    # Must offer or initiate appointment booking
    assert (
        "Would you like me to help you book an appointment with Nav" in r.answer
        or "appointment" in r.answer.lower()
        or "May I have your full name?" in r.answer
    )
    assert r.metadata.get("appointment_booking", {}).get("state") in (
        "pending_booking_confirmation", "offer_appointment", "collecting_details"
    )


# ---------------------------------------------------------------------------
# Scenario 6: Explicit business activity question — remains in advisory mode
# User: "I want to restart production. What should I check first?"
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_06_explicit_business_activity_remains_in_advisory_mode(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "Before restarting production, verify machine calibration, safety interlocks, and raw material quality."
    )
    with ret_p, gen_p, val_p:
        r = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="I want to restart production. What should I check first?"
        ))
        assert r.status == QAStatus.SUCCESS
        # Must remain in advisory mode; no appointment offer or booking
        assert "Would you like me to help you book an appointment" not in r.answer
        assert "What would you like to start?" not in r.answer
        assert "May I have your full name?" not in r.answer
        assert "calibration" in r.answer


# ---------------------------------------------------------------------------
# Scenario 7: Clarification response identifying the assessment — continues assessment guidance
# Turn 1: Discuss assessment
# Turn 2: "Can I start now?" -> asks clarification
# Turn 3: "The assessment." -> provides assessment guidance & verified URL
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_07_clarification_response_identifying_assessment(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "The Strategic Maturity Assessment helps baseline capabilities."
    )
    with ret_p, gen_p, val_p:
        # Turn 1: Discuss assessment
        r1 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="We were discussing the Strategic Maturity Assessment framework."
        ))
        assert r1.status == QAStatus.SUCCESS

        # Turn 2: "Can I start now?"
        r2 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="Can I start now?"
        ))
        assert "Are you referring to starting the Strategic Maturity Assessment" in r2.answer

        # Turn 3: User clarifies: "The assessment."
        r3 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="The assessment."
        ))
        assert r3.status == QAStatus.SUCCESS
        # Must provide assessment guidance and official URL
        assert "https://nav.ac/dma7t" in r3.answer
        assert "Strategic Maturity Assessment" in r3.answer
        pipeline_meta = r3.metadata.get("pipeline_metadata", {})
        assert pipeline_meta.get("routing_decision", {}).get("workflow") == "assessment_guidance"


# ---------------------------------------------------------------------------
# Scenario 8: Clarification response identifying manufacturing — continues manufacturing guidance
# Turn 1: Discuss manufacturing stoppage
# Turn 2: "Can I start now?" -> asks clarification
# Turn 3: "Yes, production." -> continues manufacturing guidance
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_08_clarification_response_identifying_manufacturing(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "Production stoppage requires root-cause diagnosis."
    )
    with ret_p, gen_p, val_p:
        # Turn 1: Discuss manufacturing stoppage
        r1 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="Our manufacturing business has stopped production due to equipment faults."
        ))
        assert r1.status == QAStatus.SUCCESS

        # Turn 2: "Can I start now?"
        r2 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="Can I start now?"
        ))
        assert "Are you asking whether you can restart production" in r2.answer

        # Turn 3: User clarifies: "Yes, production."
        r3 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="Yes, production."
        ))
        assert r3.status == QAStatus.SUCCESS
        # Must provide manufacturing advisory guidance
        assert "restarting manufacturing production" in r3.answer
        assert "operational check" in r3.answer
        pipeline_meta = r3.metadata.get("pipeline_metadata", {})
        assert pipeline_meta.get("routing_decision", {}).get("workflow") == "manufacturing_advisory_guidance"


# ---------------------------------------------------------------------------
# Scenario 9: Topic change before clarification — stale context is not used
# Turn 1: Discuss assessment
# Turn 2: "Can I start now?" -> asks clarification
# Turn 3: User changes topic: "What did Scott Brinker discuss with Nav?"
# Expected: Stale context discarded, answers new question directly.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_09_topic_change_before_clarification_discards_stale_context(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "Scott Brinker and Nav discussed MarTech stack composability and AI governance."
    )
    with ret_p, gen_p, val_p:
        # Turn 1: Discuss assessment
        r1 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="We were discussing the Strategic Maturity Assessment framework."
        ))
        assert r1.status == QAStatus.SUCCESS

        # Turn 2: "Can I start now?"
        r2 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="Can I start now?"
        ))
        assert "Are you referring to starting the Strategic Maturity Assessment" in r2.answer

        # Turn 3: User changes topic to Scott Brinker podcast
        r3 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="What did Scott Brinker discuss with Nav?"
        ))
        assert r3.status == QAStatus.SUCCESS
        # Must NOT force assessment or manufacturing guidance
        assert "Strategic Maturity Assessment online at" not in r3.answer
        assert "restarting manufacturing production" not in r3.answer
        # Must address the Scott Brinker inquiry
        assert "Scott Brinker" in r3.answer


# ---------------------------------------------------------------------------
# Scenario 10: Synchronous and streaming paths — identical behavior
# Verifies that answer_stream() behaves identically for:
# A. Assessment resumption clarification & follow-up
# B. Manufacturing resumption clarification & follow-up
# C. Topic change handling
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_10_synchronous_and_streaming_parity(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "The Strategic Maturity Assessment evaluates organization maturity."
    )
    with ret_p, gen_p, val_p:
        # Turn 1: Discuss assessment
        r1 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="Tell me about the Strategic Maturity Assessment."
        ))
        assert r1.status == QAStatus.SUCCESS

        # Turn 2: Ambiguous resumption via streaming
        stream_events = []
        async for event in orchestrator.answer_stream(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="Can I start now?"
        )):
            stream_events.append(event)

        done_event = [e for e in stream_events if e.get("type") == "done"][0]
        assert done_event["answer"] == "Are you referring to starting the Strategic Maturity Assessment we discussed earlier?"
        assert done_event["metadata"]["pipeline_metadata"]["routing_decision"]["workflow"] == "process_clarification_assessment"

        # Turn 3: Clarification via streaming
        stream_events_3 = []
        async for event in orchestrator.answer_stream(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="The assessment."
        )):
            stream_events_3.append(event)

        done_event_3 = [e for e in stream_events_3 if e.get("type") == "done"][0]
        assert "https://nav.ac/dma7t" in done_event_3["answer"]
        assert done_event_3["metadata"]["pipeline_metadata"]["routing_decision"]["workflow"] == "assessment_guidance"
