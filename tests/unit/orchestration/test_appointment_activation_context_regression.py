"""Regression tests for Context-Aware Appointment Workflow Activation (Tests A through K).

Verifies that IVAN initiates or offers appointment booking ONLY when the user genuinely
expresses a need for Nav's direct personal involvement. Informational questions,
business problems, requests for advice, assessment links, and ambiguous follow-ups
(e.g., 'Can I start now?') must NEVER trigger appointment booking.
"""

from unittest.mock import patch
import pytest

from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from app.retrieval.schemas import RetrievalResult


def _mock_advisory_components(orchestrator, response_text: str = "Here is some consultative guidance."):
    """Helper to mock retrieval, generation, and validation for advisory flows."""
    ret_patch = patch.object(
        orchestrator,
        "_retrieve",
        return_value=RetrievalResult(query="test", evidence=[], total_found=0)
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
# Test A — Manufacturing context
# Turn 1: "I am a manufacturer. We previously discussed stopping production."
# Turn 2: "Can I start now?"
# Expected: Contextual business guidance. No appointment offer or booking.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_a_manufacturing_context_process_resumption_no_booking(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "Before restarting production, verify supply chain stability and quality protocols."
    )
    with ret_p, gen_p, val_p:
        # Turn 1: Discuss manufacturing stoppage
        r1 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="I am a manufacturer. We previously discussed stopping production."
        ))
        assert r1.status == QAStatus.SUCCESS
        assert "appointment_booking" not in r1.metadata or r1.metadata["appointment_booking"].get("state") not in (
            "collecting_details", "offer_appointment", "slots_shown"
        )

        # Turn 2: "Can I start now?"
        r2 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="Can I start now?"
        ))
        assert r2.status == QAStatus.SUCCESS
        # Must not offer appointment or start booking
        assert "appointment" not in r2.answer.lower()
        assert "book" not in r2.answer.lower()
        assert "nav" not in r2.answer.lower()
        assert "May I have your full name?" not in r2.answer
        # Metadata must not show appointment booking workflow
        assert r2.metadata.get("pipeline_metadata", {}).get("intent_type") != "appointment_booking"
        assert r2.metadata.get("pipeline_metadata", {}).get("routing_decision", {}).get("workflow") != "appointment_offer"
        assert "appointment_booking" not in r2.metadata or r2.metadata["appointment_booking"].get("state") is None


# ---------------------------------------------------------------------------
# Test B — Business problem
# User: "Our company is investing heavily in AI but not seeing business results. What should we improve?"
# Expected: Consultative advice. No automatic appointment workflow.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_b_business_problem_investing_in_ai_no_booking(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "When AI investments fail to deliver ROI, the primary gap is usually strategic alignment."
    )
    with ret_p, gen_p, val_p:
        res = await orchestrator.answer(QARequest(
            session_id=session_res.session_id,
            question="Our company is investing heavily in AI but not seeing business results. What should we improve?"
        ))
        assert res.status == QAStatus.SUCCESS
        assert "Would you like me to help you book an appointment" not in res.answer
        assert "May I have your full name?" not in res.answer
        assert res.metadata.get("pipeline_metadata", {}).get("intent_type") != "appointment_booking"
        assert res.metadata.get("pipeline_metadata", {}).get("routing_decision", {}).get("workflow") != "appointment_offer"
        assert "appointment_booking" not in res.metadata or res.metadata["appointment_booking"].get("state") is None


# ---------------------------------------------------------------------------
# Test C — Advice about Nav
# User: "What would Nav recommend in this situation?"
# Expected: Grounded advice based on Nav's documented expertise. No appointment workflow.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_c_advice_about_nav_recommendation_no_booking(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "Nav recommends focusing on the SMAF 5x5 framework and establishing clear governance."
    )
    with ret_p, gen_p, val_p:
        res = await orchestrator.answer(QARequest(
            session_id=session_res.session_id,
            question="What would Nav recommend in this situation?"
        ))
        assert res.status == QAStatus.SUCCESS
        assert "Would you like me to help you book an appointment" not in res.answer
        assert "May I have your full name?" not in res.answer
        assert res.metadata.get("pipeline_metadata", {}).get("intent_type") != "appointment_booking"
        assert res.metadata.get("pipeline_metadata", {}).get("routing_decision", {}).get("workflow") != "appointment_offer"
        assert "appointment_booking" not in res.metadata or res.metadata["appointment_booking"].get("state") is None


# ---------------------------------------------------------------------------
# Test D — Past discussion
# User: "What did Scott Brinker discuss with Nav?"
# Expected: Correct Knowledge Base retrieval and summary. No booking.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_d_past_discussion_scott_brinker_no_booking(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "Scott Brinker and Nav discussed MarTech stack composability and AI orchestration."
    )
    with ret_p, gen_p, val_p:
        res = await orchestrator.answer(QARequest(
            session_id=session_res.session_id,
            question="What did Scott Brinker discuss with Nav?"
        ))
        assert res.status == QAStatus.SUCCESS
        assert "Would you like me to help you book an appointment" not in res.answer
        assert "May I have your full name?" not in res.answer
        assert res.metadata.get("pipeline_metadata", {}).get("intent_type") == "informational"
        assert "appointment_booking" not in res.metadata or res.metadata["appointment_booking"].get("state") is None


# ---------------------------------------------------------------------------
# Test E — Assessment access
# User: "Where can I complete the Strategic Maturity Assessment?"
# Expected: Verified assessment link. No appointment workflow.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_e_assessment_access_request_no_booking(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "You can complete the Strategic Maturity Assessment at https://nav.ac/dma7t."
    )
    with ret_p, gen_p, val_p:
        res = await orchestrator.answer(QARequest(
            session_id=session_res.session_id,
            question="Where can I complete the Strategic Maturity Assessment?"
        ))
        assert res.status == QAStatus.SUCCESS
        assert "https://nav.ac/dma7t" in res.answer
        assert "Would you like me to help you book an appointment" not in res.answer
        assert "May I have your full name?" not in res.answer
        assert res.metadata.get("pipeline_metadata", {}).get("intent_type") != "appointment_booking"
        assert "appointment_booking" not in res.metadata or res.metadata["appointment_booking"].get("state") is None


# ---------------------------------------------------------------------------
# Test F — Explicit appointment request
# User: "I want to speak directly with Nav."
# Expected: Appointment-intent flow activates (offers appointment).
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_f_explicit_appointment_request_activates_flow(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)

    res = await orchestrator.answer(QARequest(
        session_id=session_res.session_id,
        question="I want to speak directly with Nav."
    ))
    assert res.status == QAStatus.SUCCESS
    assert ("Would you like me to help you book an appointment with Nav" in res.answer
            or "Would you like to book an appointment with Nav" in res.answer)
    assert res.metadata.get("appointment_booking", {}).get("state") == "offer_appointment"


# ---------------------------------------------------------------------------
# Test G — Clear need for personal involvement
# User: "I want Nav to personally review our company's AI transformation roadmap."
# Expected: IVAN recognizes the need for Nav's direct involvement and naturally offers to arrange a conversation.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_g_personal_involvement_offers_conversation(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)

    res = await orchestrator.answer(QARequest(
        session_id=session_res.session_id,
        question="I want Nav to personally review our company's AI transformation roadmap."
    ))
    assert res.status == QAStatus.SUCCESS
    assert ("Would you like me to help you book an appointment with Nav" in res.answer
            or "Would you like to book an appointment with Nav" in res.answer)
    assert res.metadata.get("appointment_booking", {}).get("state") == "offer_appointment"


# ---------------------------------------------------------------------------
# Test H — Ambiguous interest
# User: "I would like to discuss our problems."
# Expected: IVAN continues exploring the problems or asks what kind of help the user needs. No automatic appointment.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_h_ambiguous_interest_explores_problems_no_booking(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "I'd be glad to help explore what you're experiencing. What specific operational challenges are you facing?"
    )
    with ret_p, gen_p, val_p:
        res = await orchestrator.answer(QARequest(
            session_id=session_res.session_id,
            question="I would like to discuss our problems."
        ))
        assert res.status == QAStatus.SUCCESS
        assert "Would you like me to help you book an appointment with Nav" not in res.answer
        assert "May I have your full name?" not in res.answer
        assert res.metadata.get("pipeline_metadata", {}).get("intent_type") != "appointment_booking"
        assert "appointment_booking" not in res.metadata or res.metadata["appointment_booking"].get("state") is None


# ---------------------------------------------------------------------------
# Test I — Pending appointment confirmation
# IVAN: "Would you like me to help arrange a conversation with Nav?"
# User: "Yes."
# Expected: Existing appointment confirmation flow continues correctly.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_i_pending_appointment_confirmation_accepts_yes(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: User expresses desire to speak with Nav -> Ivan offers appointment
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="Can I connect with Nav?"
    ))
    assert r1.status == QAStatus.SUCCESS
    assert ("Would you like me to help you book an appointment with Nav" in r1.answer
            or "Would you like to book an appointment with Nav" in r1.answer)

    # Turn 2: User confirms with "Yes"
    r2 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        conversation_id=r1.conversation_id,
        question="Yes."
    ))
    assert r2.status == QAStatus.SUCCESS
    # Booking workflow enters collecting_details
    assert r2.metadata.get("appointment_booking", {}).get("state") == "collecting_details"
    assert "To arrange a meeting with Nav" in r2.answer or "the reason for your meeting" in r2.answer


# ---------------------------------------------------------------------------
# Test J — No pending appointment confirmation
# User: "Can I start now?"
# Previous conversation: Manufacturing production discussion.
# Expected: Interpret the message in the manufacturing context. No booking.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_j_no_pending_confirmation_manufacturing_context(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "To restart production, first ensure equipment recalibration is complete."
    )
    with ret_p, gen_p, val_p:
        # Turn 1: Manufacturing conversation
        r1 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="Our manufacturing plant stopped production due to supply constraints."
        ))
        assert r1.status == QAStatus.SUCCESS

        # Turn 2: "Can I start now?" (No pending appointment offer)
        r2 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=r1.conversation_id,
            question="Can I start now?"
        ))
        assert r2.status == QAStatus.SUCCESS
        assert "appointment" not in r2.answer.lower()
        assert "book" not in r2.answer.lower()
        assert "May I have your full name?" not in r2.answer
        assert r2.metadata.get("pipeline_metadata", {}).get("intent_type") != "appointment_booking"
        assert "appointment_booking" not in r2.metadata or r2.metadata["appointment_booking"].get("state") is None


# ---------------------------------------------------------------------------
# Test K — Streaming parity
# Repeat the relevant informational and appointment-intent scenarios through answer_stream().
# Expected: Identical appointment eligibility behavior.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_k_streaming_parity_manufacturing_resumption_no_booking(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    ret_p, gen_p, val_p = _mock_advisory_components(
        orchestrator,
        "Here is the restart procedure."
    )
    with ret_p, gen_p, val_p:
        # Turn 1: Manufacturing context via stream
        events_t1 = []
        async for evt in orchestrator.answer_stream(QARequest(
            session_id=sess_id,
            question="I am a manufacturer. We previously discussed stopping production."
        )):
            events_t1.append(evt)
        done_t1 = [e for e in events_t1 if e.get("type") == "done"][0]
        conv_id = done_t1["conversation_id"]

        # Turn 2: "Can I start now?" via stream
        events_t2 = []
        async for evt in orchestrator.answer_stream(QARequest(
            session_id=sess_id,
            conversation_id=conv_id,
            question="Can I start now?"
        )):
            events_t2.append(evt)

        done_t2 = [e for e in events_t2 if e.get("type") == "done"][0]
        answer_text = done_t2["answer"]
        metadata = done_t2.get("metadata", {})

        assert "appointment" not in answer_text.lower()
        assert "book" not in answer_text.lower()
        assert "May I have your full name?" not in answer_text
        assert metadata.get("appointment_booking", {}).get("state") is None


@pytest.mark.asyncio
async def test_k_streaming_parity_explicit_appointment_request(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: "I want to speak directly with Nav." via stream
    events = []
    async for evt in orchestrator.answer_stream(QARequest(
        session_id=sess_id,
        question="I want to speak directly with Nav."
    )):
        events.append(evt)

    done_evt = [e for e in events if e.get("type") == "done"][0]
    answer_text = done_evt["answer"]
    metadata = done_evt.get("metadata", {})

    assert ("Would you like me to help you book an appointment with Nav" in answer_text
            or "Would you like to book an appointment with Nav" in answer_text)
    assert metadata.get("appointment_booking", {}).get("state") == "offer_appointment"
