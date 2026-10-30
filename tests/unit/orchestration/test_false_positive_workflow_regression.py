"""Regression tests for mixed informational and appointment booking workflows,
intent distinction, and false-positive workflow prevention.

Tests:
- Test 1: Mixed request with available information ("Summarize my last discussion with Nav and schedule a follow-up appointment.")
- Test 2: Mixed request with unavailable information ("Summarize my last private discussion with Nav and schedule a follow-up.")
- Test 3: Mixed request with podcast knowledge ("Summarize what Scott Brinker discussed with Nav and arrange a follow-up appointment.")
- Test 4: Informational request only ("What did Scott Brinker discuss with Nav?")
- Test 5: Booking request only ("Schedule an appointment with Nav.")
- Test 6: Ambiguous request ("I would like to discuss this with Nav.")
- Test 7: Booking follow-up ("Tomorrow at 3 PM.")
- Test 8: Streaming parity across mixed-request scenarios
"""

from unittest.mock import patch
import pytest

from app.booking.schemas import BookingState
from app.intelligence.schemas import IntentResult, IntentType, KnownTopic
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from app.retrieval.schemas import RetrievedEvidence, RetrievalResult


def _mock_evidence(doc_name: str = "The Nav Thethi Show - Episode 16", content: str = "Discussion notes"):
    return RetrievedEvidence(
        chunk_id="chunk_1",
        document_id="doc_1",
        document_name=doc_name,
        content=content,
        section="Key Takeaways",
        heading_path=f"{doc_name} > Key Takeaways",
        source_type="PODCAST",
        scope_type="shared",
        token_count=60,
        similarity_score=0.95
    )


@pytest.mark.asyncio
async def test_1_mixed_request_with_available_information(db_session):
    """Test 1 — Mixed request with available information:
    User: "Summarize my last discussion with Nav and schedule a follow-up appointment."
    Expected:
    - Retrieve and summarize the authorized discussion.
    - Independently initiate appointment booking.
    - Use a clean and relevant booking reason (e.g. verified topic or 'Follow-up discussion with Nav').
    - Do NOT insert the raw summary query into the booking reason.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    evidence = _mock_evidence(
        doc_name="Strategic Advisory Session",
        content="Nav and the client discussed their enterprise AI roadmap and data governance priorities."
    )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="last discussion", evidence=[evidence], total_found=1)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "In our previous discussion, the main points centered on your enterprise AI roadmap, "
                "addressing data governance bottlenecks, and structuring measurable P&L yield metrics."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )

        req = QARequest(
            question="Summarize my last discussion with Nav and schedule a follow-up appointment.",
            session_id=guest_session.session_id
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        # 1. Informational portion is retrieved and summarized
        assert "In our previous discussion" in res.answer
        assert "enterprise AI roadmap" in res.answer

        # 2. Booking is independently initiated
        assert res.metadata.get("appointment_booking") is not None
        booking_meta = res.metadata["appointment_booking"]
        assert booking_meta.get("state") == "collecting_details"

        # 3. Booking reason is clean and isolated — never the raw request
        raw_info_query = "Summarize my last discussion with Nav"
        assert booking_meta.get("issue") != raw_info_query
        assert raw_info_query not in booking_meta.get("issue", "")
        assert booking_meta.get("issue") == "Follow-up discussion with Nav"

        # 4. Response does not leak the raw query into the booking intake intro
        assert f"regarding {raw_info_query}" not in res.answer
        assert "To arrange a follow-up meeting with Nav" in res.answer
        assert "May I have your full name?" in res.answer


@pytest.mark.asyncio
async def test_2_mixed_request_with_unavailable_information(db_session):
    """Test 2 — Mixed request with unavailable information:
    User: "Summarize my last private discussion with Nav and schedule a follow-up."
    Expected:
    - Do not invent or disclose private information.
    - Explain retrieval unavailability accurately.
    - Still initiate the explicitly requested booking.
    - Keep the booking reason separate from the unavailable information request.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="Summarize my last private discussion with Nav and schedule a follow-up.",
        session_id=guest_session.session_id
    )
    res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    # 1. Accurately explains unavailability of private records without guessing
    assert (
        "don't have access to private discussions" in res.answer
        or "couldn't find an accessible record" in res.answer
    )
    assert "don't want to guess" in res.answer

    # 2. Still independently initiates appointment booking
    assert res.metadata.get("appointment_booking") is not None
    booking_meta = res.metadata["appointment_booking"]
    assert booking_meta.get("state") == "collecting_details"

    # 3. Booking reason does not include the raw private summary command
    raw_info_query = "Summarize my last private discussion with Nav"
    assert booking_meta.get("issue") != raw_info_query
    assert raw_info_query not in booking_meta.get("issue", "")
    assert booking_meta.get("issue") == "Follow-up discussion with Nav"

    # 4. Booking intake is clearly presented
    assert "To arrange a follow-up meeting with Nav" in res.answer
    assert "May I have your full name?" in res.answer


@pytest.mark.asyncio
async def test_3_mixed_request_with_podcast_knowledge(db_session):
    """Test 3 — Mixed request with podcast knowledge:
    User: "Summarize what Scott Brinker discussed with Nav and arrange a follow-up appointment."
    Expected:
    - Retrieve the authorized Scott Brinker discussion.
    - Provide a grounded summary.
    - Independently initiate booking.
    - Use a relevant follow-up reason.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    evidence = _mock_evidence(
        doc_name="The Nav Thethi Show - Episode 16",
        content="Scott Brinker and Nav Thethi discussed the MarTech complexity crisis and tool pruning."
    )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="Scott Brinker discussion", evidence=[evidence], total_found=1)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "In their conversation on The Nav Thethi Show, Scott Brinker and Nav discussed why enterprise MarTech "
                "stacks have become unsustainably complex and how organizations must actively prune redundant tooling."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )

        req = QARequest(
            question="Summarize what Scott Brinker discussed with Nav and arrange a follow-up appointment.",
            session_id=guest_session.session_id
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        # 1. Grounded summary is provided
        assert "Scott Brinker" in res.answer
        assert "MarTech" in res.answer

        # 2. Booking workflow is triggered
        assert res.metadata.get("appointment_booking") is not None
        booking_meta = res.metadata["appointment_booking"]

        # 3. Clean, relevant follow-up booking reason
        raw_info_query = "Summarize what Scott Brinker discussed with Nav"
        assert booking_meta.get("issue") != raw_info_query
        assert raw_info_query not in booking_meta.get("issue", "")
        assert "Scott Brinker" in booking_meta.get("issue", "")
        assert booking_meta.get("issue") in ("Scott Brinker discussion", "Follow-up on Scott Brinker discussion")

        # 4. Asks for next required details
        assert "May I have your full name?" in res.answer


@pytest.mark.asyncio
async def test_4_informational_request_only(db_session):
    """Test 4 — Informational request only:
    User: "What did Scott Brinker discuss with Nav?"
    Expected:
    - Retrieve and summarize the discussion.
    - Do not initiate or offer an unnecessary appointment workflow.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    evidence = _mock_evidence(
        doc_name="The Nav Thethi Show - Episode 16",
        content="Scott Brinker and Nav discussed marketing technology architecture."
    )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="Scott Brinker discussion", evidence=[evidence], total_found=1)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="Scott Brinker and Nav discussed the compounding complexity in modern marketing technology stacks.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )

        req = QARequest(
            question="What did Scott Brinker discuss with Nav?",
            session_id=guest_session.session_id
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "Scott Brinker" in res.answer
        # No booking workflow initiated
        assert res.metadata.get("appointment_booking") is None
        assert "May I have your full name?" not in res.answer
        assert "Would you like me to help you book an appointment" not in res.answer


@pytest.mark.asyncio
async def test_5_booking_request_only(db_session):
    """Test 5 — Booking request only:
    User: "Schedule an appointment with Nav."
    Expected:
    - Initiate the existing booking workflow.
    - Collect required information.
    - Preserve existing booking behavior.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="Schedule an appointment with Nav.",
        session_id=guest_session.session_id
    )
    res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    assert res.metadata.get("appointment_booking") is not None
    assert res.metadata["appointment_booking"].get("state") == "collecting_details"
    assert (
        "To arrange a meeting with Nav" in res.answer
        or "May I have your full name?" in res.answer
    )


@pytest.mark.asyncio
async def test_6_ambiguous_request(db_session):
    """Test 6 — Ambiguous request:
    User: "I would like to discuss this with Nav."
    Expected:
    - Ask whether the user wants to arrange an appointment.
    - Do not automatically create a booking.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="I would like to discuss this with Nav.",
        session_id=guest_session.session_id
    )
    res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    # Offers appointment confirmation without auto-booking intake
    assert "Would you like me to help you book an appointment with Nav to discuss this?" in res.answer
    assert "May I have your full name?" not in res.answer
    assert res.metadata.get("appointment_booking") is None or res.metadata.get("appointment_booking", {}).get("state") != "collecting_details"
    assert res.metadata.get("pipeline_metadata", {}).get("routing_decision", {}).get("workflow") == "appointment_offer"


@pytest.mark.asyncio
async def test_7_booking_follow_up(db_session):
    """Test 7 — Booking follow-up:
    User: "Tomorrow at 3 PM."
    Expected:
    - Interpret the response within the active booking context.
    - Do not treat it as a new informational question.
    - Preserve existing date and time validation.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Start booking
    req1 = QARequest(
        question="Schedule an appointment with Nav.",
        session_id=guest_session.session_id
    )
    res1 = await orchestrator.answer(req1)
    assert res1.status == QAStatus.SUCCESS
    assert res1.metadata.get("appointment_booking") is not None

    # Turn 2: Provide scheduling follow-up
    req2 = QARequest(
        question="Tomorrow at 3 PM.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    )
    res2 = await orchestrator.answer(req2)

    assert res2.status == QAStatus.SUCCESS
    # Handled within active booking context, not as new informational query
    assert res2.metadata.get("appointment_booking") is not None
    assert "pipeline_metadata" in res2.metadata


@pytest.mark.asyncio
async def test_8_streaming_parity(db_session):
    """Test 8 — Streaming parity:
    Repeat the mixed-request scenario through answer_stream().
    Expected:
    - Same intent decomposition.
    - Same booking reason isolation.
    - Same retrieval and booking behavior.
    - No duplicate execution or inconsistent state.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    evidence = _mock_evidence(
        doc_name="Strategic Advisory Session",
        content="Nav and the client discussed their enterprise AI roadmap."
    )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="last discussion", evidence=[evidence], total_found=1)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="In our previous discussion, we established your enterprise AI roadmap and data governance priorities.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )

        req = QARequest(
            question="Summarize my last discussion with Nav and schedule a follow-up appointment.",
            session_id=guest_session.session_id
        )

        stream_events = []
        async for chunk in orchestrator.answer_stream(req):
            stream_events.append(chunk)

        done_event = next((e for e in stream_events if e.get("type") == "done"), None)
        assert done_event is not None
        assert done_event.get("status") == "success"

        streamed_answer = done_event.get("answer", "")
        # Informational portion present
        assert "In our previous discussion" in streamed_answer
        assert "enterprise AI roadmap" in streamed_answer

        # Booking metadata verified
        booking_meta = done_event.get("metadata", {}).get("appointment_booking", {})
        assert booking_meta.get("state") == "collecting_details"

        # Booking reason isolation verified on streaming path
        raw_info_query = "Summarize my last discussion with Nav"
        assert booking_meta.get("issue") != raw_info_query
        assert raw_info_query not in booking_meta.get("issue", "")
        assert booking_meta.get("issue") == "Follow-up discussion with Nav"

        # Booking intake question present
        assert "May I have your full name?" in streamed_answer
