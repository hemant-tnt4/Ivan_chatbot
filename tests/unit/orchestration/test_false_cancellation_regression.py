"""Regression tests for Bug 1: False Appointment Cancellation Prevention.

Covers:
- Test A: CRM topic switch ('Stop discussing CRM integrations...') with no active booking.
- Test B: Marketing topic switch ('Stop talking about marketing...') with no active booking.
- Test C: Genuine appointment cancellation with active booking.
- Test D: Cancellation wording without active booking ('Cancel the appointment.').
- Test E: Consistency across both streaming and non-streaming execution paths.
"""

import uuid
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from unittest.mock import MagicMock, AsyncMock, patch
import pytest
from sqlalchemy import select

from app.booking.schemas import BookingState, BookingStatus
from app.booking.service import AppointmentBookingService
from app.db.models import AppointmentModel, ConversationModel
from app.intelligence.schemas import IntentType, LeadIntentState
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response_validation.schemas import ValidationStatus


@pytest.mark.asyncio
async def test_a_crm_topic_switch_non_streaming(db_session):
    """Test A: CRM topic switch in non-streaming mode does not trigger cancellation."""
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(
        question="Stop discussing CRM integrations. The user now asks about webhook retries and idempotency."
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        mock_gen.return_value = MagicMock(
            response="Webhook retries should implement exponential backoff and idempotency keys.",
            model="google/gemini-2.5-flash-lite",
            total_tokens=50
        )
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert "Webhook retries should implement exponential backoff" in response.answer
        # Ivan must not claim an appointment process or workflow was cancelled
        assert "cancelled the appointment" not in response.answer.lower()
        assert "cancelled the appointment process" not in response.answer.lower()
        assert "cancelled the appointment workflow" not in response.answer.lower()
        # Normal conversation path handles it
        assert response.metadata["pipeline_metadata"]["routing_decision"].get("workflow") != "appointment_cancelled"
        # No false booking cancellation metadata
        booking_meta = response.metadata.get("appointment_booking")
        assert booking_meta is None or booking_meta.get("state") not in ("cancelled", "booking_cancelled")
        # Conversation metadata must not be incorrectly set to NOT_INTERESTED
        conv = await db_session.get(ConversationModel, uuid.UUID(response.conversation_id))
        conv_meta = conv.metadata or {}
        assert conv_meta.get("lead_intent_state") != LeadIntentState.NOT_INTERESTED.value


@pytest.mark.asyncio
async def test_a_crm_topic_switch_streaming(db_session):
    """Test A: CRM topic switch in streaming mode does not trigger cancellation."""
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(
        question="Stop discussing CRM integrations. The user now asks about webhook retries and idempotency."
    )

    events = []
    async for chunk in orchestrator.answer_stream(request):
        events.append(chunk)

    done_event = [e for e in events if e.get("type") == "done"][0]
    answer = done_event.get("answer", "")
    metadata = done_event.get("metadata", {})

    assert "cancelled the appointment" not in answer.lower()
    assert "cancelled the appointment process" not in answer.lower()
    assert "cancelled the appointment workflow" not in answer.lower()
    booking_meta = metadata.get("appointment_booking")
    assert booking_meta is None or booking_meta.get("state") not in ("cancelled", "booking_cancelled")

    conv_id = done_event.get("conversation_id")
    conv = await db_session.get(ConversationModel, uuid.UUID(conv_id))
    conv_meta = conv.metadata or {}
    assert conv_meta.get("lead_intent_state") != LeadIntentState.NOT_INTERESTED.value


@pytest.mark.asyncio
async def test_b_marketing_topic_switch_non_streaming(db_session):
    """Test B: Marketing topic switch in non-streaming mode does not trigger cancellation."""
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(
        question="Stop talking about marketing and explain the technical architecture."
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        mock_gen.return_value = MagicMock(
            response="The technical architecture consists of a modular orchestrator, vector database, and retrieval pipelines.",
            model="google/gemini-2.5-flash-lite",
            total_tokens=60
        )
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert "modular orchestrator" in response.answer
        assert "cancelled the appointment" not in response.answer.lower()
        assert "cancelled the appointment process" not in response.answer.lower()
        assert "cancelled the appointment workflow" not in response.answer.lower()
        booking_meta = response.metadata.get("appointment_booking")
        assert booking_meta is None or booking_meta.get("state") not in ("cancelled", "booking_cancelled")

        conv = await db_session.get(ConversationModel, uuid.UUID(response.conversation_id))
        conv_meta = conv.metadata or {}
        assert conv_meta.get("lead_intent_state") != LeadIntentState.NOT_INTERESTED.value


@pytest.mark.asyncio
async def test_b_marketing_topic_switch_streaming(db_session):
    """Test B: Marketing topic switch in streaming mode does not trigger cancellation."""
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(
        question="Stop talking about marketing and explain the technical architecture."
    )

    events = []
    async for chunk in orchestrator.answer_stream(request):
        events.append(chunk)

    done_event = [e for e in events if e.get("type") == "done"][0]
    answer = done_event.get("answer", "")
    metadata = done_event.get("metadata", {})

    assert "cancelled the appointment" not in answer.lower()
    assert "cancelled the appointment process" not in answer.lower()
    assert "cancelled the appointment workflow" not in answer.lower()
    booking_meta = metadata.get("appointment_booking")
    assert booking_meta is None or booking_meta.get("state") not in ("cancelled", "booking_cancelled")

    conv_id = done_event.get("conversation_id")
    conv = await db_session.get(ConversationModel, uuid.UUID(conv_id))
    conv_meta = conv.metadata or {}
    assert conv_meta.get("lead_intent_state") != LeadIntentState.NOT_INTERESTED.value


@pytest.mark.asyncio
async def test_c_genuine_cancellation_active_booking_non_streaming(db_session):
    """Test C: Genuine cancellation when active booking exists (non-streaming)."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Start booking
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book me an appointment with Nav.",
        session_id=guest_session.session_id
    ))
    assert "details" in res1.answer.lower() or "discuss" in res1.answer.lower() or "name" in res1.answer.lower()

    # Turn 2: User explicitly cancels booking
    res2 = await orchestrator.answer(QARequest(
        question="Cancel the booking",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))

    assert "cancelled" in res2.answer.lower()
    assert res2.metadata["appointment_booking"]["state"] == "cancelled"

    # Verify DB state
    booking_res = await db_session.execute(
        select(AppointmentModel).where(
            AppointmentModel.conversation_id == uuid.UUID(res1.conversation_id)
        )
    )
    booking = booking_res.scalars().first()
    assert booking is not None
    assert booking.status == BookingStatus.CANCELLED.value
    assert booking.state == BookingState.CANCELLED.value


@pytest.mark.asyncio
async def test_c_genuine_cancellation_active_booking_streaming(db_session):
    """Test C: Genuine cancellation when active booking exists (streaming)."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Start booking
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book me an appointment with Nav.",
        session_id=guest_session.session_id
    ))

    # Turn 2: User explicitly cancels booking via streaming
    events = []
    async for chunk in orchestrator.answer_stream(QARequest(
        question="Cancel the booking",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    )):
        events.append(chunk)

    done_event = [e for e in events if e.get("type") == "done"][0]
    answer = done_event.get("answer", "")
    metadata = done_event.get("metadata", {})

    assert "cancelled" in answer.lower()
    assert metadata["appointment_booking"]["state"] == "cancelled"

    booking_res = await db_session.execute(
        select(AppointmentModel).where(
            AppointmentModel.conversation_id == uuid.UUID(res1.conversation_id)
        )
    )
    booking = booking_res.scalars().first()
    assert booking is not None
    assert booking.status == BookingStatus.CANCELLED.value
    assert booking.state == BookingState.CANCELLED.value


@pytest.mark.asyncio
async def test_d_cancellation_wording_without_active_booking_non_streaming(db_session):
    """Test D: 'Cancel the appointment.' with no active booking (non-streaming)."""
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(question="Cancel the appointment.")

    response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    # Must NOT falsely claim an appointment was cancelled
    assert "i've cancelled your appointment" not in response.answer.lower()
    assert "i've cancelled the appointment workflow" not in response.answer.lower()
    assert "i've cancelled the appointment process" not in response.answer.lower()
    # Must truthfully inform user that no active booking exists
    assert "don't currently have an active appointment" in response.answer.lower()
    assert response.metadata["appointment_booking"]["state"] == "no_active_booking"

    # Metadata must NOT be mutated to NOT_INTERESTED
    conv = await db_session.get(ConversationModel, uuid.UUID(response.conversation_id))
    conv_meta = conv.metadata or {}
    assert conv_meta.get("lead_intent_state") != LeadIntentState.NOT_INTERESTED.value


@pytest.mark.asyncio
async def test_d_cancellation_wording_without_active_booking_streaming(db_session):
    """Test D: 'Cancel the appointment.' with no active booking (streaming)."""
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(question="Cancel the appointment.")

    events = []
    async for chunk in orchestrator.answer_stream(request):
        events.append(chunk)

    done_event = [e for e in events if e.get("type") == "done"][0]
    answer = done_event.get("answer", "")
    metadata = done_event.get("metadata", {})

    # Must NOT falsely claim an appointment was cancelled
    assert "i've cancelled your appointment" not in answer.lower()
    assert "i've cancelled the appointment workflow" not in answer.lower()
    assert "i've cancelled the appointment process" not in answer.lower()
    # Must truthfully inform user that no active booking exists
    assert "don't currently have an active appointment" in answer.lower()
    assert metadata["appointment_booking"]["state"] == "no_active_booking"

    conv_id = done_event.get("conversation_id")
    conv = await db_session.get(ConversationModel, uuid.UUID(conv_id))
    conv_meta = conv.metadata or {}
    assert conv_meta.get("lead_intent_state") != LeadIntentState.NOT_INTERESTED.value


@pytest.mark.asyncio
async def test_e_consistency_between_streaming_and_non_streaming(db_session):
    """Test E: Verify consistent behavior across streaming and non-streaming paths."""
    orchestrator = ConversationQAOrchestrator(db_session)

    # Test A consistency
    req_a = QARequest(
        question="Stop discussing CRM integrations. The user now asks about webhook retries and idempotency."
    )
    non_stream_a = await orchestrator.answer(req_a)
    stream_events_a = [e async for e in orchestrator.answer_stream(req_a)]
    stream_done_a = [e for e in stream_events_a if e.get("type") == "done"][0]

    assert "cancelled the appointment" not in non_stream_a.answer.lower()
    assert "cancelled the appointment" not in stream_done_a.get("answer", "").lower()
    assert non_stream_a.metadata.get("appointment_booking", {}).get("state") != "cancelled"
    assert stream_done_a.get("metadata", {}).get("appointment_booking", {}).get("state") != "cancelled"

    # Test D consistency
    req_d = QARequest(question="Cancel the appointment.")
    non_stream_d = await orchestrator.answer(req_d)
    stream_events_d = [e async for e in orchestrator.answer_stream(req_d)]
    stream_done_d = [e for e in stream_events_d if e.get("type") == "done"][0]

    assert "don't currently have an active appointment" in non_stream_d.answer.lower()
    assert "don't currently have an active appointment" in stream_done_d.get("answer", "").lower()
    assert non_stream_d.metadata["appointment_booking"]["state"] == "no_active_booking"
    assert stream_done_d["metadata"]["appointment_booking"]["state"] == "no_active_booking"


@pytest.mark.asyncio
async def test_reproduction_flow_changed_mind_assessment_link_non_streaming(db_session):
    """Primary Regression Test: After assessment refusal, user changes mind to request assessment link (non-streaming)."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:

        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])

        # Turn 1: User asks about maturity/readiness
        mock_gen.return_value = MagicMock(
            response="Nav evaluates business maturity using the Strategic Maturity Assessment Framework (SMAF) at https://nav.ac/dma7t.",
            model="google/gemini-2.5-flash-lite",
            total_tokens=60
        )
        r1 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="Tell me about business maturity/readiness."
        ))
        assert r1.status == QAStatus.SUCCESS
        conv_id = r1.conversation_id

        # Turn 2: User refuses assessment
        mock_gen.return_value = MagicMock(
            response="I understand you'd prefer to skip the assessment. Here is direct operational guidance regarding maturity.",
            model="google/gemini-2.5-flash-lite",
            total_tokens=50
        )
        r2 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=conv_id,
            question="I don't want to take an assessment. Just give me advice."
        ))
        assert r2.status == QAStatus.SUCCESS
        conv_ctx = await orchestrator.conversation_service.get_conversation_context(conv_id)
        assert conv_ctx.metadata.get("assessment_objection_active") is True

        # Turn 3: User changes mind and asks for assessment link
        mock_gen.return_value = MagicMock(
            response="Here is the link to complete the Strategic Maturity Assessment: https://nav.ac/dma7t.",
            model="google/gemini-2.5-flash-lite",
            total_tokens=40
        )
        r3 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            conversation_id=conv_id,
            question="Actually, I've changed my mind. Send me the assessment link."
        ))

        # Expected behavior:
        # 1. QA succeeds
        assert r3.status == QAStatus.SUCCESS
        # 2. Must NOT return false appointment cancellation message
        assert "don't currently have an active appointment" not in r3.answer.lower()
        assert "no_active_booking" != r3.metadata.get("appointment_booking", {}).get("state")
        # 3. Returns canonical assessment link
        assert "https://nav.ac/dma7t" in r3.answer
        # 4. Conversation metadata has cleared the stale objection
        conv_after = await orchestrator.conversation_service.get_conversation_context(conv_id)
        assert conv_after.metadata.get("assessment_objection_active") is False


@pytest.mark.asyncio
async def test_reproduction_flow_changed_mind_assessment_link_streaming(db_session):
    """Primary Regression Test: After assessment refusal, user changes mind to request assessment link (streaming)."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Pre-seed Turn 1 & Turn 2 in DB with prior assessment objection
    conv = await orchestrator.conversation_service.create_conversation(
        session_id=sess_id,
        owner_session_hash=session_res.token_hash,
        metadata={"assessment_objection_active": True}
    )
    conv_id = conv.conversation_id
    now = datetime.now(timezone.utc)
    await orchestrator.conversation_service.append_message(conv_id, "user", "Tell me about business maturity/readiness.")
    await orchestrator.conversation_service.append_message(conv_id, "assistant", "Check SMAF at https://nav.ac/dma7t.")
    await orchestrator.conversation_service.append_message(conv_id, "user", "I don't want to take an assessment. Just give me advice.")
    await orchestrator.conversation_service.append_message(conv_id, "assistant", "Understood, here is direct advice.")

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:

        mock_gen.return_value = MagicMock(
            response="You can access the Strategic Maturity Assessment online at https://nav.ac/dma7t.",
            model="google/gemini-2.5-flash-lite",
            total_tokens=40
        )
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])

        events = []
        async for chunk in orchestrator.answer_stream(QARequest(
            session_id=sess_id,
            conversation_id=conv_id,
            question="Actually, I've changed my mind. Send me the assessment link."
        )):
            events.append(chunk)

        done_event = [e for e in events if e.get("type") == "done"][0]
        answer = done_event.get("answer", "")
        metadata = done_event.get("metadata", {})

        # Must NOT return false appointment cancellation message
        assert "don't currently have an active appointment" not in answer.lower()
        assert metadata.get("appointment_booking", {}).get("state") != "no_active_booking"
        # Returns canonical assessment link
        assert "https://nav.ac/dma7t" in answer

        # Check conversation metadata has cleared the stale objection
        conv_after = await orchestrator.conversation_service.get_conversation_context(conv_id)
        assert conv_after.metadata.get("assessment_objection_active") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("access_query", [
    "Send me the assessment link.",
    "Can you share the SMAF URL?",
    "Give me access to the assessment.",
    "Send me the DMA7T link.",
])
async def test_direct_assessment_access_queries_non_streaming(db_session, access_query):
    """Direct Access: Various direct access phrasings return canonical link without booking interception."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:

        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_gen.return_value = MagicMock(
            response=f"You can access the assessment tool directly at https://nav.ac/dma7t.",
            model="google/gemini-2.5-flash-lite",
            total_tokens=30
        )

        res = await orchestrator.answer(QARequest(session_id=sess_id, question=access_query))
        assert res.status == QAStatus.SUCCESS
        assert "https://nav.ac/dma7t" in res.answer
        assert "don't currently have an active appointment" not in res.answer.lower()
        assert res.metadata.get("appointment_booking", {}).get("state") != "no_active_booking"


@pytest.mark.asyncio
async def test_booking_intent_with_changed_mind_continues_to_booking(db_session):
    """Booking intent: 'I've changed my mind; I'd like to book now.' continues through booking flow."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: user initiates booking then declines
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I want to book an appointment with Nav."))
    conv_id = r1.conversation_id
    await orchestrator.answer(QARequest(session_id=sess_id, conversation_id=conv_id, question="Actually not now, I decline."))

    # Turn 2: user says "I've changed my mind; I'd like to book now."
    r_book = await orchestrator.answer(QARequest(
        session_id=sess_id,
        conversation_id=conv_id,
        question="I've changed my mind; I'd like to book now."
    ))
    assert r_book.status == QAStatus.SUCCESS
    # Must route to booking detail collection, NOT cancellation
    assert r_book.metadata.get("appointment_booking") is not None
    assert r_book.metadata["appointment_booking"].get("state") in ("collecting_details", "awaiting_booking_slot")


def test_prompt_builder_prior_refusal_cleared_by_renewed_consent():
    """Prompt Builder: Prior assessment refusal is overridden by subsequent link request."""
    from app.conversation.schemas import ConversationContext, Message, MessageRole
    from app.response.prompt_loader import PromptLoader
    from app.response.prompt_builder import ResponsePromptBuilder
    from app.response.schemas import ResponseGenerationRequest
    from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision

    prompt_builder = ResponsePromptBuilder(ivan_prompt=PromptLoader().load())
    now = datetime.now(timezone.utc)
    conv_meta = {"assessment_objection_active": True}
    context = ConversationContext(
        conversation_id="conv-renewed",
        session_id="sess-renewed",
        metadata=conv_meta,
        recent_messages=[
            Message(
                id="m1",
                conversation_id="conv-renewed",
                role=MessageRole.USER,
                content="I don't want to take an assessment. Just give me advice.",
                created_at=now
            ),
            Message(
                id="m2",
                conversation_id="conv-renewed",
                role=MessageRole.ASSISTANT,
                content="Understood. Here is advice on your operational realities.",
                created_at=now
            )
        ]
    )

    req = ResponseGenerationRequest(
        current_user_message="Actually, I've changed my mind. Send me the assessment link.",
        conversation_context=context,
        intent_result=IntentResult(intent_type=IntentType.INFORMATIONAL, requires_knowledge=True, query="send me assessment link"),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[]
    )

    messages = prompt_builder.build(req)
    prompt_text = messages[-1].content

    # The objection directive must NOT be present
    assert "CRITICAL DIRECTIVE - USER ASSESSMENT OBJECTION RESPECTED:" not in prompt_text
    assert "Do NOT provide the assessment link." not in prompt_text
    # Canonical link must be injected in VERIFIED GENERAL ASSESSMENT KNOWLEDGE
    assert "https://nav.ac/dma7t" in prompt_text
    assert "VERIFIED GENERAL ASSESSMENT KNOWLEDGE" in prompt_text
    # Stale objection in metadata must be cleared
    assert context.metadata.get("assessment_objection_active") is False


def test_prompt_builder_current_refusal_respects_objection():
    """Prompt Builder: Current refusal prevents link delivery and sets objection directive."""
    from app.conversation.schemas import ConversationContext
    from app.response.prompt_loader import PromptLoader
    from app.response.prompt_builder import ResponsePromptBuilder
    from app.response.schemas import ResponseGenerationRequest
    from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision

    prompt_builder = ResponsePromptBuilder(ivan_prompt=PromptLoader().load())
    conv_meta = {}
    context = ConversationContext(
        conversation_id="conv-refusal",
        session_id="sess-refusal",
        metadata=conv_meta,
        recent_messages=[]
    )

    req = ResponseGenerationRequest(
        current_user_message="I don't want to take an assessment. Just give me advice.",
        conversation_context=context,
        intent_result=IntentResult(intent_type=IntentType.STRATEGIC, requires_knowledge=False, query="advice"),
        routing_decision=RoutingDecision(knowledge_base_filters=[]),
        retrieved_evidence=[]
    )

    messages = prompt_builder.build(req)
    prompt_text = messages[-1].content

    assert "CRITICAL DIRECTIVE - USER ASSESSMENT OBJECTION RESPECTED:" in prompt_text
    assert "Do NOT provide the assessment link." in prompt_text
    assert "https://nav.ac/dma7t" not in prompt_text
