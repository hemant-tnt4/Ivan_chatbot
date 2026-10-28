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
