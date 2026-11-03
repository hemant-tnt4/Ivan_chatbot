"""Tests for chat orchestrator integration with appointment booking service."""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from sqlalchemy import select

from app.booking.schemas import (
    AppointmentAvailability,
    AppointmentSlot,
    BookingState,
    BookingStatus,
)
from app.booking.service import AppointmentBookingService
from app.db.models import (
    AppointmentModel,
    ConversationModel,
    DocumentModel,
    GuestSessionModel,
    MessageModel,
)
from app.intelligence.schemas import IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus


@pytest.mark.asyncio
async def test_direct_booking_request_triggers_appointment_service(db_session):
    """Verify that a direct request like 'Book an appointment with Nav.' triggers booking service."""
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(question="Yes, please book me an appointment with Nav.")

    response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert "name" in response.answer.lower() or "details" in response.answer.lower() or "discuss" in response.answer.lower()
    assert response.metadata["pipeline_metadata"]["intent_type"] == IntentType.APPOINTMENT_BOOKING.value
    assert "appointment_booking" in response.metadata


@pytest.mark.asyncio
async def test_indirect_booking_request_triggers_appointment_service(db_session):
    """Verify that an explicit request with topic like 'I'd like to book an appointment with Nav to discuss my AI strategy.' triggers booking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(question="Yes, please book an appointment with Nav to discuss my AI strategy.")

    response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert response.metadata["pipeline_metadata"]["intent_type"] == IntentType.APPOINTMENT_BOOKING.value
    assert "appointment_booking" in response.metadata


@pytest.mark.asyncio
async def test_contextual_booking_request_triggers_appointment_service(db_session):
    """Verify that after discussing Nav's services, 'Can I book an appointment with him about this?' triggers booking."""
    mock_intent_analyzer = MagicMock()
    mock_intent_analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.APPOINTMENT_BOOKING,
        query="Yes, please book an appointment with him about this",
        confidence=0.95,
        requires_knowledge=False,
        requires_conversation_context=True,
        metadata={"classification": "contextual_appointment_booking"}
    ))

    orchestrator = ConversationQAOrchestrator(
        db_session,
        intent_analyzer=mock_intent_analyzer
    )
    request = QARequest(question="Yes, please book an appointment with him about this")

    response = await orchestrator.answer(request)

    assert response.status == QAStatus.SUCCESS
    assert response.metadata["pipeline_metadata"]["intent_type"] == IntentType.APPOINTMENT_BOOKING.value
    assert "appointment_booking" in response.metadata


from app.response_validation.schemas import ValidationStatus


@pytest.mark.asyncio
async def test_ordinary_informational_question_does_not_trigger_booking(db_session):
    """Verify that ordinary questions like 'Who is Nav?' do not trigger booking."""
    mock_intent_analyzer = MagicMock()
    mock_intent_analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.PERSONA,
        query="Who is Nav?",
        confidence=0.9,
        requires_knowledge=True,
        requires_conversation_context=False
    ))

    orchestrator = ConversationQAOrchestrator(
        db_session,
        intent_analyzer=mock_intent_analyzer
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        mock_gen.return_value = MagicMock(response="Nav Thethi is a Digital Economist.", model="openai/gpt-4o-mini", total_tokens=100)
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        request = QARequest(question="Who is Nav?")
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert response.metadata["pipeline_metadata"]["intent_type"] == IntentType.PERSONA.value
        assert "appointment_booking" not in response.metadata or response.metadata.get("appointment_booking") is None


@pytest.mark.asyncio
async def test_ambiguous_request_does_not_trigger_booking(db_session):
    """Verify that ambiguous requests like 'Can someone help me?' do not trigger booking."""
    mock_intent_analyzer = MagicMock()
    mock_intent_analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="Can someone help me?",
        confidence=0.4,
        requires_knowledge=False,
        requires_conversation_context=False
    ))

    orchestrator = ConversationQAOrchestrator(
        db_session,
        intent_analyzer=mock_intent_analyzer
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        mock_gen.return_value = MagicMock(response="How can I assist you with Nav's frameworks today?", model="openai/gpt-4o-mini", total_tokens=50)
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        request = QARequest(question="Can someone help me?")
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert response.metadata["pipeline_metadata"]["intent_type"] == IntentType.CONVERSATIONAL.value
        assert "appointment_booking" not in response.metadata or response.metadata.get("appointment_booking") is None


@pytest.mark.asyncio
async def test_booking_workflow_continuation_across_multiple_turns(db_session):
    """Verify that subsequent messages collect details and advance the booking state."""
    orchestrator = ConversationQAOrchestrator(db_session)

    # Turn 1: Initiate booking
    req1 = QARequest(question="Yes, please book me a meeting with Nav to discuss AI strategy.")
    resp1 = await orchestrator.answer(req1)
    assert resp1.status == QAStatus.SUCCESS
    assert resp1.metadata["pipeline_metadata"]["intent_type"] == IntentType.APPOINTMENT_BOOKING.value
    conv_id = resp1.conversation_id
    sess_id = resp1.session_id

    # Turn 2: Provide Name
    req2 = QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="My name is Sarah Connor"
    )
    resp2 = await orchestrator.answer(req2)
    assert resp2.status == QAStatus.SUCCESS
    assert resp2.metadata["pipeline_metadata"]["intent_type"] == IntentType.APPOINTMENT_BOOKING.value
    assert "email" in resp2.answer.lower()


@pytest.mark.asyncio
async def test_confirmed_booking_does_not_hijack_informational_questions(db_session):
    """Verify that existing confirmed appointments do not hijack 'Who is Nav?' or 'What is ROI?'."""
    import datetime
    from zoneinfo import ZoneInfo
    from app.conversation.guest_sessions import GuestSessionService

    guest_session = await GuestSessionService(db_session).resolve(None)
    session_id = guest_session.session_id

    conv_id = uuid.uuid4()
    conv = ConversationModel(
        id=conv_id,
        session_id=session_id,
        owner_session_hash=guest_session.token_hash
    )
    db_session.add(conv)
    await db_session.flush()

    # Add a CONFIRMED appointment
    start_time = datetime.datetime.now(ZoneInfo("UTC")) + datetime.timedelta(days=2)
    booking = AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=conv_id,
        name="John Doe",
        email="john@example.com",
        phone="+12025550123",
        company_name="Acme Corp",
        issue="AI Consultation",
        status=BookingStatus.CONFIRMED.value,
        state=BookingState.BOOKED.value,
        start_time=start_time,
        end_time=start_time + datetime.timedelta(minutes=30),
        timezone="UTC",
        calendar_event_id="test_cal_event_123"
    )
    db_session.add(booking)
    await db_session.commit()

    mock_intent_analyzer = MagicMock()
    mock_intent_analyzer.analyze = AsyncMock(side_effect=[
        IntentResult(
            intent_type=IntentType.PERSONA,
            query="Who is Nav?",
            confidence=0.9,
            requires_knowledge=True,
            requires_conversation_context=False
        ),
        IntentResult(
            intent_type=IntentType.INFORMATIONAL,
            query="What is ROI?",
            confidence=0.9,
            requires_knowledge=True,
            requires_conversation_context=False
        )
    ])

    orchestrator = ConversationQAOrchestrator(
        db_session,
        intent_analyzer=mock_intent_analyzer
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        mock_gen.side_effect = [
            MagicMock(response="Nav Thethi is an AI strategist.", model="openai/gpt-4o-mini", total_tokens=100),
            MagicMock(response="ROI stands for Return on Investment.", model="openai/gpt-4o-mini", total_tokens=100)
        ]
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        # Test "Who is Nav?"
        req1 = QARequest(conversation_id=str(conv_id), session_id=session_id, question="Who is Nav?")
        resp1 = await orchestrator.answer(req1)
        assert resp1.status == QAStatus.SUCCESS
        assert resp1.metadata["pipeline_metadata"]["intent_type"] == IntentType.PERSONA.value
        assert "Nav Thethi" in resp1.answer
        assert resp1.metadata.get("pipeline_metadata", {}).get("error_stage") is None

        # Test "What is ROI?"
        req2 = QARequest(conversation_id=str(conv_id), session_id=session_id, question="What is ROI?")
        resp2 = await orchestrator.answer(req2)
        assert resp2.status == QAStatus.SUCCESS
        assert resp2.metadata["pipeline_metadata"]["intent_type"] == IntentType.INFORMATIONAL.value
        assert "ROI" in resp2.answer
        assert resp2.metadata.get("pipeline_metadata", {}).get("error_stage") is None


@pytest.mark.asyncio
async def test_confirmed_booking_cancel_and_reschedule(db_session):
    """Verify that cancelling and rescheduling confirmed appointments works properly."""
    import datetime
    from zoneinfo import ZoneInfo
    from app.conversation.guest_sessions import GuestSessionService

    guest_session = await GuestSessionService(db_session).resolve(None)
    session_id = guest_session.session_id

    conv_id = uuid.uuid4()
    conv = ConversationModel(
        id=conv_id,
        session_id=session_id,
        owner_session_hash=guest_session.token_hash
    )
    db_session.add(conv)
    await db_session.flush()

    start_time = datetime.datetime.now(ZoneInfo("UTC")) + datetime.timedelta(days=2)
    booking = AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=conv_id,
        name="Alice Smith",
        email="alice@example.com",
        phone="+12025550124",
        company_name="Tech Co",
        issue="Architecture Review",
        status=BookingStatus.CONFIRMED.value,
        state=BookingState.BOOKED.value,
        start_time=start_time,
        end_time=start_time + datetime.timedelta(minutes=30),
        timezone="UTC",
        calendar_event_id="cal_event_cancel_456"
    )
    db_session.add(booking)
    await db_session.commit()

    orchestrator = ConversationQAOrchestrator(db_session)

    # Cancel the confirmed appointment with mocked calendar delete
    with patch("app.booking.service.GoogleCalendarProvider.delete_event", return_value=None):
        req = QARequest(
            conversation_id=str(conv_id),
            session_id=session_id,
            question="Cancel my appointment"
        )
        resp = await orchestrator.answer(req)
        assert resp.status == QAStatus.SUCCESS
        assert "cancelled" in resp.answer.lower()
        assert resp.metadata["appointment_booking"]["state"] == "cancelled"


@pytest.mark.asyncio
async def test_slots_shown_cancel_and_invalid_slot(db_session):
    """Verify cancellation and invalid slot selection when booking is awaiting slot selection."""
    import datetime
    from zoneinfo import ZoneInfo
    from app.conversation.guest_sessions import GuestSessionService

    guest_session = await GuestSessionService(db_session).resolve(None)
    session_id = guest_session.session_id

    conv_id = uuid.uuid4()
    conv = ConversationModel(
        id=conv_id,
        session_id=session_id,
        owner_session_hash=guest_session.token_hash
    )
    db_session.add(conv)
    await db_session.flush()

    booking = AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=conv_id,
        name="Bob Builder",
        email="bob@example.com",
        phone="+12025550125",
        company_name="Builder Corp",
        issue="Consultation",
        status=BookingStatus.PENDING.value,
        state=BookingState.SLOTS_SHOWN.value,
        timezone="UTC"
    )
    db_session.add(booking)
    await db_session.commit()

    orchestrator = ConversationQAOrchestrator(db_session)

    # Unclear message when awaiting slot selection asks for clarification without crashing
    req1 = QARequest(
        conversation_id=str(conv_id),
        session_id=session_id,
        question="Tell me more"
    )
    resp1 = await orchestrator.answer(req1)
    assert resp1.status == QAStatus.SUCCESS
    assert "select a time" in resp1.answer.lower()
    assert resp1.metadata["appointment_booking"]["state"] == "awaiting_slot_selection"

    # User cancels while awaiting slot selection
    req2 = QARequest(
        conversation_id=str(conv_id),
        session_id=session_id,
        question="Cancel my booking"
    )
    resp2 = await orchestrator.answer(req2)
    assert resp2.status == QAStatus.SUCCESS
    assert "cancelled" in resp2.answer.lower()
    assert resp2.metadata["appointment_booking"]["state"] == "cancelled"


@pytest.mark.asyncio
async def test_booking_detail_collection_does_not_skip_company_name_and_maps_issue_correctly(
    db_session, mock_brevo_delivery
):
    """Verify that initial meeting reason is stored in issue, company name is not skipped, and all 5 fields are collected."""
    from app.booking.calendar import GoogleCalendarProvider
    from app.booking.schemas import AppointmentAvailability, AppointmentSlot

    orchestrator = ConversationQAOrchestrator(db_session)

    # Turn 1: Initial explicit request with meeting reason
    req1 = QARequest(question="Yes, please book an appointment with Nav to discuss my company's AI strategy.")
    resp1 = await orchestrator.answer(req1)
    assert resp1.status == QAStatus.SUCCESS
    conv_id = resp1.conversation_id
    sess_id = resp1.session_id

    # Check booking state in database
    booking = (await db_session.execute(
        select(AppointmentModel).where(AppointmentModel.conversation_id == uuid.UUID(conv_id))
    )).scalars().first()
    assert booking is not None
    assert booking.issue == "my company's AI strategy"
    assert booking.company_name is None  # Meeting reason must NOT be in company_name
    assert "name" in resp1.answer.lower()

    # Turn 2: Provide Name
    req2 = QARequest(conversation_id=conv_id, session_id=sess_id, question="My name is Alice Smith")
    resp2 = await orchestrator.answer(req2)
    assert resp2.status == QAStatus.SUCCESS
    assert "email" in resp2.answer.lower()

    # Turn 3: Provide Email -> OTP is sent before collecting the remaining fields
    req3 = QARequest(conversation_id=conv_id, session_id=sess_id, question="alice@acme.com")
    resp3 = await orchestrator.answer(req3)
    assert resp3.status == QAStatus.SUCCESS
    assert "sent a 6-digit code" in resp3.answer

    resp3_verified = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question=mock_brevo_delivery.code_for("alice@acme.com"),
    ))
    assert "Email verified" in resp3_verified.answer
    assert "company" in resp3_verified.answer.lower() or "organization" in resp3_verified.answer.lower()

    # Turn 4: Provide Company Name -> Progresses to Phone
    req4 = QARequest(conversation_id=conv_id, session_id=sess_id, question="Acme Corporation")
    resp4 = await orchestrator.answer(req4)
    assert resp4.status == QAStatus.SUCCESS
    assert "phone" in resp4.answer.lower()

    # Turn 5: Provide Phone -> slots are fetched directly.
    with patch("app.booking.service.GoogleCalendarProvider.get_timezone", return_value="UTC"), \
         patch("app.booking.service.GoogleCalendarProvider.get_busy_periods", return_value=[]):
        req5 = QARequest(conversation_id=conv_id, session_id=sess_id, question="+12025550199")
        resp5 = await orchestrator.answer(req5)
        assert resp5.status == QAStatus.SUCCESS
        assert resp5.metadata["appointment_booking"]["state"] == "slots_shown"
        assert "currently available times" in resp5.answer.lower()

    # Verify final booking state in database
    await db_session.refresh(booking)
    assert booking.name == "Alice Smith"
    assert booking.email == "alice@acme.com"
    assert booking.phone == "+12025550199"
    assert booking.company_name == "Acme Corporation"
    assert booking.issue == "my company's AI strategy"
    assert booking.state == BookingState.SLOTS_SHOWN.value


@pytest.mark.asyncio
async def test_user_personal_details_recalled_after_booking(db_session):
    """Verify that Ivan can recall user's name, company, and email from stored user memory."""
    from app.conversation.guest_sessions import GuestSessionService

    guest_session = await GuestSessionService(db_session).resolve(None)
    session_id = guest_session.session_id

    conv_id = uuid.uuid4()
    conv = ConversationModel(
        id=conv_id,
        session_id=session_id,
        owner_session_hash=guest_session.token_hash
    )
    db_session.add(conv)
    await db_session.flush()

    # Add a booking with known details
    booking = AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=conv_id,
        name="Sarah Connor",
        email="sarah@cyberdyne.com",
        phone="+14155552671",
        company_name="Cyberdyne Systems",
        issue="AI safety and robotics",
        status=BookingStatus.CONFIRMED.value,
        state=BookingState.BOOKED.value,
        timezone="UTC"
    )
    db_session.add(booking)
    await db_session.commit()

    orchestrator = ConversationQAOrchestrator(db_session)

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        def side_effect_gen(question, intent_result, routing_decision, evidence, conv_ctx, external_state=None, user_memory=None, validation_feedback=None):
            assert user_memory is not None
            assert user_memory.get("name") == "Sarah Connor"
            assert user_memory.get("company_name") == "Cyberdyne Systems" or user_memory.get("company") == "Cyberdyne Systems"
            assert user_memory.get("email") == "sarah@cyberdyne.com"
            if "name" in question.lower():
                ans = f"Your name is {user_memory['name']}."
            elif "company" in question.lower():
                ans = f"You work for {user_memory.get('company') or user_memory.get('company_name')}."
            elif "email" in question.lower():
                ans = f"Your email address is {user_memory['email']}."
            else:
                ans = "I remember your details."
            return MagicMock(
                response=ans,
                model="openai/gpt-4o-mini",
                total_tokens=50,
                prompt_tokens=40,
                completion_tokens=10,
                reasoning_tokens=0,
                visible_tokens=10,
                finish_reason="stop"
            )

        mock_gen.side_effect = side_effect_gen
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])

        # Test "What is my name?"
        req1 = QARequest(conversation_id=str(conv_id), session_id=session_id, question="What is my name?")
        resp1 = await orchestrator.answer(req1)
        assert resp1.status == QAStatus.SUCCESS
        assert "sarah connor" in resp1.answer.lower() or "sarah" in resp1.answer.lower()

        # Test "Which company do I work for?"
        req2 = QARequest(conversation_id=str(conv_id), session_id=session_id, question="Which company do I work for?")
        resp2 = await orchestrator.answer(req2)
        assert resp2.status == QAStatus.SUCCESS
        assert "cyberdyne" in resp2.answer.lower()

        # Test "What email address did I provide?"
        req3 = QARequest(conversation_id=str(conv_id), session_id=session_id, question="What email address did I provide?")
        resp3 = await orchestrator.answer(req3)
        assert resp3.status == QAStatus.SUCCESS
        assert "sarah@cyberdyne.com" in resp3.answer.lower()


@pytest.mark.asyncio
async def test_booking_intake_privacy_refusal_cancels_and_provides_direct_email(db_session):
    """User starts booking flow and refuses personal details -> cancelled gracefully with direct email."""
    orchestrator = ConversationQAOrchestrator(db_session)

    # Turn 1: User wants to connect with Nav and gives a clear meeting reason.
    resp1 = await orchestrator.answer(QARequest(
        question="I want to connect with nav to discuss AI adoption in my organization"
    ))
    assert resp1.status == QAStatus.SUCCESS
    assert "book an appointment" in resp1.answer.lower()
    conv_id = resp1.conversation_id
    sess_id = resp1.session_id

    # Turn 2: User says yes
    resp2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="yes"
    ))
    assert resp2.status == QAStatus.SUCCESS
    assert "full name" in resp2.answer.lower()

    # Turn 3: User provides name
    resp3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Hemant Kumar Sah"
    ))
    assert resp3.status == QAStatus.SUCCESS
    assert ("discuss with nav" in resp3.answer.lower() or "email address" in resp3.answer.lower())

    # Turn 4: User refuses personal details
    resp4 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I don't want to provide a personal details"
    ))
    assert resp4.status == QAStatus.SUCCESS
    assert ("prefer not to share your personal details" in resp4.answer or "not comfortable providing" in resp4.answer or "understand" in resp4.answer)
    assert AppointmentBookingService.NAV_DIRECT_EMAIL in resp4.answer
    assert "closed the appointment booking request" not in resp4.answer
    assert resp4.metadata["appointment_booking"]["state"] == "cancelled_privacy_refusal"

    # Turn 5: Verify booking is cancelled in DB
    result = await db_session.execute(
        select(AppointmentModel).where(AppointmentModel.conversation_id == uuid.UUID(conv_id))
    )
    booking = result.scalars().first()
    assert booking is not None
    assert booking.status == BookingStatus.CANCELLED.value


@pytest.mark.asyncio
async def test_call_nav_collects_context_before_personal_details(db_session, mock_brevo_delivery):
    """When a user asks to call nav with no prior context, the bot confirms booking,

    then collects the context/reason ('What would you like to discuss with Nav?') first
    instead of treating 'I want to call nav' as the topic.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: User asks to call Nav without context
    resp1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to call nav"
    ))
    assert ("Would you like to book an appointment with Nav?" in resp1.answer or "Would you like me to help you book an appointment with Nav" in resp1.answer)
    assert "regarding I want to call nav" not in resp1.answer
    conv_id = resp1.conversation_id


    # Turn 2: User says yes -> Bot asks for context/reason for meeting first
    resp2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="yes"
    ))
    assert resp2.status == QAStatus.SUCCESS
    assert "regarding I want to call nav" not in resp2.answer
    assert "What would you like to discuss with Nav?" in resp2.answer
    assert "the reason for your meeting" in resp2.answer

    # Turn 3: User provides the context/topic
    resp3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Enterprise AI architecture and cloud migration"
    ))
    assert resp3.status == QAStatus.SUCCESS
    assert "May I have your full name?" in resp3.answer

    # Turn 4: User provides name
    resp4 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Hemant Kumar Sah"
    ))
    assert resp4.status == QAStatus.SUCCESS
    assert "What email address should I use for the calendar invitation?" in resp4.answer

    # Turn 5: User provides email
    resp5 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="hsah5116@gmail.com"
    ))
    assert resp5.status == QAStatus.SUCCESS
    assert "sent a 6-digit code" in resp5.answer

    resp5_verified = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question=mock_brevo_delivery.code_for("hsah5116@gmail.com"),
    ))
    assert "Email verified" in resp5_verified.answer
    assert "What is your company or organization called?" in resp5_verified.answer

    # Turn 6: User provides company
    resp6 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="XYZ pvt ltd"
    ))
    assert resp6.status == QAStatus.SUCCESS
    assert "What phone number can Nav use to reach you?" in resp6.answer

    # Turn 7: User provides phone -> slots are shown directly.
    with patch("app.booking.service.GoogleCalendarProvider.get_timezone", return_value="UTC"), \
         patch("app.booking.service.GoogleCalendarProvider.get_busy_periods", return_value=[]):
        resp7 = await orchestrator.answer(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="+916294031626"
        ))
        assert resp7.status == QAStatus.SUCCESS
        assert resp7.metadata["appointment_booking"]["state"] == "slots_shown"
        assert "verify your mobile number" not in resp7.answer.lower()
        assert "currently available times" in resp7.answer.lower()


@pytest.mark.asyncio
async def test_natural_contact_phrasings_and_answer_retention(db_session, mock_brevo_delivery):
    """Test natural language contact requests (call the nav, speak to him, get on a call),

    capturing the user's answer across turns as the meeting topic, and advancing without repeating questions.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. "I want to call the Nav" triggers appointment offer
    resp1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to call the Nav"
    ))
    assert resp1.status == QAStatus.SUCCESS
    assert ("Would you like me to help you book an appointment with Nav" in resp1.answer
            or "Would you like to book an appointment with Nav" in resp1.answer)
    conv_id = resp1.conversation_id

    # 2. User answers with their topic: "I want to integrate AI in business"
    # Ivan must capture this as the reason and immediately advance to asking for Name (NO repetition!)
    resp2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I want to integrate AI in business"
    ))
    assert resp2.status == QAStatus.SUCCESS
    assert "May I have your full name?" in resp2.answer
    assert "What would you like to discuss" not in resp2.answer
    assert resp2.metadata["appointment_booking"]["state"] == "collecting_details"
    assert resp2.metadata["appointment_booking"]["missing_fields"] == ["name", "email", "company_name", "phone"]

    # 3. User provides Name -> advances to Email
    resp3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Vijay Sharma"
    ))
    assert resp3.status == QAStatus.SUCCESS
    assert "What email address should I use for the calendar invitation?" in resp3.answer

    # 4. User provides Email -> verifies it before continuing intake
    resp4 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="vijay@example.com"
    ))
    assert resp4.status == QAStatus.SUCCESS
    assert "sent a 6-digit code" in resp4.answer

    resp4_verified = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question=mock_brevo_delivery.code_for("vijay@example.com"),
    ))
    assert "Email verified" in resp4_verified.answer
    assert "What is your company or organization called?" in resp4_verified.answer

    # 5. User provides Company -> advances to Phone
    resp5 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="TechCorp Ltd"
    ))
    assert resp5.status == QAStatus.SUCCESS
    assert "What phone number can Nav use to reach you?" in resp5.answer

    # 6. User provides Phone -> slots appear without another availability prompt.
    with patch("app.booking.service.GoogleCalendarProvider.get_timezone", return_value="UTC"), \
         patch("app.booking.service.GoogleCalendarProvider.get_busy_periods", return_value=[]):
        resp6 = await orchestrator.answer(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="+14155552671"
        ))
        assert resp6.status == QAStatus.SUCCESS
        assert resp6.metadata["appointment_booking"]["state"] == "slots_shown"
        assert "currently available times" in resp6.answer.lower()
        assert "Would you like me to check the currently available appointment times now" not in resp6.answer
        assert "verify your mobile number" not in resp6.answer.lower()


@pytest.mark.asyncio
async def test_booking_reason_takes_priority_over_contextual_discovery_veto(db_session):
    """A reason given in a pending appointment flow advances to contact details."""
    from app.intelligence.task_policy import TaskExecutionPolicy

    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    session_id = session_res.session_id

    first = await orchestrator.answer(QARequest(
        session_id=session_id,
        question="I want to connect with Nav",
    ))
    conversation_id = first.conversation_id
    accepted = await orchestrator.answer(QARequest(
        conversation_id=conversation_id,
        session_id=session_id,
        question="Sure",
    ))
    assert "reason for your meeting" in accepted.answer.lower()

    # Simulate an unrelated earlier execution turn making the contextual policy
    # veto true. A direct execution request still remains subject to the policy.
    original_policy = TaskExecutionPolicy.is_task_execution_request

    def policy_with_context_veto(text, context=None):
        if context and text == "Automating customer experience":
            return True
        return original_policy(text, context)

    with patch.object(
        TaskExecutionPolicy,
        "is_task_execution_request",
        side_effect=policy_with_context_veto,
    ):
        response = await orchestrator.answer(QARequest(
            conversation_id=conversation_id,
            session_id=session_id,
            question="Automating customer experience",
        ))

    assert "May I have your full name?" in response.answer
    booking = (await db_session.execute(
        select(AppointmentModel).where(
            AppointmentModel.conversation_id == uuid.UUID(conversation_id)
        )
    )).scalars().first()
    assert booking is not None
    assert booking.issue == "Automating customer experience"


@pytest.mark.asyncio
async def test_booking_reason_can_be_changed_explicitly_during_intake(db_session):
    """An explicit correction updates the stored meeting purpose without restarting discovery."""
    orchestrator = ConversationQAOrchestrator(db_session)
    first = await orchestrator.answer(QARequest(
        question="I want to book a meeting with Nav to discuss AI adoption in our operations",
    ))
    assert first.status == QAStatus.SUCCESS
    conversation_id, session_id = first.conversation_id, first.session_id

    changed = await orchestrator.answer(QARequest(
        conversation_id=conversation_id,
        session_id=session_id,
        question="Actually, I'd like to discuss data governance instead",
    ))
    assert "full name" in changed.answer.lower()
    booking = (await db_session.execute(
        select(AppointmentModel).where(
            AppointmentModel.conversation_id == uuid.UUID(conversation_id)
        )
    )).scalars().first()
    assert booking is not None
    assert booking.issue == "data governance"


@pytest.mark.asyncio
async def test_streaming_booking_intake_advances_after_clear_meeting_reason(db_session):
    """The streaming route follows the same booking transition as unary chat."""
    orchestrator = ConversationQAOrchestrator(db_session)
    first = await orchestrator.answer(QARequest(
        question="I want to connect with Nav",
    ))
    conversation_id, session_id = first.conversation_id, first.session_id
    await orchestrator.answer(QARequest(
        conversation_id=conversation_id,
        session_id=session_id,
        question="Yes",
    ))

    events = [event async for event in orchestrator.answer_stream(QARequest(
        conversation_id=conversation_id,
        session_id=session_id,
        question="AI adoption in our customer operations",
    ))]
    done = next(event for event in events if event.get("type") == "done")
    assert "May I have your full name?" in done["answer"]
    assert done["metadata"]["appointment_booking"]["state"] == "collecting_details"


@pytest.mark.asyncio
async def test_natural_contact_variations_recognition(db_session):
    """Verify variations like 'Can I get on a call with Nav?' and 'I need to speak to him'

    trigger appointment confirmation, while general questions do not.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # "Can I get on a call with Nav?"
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="Can I get on a call with Nav?"
    ))
    assert ("Would you like me to help you book an appointment with Nav" in r1.answer
            or "Would you like to book an appointment with Nav" in r1.answer)

    # "I need to speak to him."
    r2 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I need to speak to him."
    ))
    assert ("Would you like me to help you book an appointment with Nav" in r2.answer
            or "Would you like to book an appointment with Nav" in r2.answer)

    # General question about Nav does NOT trigger appointment booking
    with patch.object(orchestrator, "_retrieve") as mock_ret, \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        from app.retrieval.schemas import RetrievalResult
        from app.response.schemas import ResponseGenerationResult
        from app.response_validation.schemas import ValidationResult, ValidationStatus
        mock_ret.return_value = RetrievalResult(query="Nav background", evidence=[], total_found=0)
        mock_gen.return_value = ResponseGenerationResult(response="Nav is an enterprise AI strategist.", model="gpt-4o-mini", finish_reason="stop")
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS)

        r3 = await orchestrator.answer(QARequest(
            session_id=sess_id,
            question="What is Nav's background?"
        ))
        assert "Would you like to book an appointment" not in r3.answer
        assert "Would you like me to help you book" not in r3.answer
