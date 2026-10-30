"""Regression tests for Ivan's meeting reason normalization and booking resumption (Tests A - G)."""

import uuid
import pytest
from sqlalchemy import select

from app.booking.schemas import BookingStatus
from app.booking.service import AppointmentBookingService
from app.db.models import AppointmentModel
from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.schemas import IntentAnalysisInput, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.conversation.schemas import ConversationContext
from app.orchestration.schemas import QARequest, QAStatus


@pytest.mark.asyncio
async def test_a_initial_booking_normalizes_meeting_reason(db_session):
    """Test A: User states a booking request containing a clear meeting purpose.
    Verify natural wording and no duplicated booking-intent prefix."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    req = QARequest(
        session_id=sess_id,
        question="I want to book a meeting with Nav to discuss how to integrate AI into my business operations."
    )
    res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    assert "regarding I want to book" not in res.answer
    assert "regarding to arrange" not in res.answer
    assert "how to integrate AI into my business operations" in res.answer
    assert "full name" in res.answer.lower() or "name" in res.answer.lower()

    # Verify DB model issue is stored as clean normalized purpose
    conv_id = uuid.UUID(res.conversation_id)
    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(AppointmentModel.conversation_id == conv_id)
        .order_by(AppointmentModel.created_at.desc())
    )
    appt = appt_res.scalars().first()
    assert appt is not None
    assert appt.issue == "how to integrate AI into my business operations"


@pytest.mark.asyncio
async def test_b_recall_ai_goal_vs_operational_bottleneck(db_session):
    """Test B: User asks what business problem they mentioned.
    Verify Ivan recalls the AI-integration goal while acknowledging that no specific operational bottleneck was stated."""
    from app.response.schemas import ResponseGenerationResult

    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: Initial booking request with broad goal
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    conv_id = r1.conversation_id

    captured_requests = []
    discovery_response = (
        "We can figure that out together. You mentioned wanting to integrate AI into your business operations, "
        "but we haven't identified the specific operational problem or bottleneck yet. What takes the most time in your daily operations, "
        "or what tasks would you most like to improve?"
    )

    async def mock_generate(req):
        captured_requests.append(req)
        return ResponseGenerationResult(
            response=discovery_response,
            model="mock-model",
            finish_reason="stop"
        )

    orchestrator.response_generator.generate = mock_generate

    # Turn 2: User asks what business problem they mentioned
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="What business problem did I mention?"
    ))
    assert r2.status == QAStatus.SUCCESS
    ans = r2.answer.lower()
    # Recalls AI integration goal
    assert "integrate ai" in ans or "ai" in ans or "business operations" in ans
    # Acknowledges no specific problem/bottleneck has been identified yet
    assert (
        "specific" in ans
        or "bottleneck" in ans
        or "haven't" in ans
        or "have not" in ans
        or "not yet" in ans
        or "operational" in ans
        or "uncover" in ans
        or "identify" in ans
    )

    # Verify prompt builder included the conversation context with normalized goal and guideline
    assert len(captured_requests) == 1
    req = captured_requests[0]
    prompt_builder = orchestrator.response_generator.prompt_builder
    messages = prompt_builder.build(req)
    prompt_text = " ".join(m.content for m in messages)
    assert "how to integrate AI into my business operations" in prompt_text or "integrate AI" in prompt_text
    assert "BUSINESS PROBLEM DISCOVERY VS. BROAD GOAL GUIDELINE" in prompt_text


@pytest.mark.asyncio
async def test_c_privacy_refusal_respects_email_and_uses_normalized_reason(db_session):
    """Test C: User declines to share an email address.
    Verify the response is respectful, doesn't assume refusal to share a phone number,
    and uses the normalized meeting reason."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: Start booking with issue
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    conv_id = r1.conversation_id

    # Turn 2: Decline email
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I am not comfortable providing my email address."
    ))
    assert r2.status == QAStatus.SUCCESS
    assert "nav.thethi@navthethi.com" in r2.answer
    # Does NOT claim user refused phone number
    assert "your email or phone number" not in r2.answer.lower()
    assert "email address" in r2.answer.lower() or "personal details" in r2.answer.lower()
    # Uses normalized meeting reason
    assert "regarding I want to book" not in r2.answer
    assert "how to integrate AI into my business operations" in r2.answer


@pytest.mark.asyncio
async def test_d_booking_resumption_retains_normalized_reason(db_session):
    """Test D: After workflow closes, user explicitly requests another meeting.
    Verify booking resumes and retains the original normalized meeting reason."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: Initial booking
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    conv_id = r1.conversation_id

    # Turn 2: Decline email, workflow closes
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I'd rather not share my email."
    ))
    assert r2.status == QAStatus.SUCCESS

    # Turn 3: User explicitly resumes booking
    r3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="Book an appointment with Nav"
    ))
    assert r3.status == QAStatus.SUCCESS
    # Must NOT have malformed template duplication
    assert "regarding I want to book" not in r3.answer
    assert "regarding to arrange" not in r3.answer
    # Must preserve normalized reason
    assert "how to integrate AI into my business operations" in r3.answer

    # Verify DB has new pending appointment with retained normalized issue
    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(
            AppointmentModel.conversation_id == uuid.UUID(conv_id),
            AppointmentModel.status == BookingStatus.PENDING.value
        )
        .order_by(AppointmentModel.created_at.desc())
    )
    new_appt = appt_res.scalars().first()
    assert new_appt is not None
    assert new_appt.issue == "how to integrate AI into my business operations"


@pytest.mark.asyncio
async def test_e_repeated_refusal_after_resumption_is_clean(db_session):
    """Test E: User declines to share email address again after resuming booking.
    Verify direct-contact response does not include malformed wording or full original request."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # Turn 1: Initial booking
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    conv_id = r1.conversation_id

    # Turn 2: Decline email
    await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I won't give my email."
    ))

    # Turn 3: Resume booking
    await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I want to book a meeting with Nav"
    ))

    # Turn 4: Decline email again
    r4 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I prefer not to share my email address."
    ))
    assert r4.status == QAStatus.SUCCESS
    assert "nav.thethi@navthethi.com" in r4.answer
    assert "regarding I want to book" not in r4.answer
    assert "your email or phone number" not in r4.answer.lower()
    assert "how to integrate AI into my business operations" in r4.answer


@pytest.mark.asyncio
async def test_f_no_meeting_reason_asks_for_reason(db_session):
    """Test F: User requests a meeting without specifying a purpose.
    Verify the system asks for the reason rather than inventing one."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    req = QARequest(
        session_id=sess_id,
        question="Book an appointment with Nav."
    )
    res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    ans = res.answer.lower()
    # Must ask for the reason/topic of the meeting
    assert "reason" in ans or "topic" in ans or "challenge" in ans
    # Must not have invented an issue in DB
    conv_id = uuid.UUID(res.conversation_id)
    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(AppointmentModel.conversation_id == conv_id)
        .order_by(AppointmentModel.created_at.desc())
    )
    appt = appt_res.scalars().first()
    assert appt is not None
    assert appt.issue is None


@pytest.mark.asyncio
@pytest.mark.parametrize("user_input,expected_reason", [
    ("I'd like to schedule an appointment to talk about legacy database migration", "legacy database migration"),
    ("Can I book a meeting regarding enterprise AI agent governance?", "enterprise AI agent governance"),
    ("I need a meeting with Nav about scaling our data engineering team", "scaling our data engineering team"),
])
async def test_g_three_distinct_meeting_reasons_no_cross_contamination(db_session, user_input, expected_reason):
    """Test G: Test distinct purposes across conversations.
    Verify normalization preserves each purpose's meaning without cross-contamination."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    res = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question=user_input
    ))
    assert res.status == QAStatus.SUCCESS
    assert expected_reason in res.answer
    assert "regarding I" not in res.answer
    assert "regarding Can I" not in res.answer

    conv_id = uuid.UUID(res.conversation_id)
    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(AppointmentModel.conversation_id == conv_id)
        .order_by(AppointmentModel.created_at.desc())
    )
    appt = appt_res.scalars().first()
    assert appt is not None
    assert appt.issue == expected_reason


@pytest.mark.asyncio
async def test_resumption_after_refusal_with_changed_mind_and_proceed_query(db_session):
    """Reproduction Test: User says 'I've changed my mind. I'd like to book a meeting with Nav now,
    but I still don't want to share my email address. Can we proceed?'
    Verify renewed booking intent is recognized, intake is started with preserved issue,
    email requirement is explained, and not dismissed as no-active-booking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. User initiates a booking request with Nav and states purpose
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    conv_id = r1.conversation_id
    assert r1.status == QAStatus.SUCCESS

    # 2. User declines email and asks to stop
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I decline to provide an email address. Please cancel the booking workflow."
    ))
    assert r2.status == QAStatus.SUCCESS

    # 3. Reproduction input:
    r3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I've changed my mind. I'd like to book a meeting with Nav now, but I still don't want to share my email address. Can we proceed?"
    ))
    assert r3.status == QAStatus.SUCCESS
    # Must NOT treat as appointment-status query:
    assert "don't currently have an active appointment scheduled" not in r3.answer.lower()
    # Must explain that email is required to complete the booking
    assert "email" in r3.answer.lower()
    assert "required" in r3.answer.lower()
    # Must not claim the appointment is booked
    assert "booked" not in r3.answer.lower()
    assert "confirmed" not in r3.answer.lower()
    # Must preserve the original meeting purpose in the active booking intake in DB
    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(
            AppointmentModel.conversation_id == uuid.UUID(conv_id),
            AppointmentModel.status == BookingStatus.PENDING.value
        )
        .order_by(AppointmentModel.created_at.desc())
    )
    new_appt = appt_res.scalars().first()
    assert new_appt is not None
    assert new_appt.issue == "how to integrate AI into my business operations"


@pytest.mark.asyncio
async def test_resumption_after_refusal_with_changed_mind_without_mentioning_email(db_session):
    """Test resumption after refusal without mentioning email:
    User says 'I've changed my mind. I'd like to book a meeting with Nav now.'
    Verify renewed booking intake begins and retains original issue."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. User initiates booking request with Nav and states purpose
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    conv_id = r1.conversation_id
    assert r1.status == QAStatus.SUCCESS

    # 2. User declines email and asks to stop
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I decline to provide an email address. Please stop the booking."
    ))
    assert r2.status == QAStatus.SUCCESS

    # 3. User resumes booking with "I've changed my mind. I'd like to book a meeting with Nav now."
    r3 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I've changed my mind. I'd like to book a meeting with Nav now."
    ))
    assert r3.status == QAStatus.SUCCESS
    # Must NOT treat as appointment-status query
    assert "don't currently have an active appointment scheduled" not in r3.answer.lower()
    # Must transition to booking intake and ask for details
    assert ("details" in r3.answer.lower() or "name" in r3.answer.lower())
    assert "how to integrate AI into my business operations" in r3.answer
    # Must preserve the original meeting purpose in DB
    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(
            AppointmentModel.conversation_id == uuid.UUID(conv_id),
            AppointmentModel.status == BookingStatus.PENDING.value
        )
        .order_by(AppointmentModel.created_at.desc())
    )
    new_appt = appt_res.scalars().first()
    assert new_appt is not None
    assert new_appt.issue == "how to integrate AI into my business operations"


@pytest.mark.asyncio
async def test_streaming_resumption_after_refusal_with_changed_mind_and_proceed_query(db_session):
    """Test streaming path (answer_stream) consistency for reproduction input:
    User resumes booking after refusal asking if they can proceed without email."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. User initiates booking request with Nav and states purpose
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    conv_id = r1.conversation_id
    assert r1.status == QAStatus.SUCCESS

    # 2. User declines email and asks to stop
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I decline to provide an email address. Please stop the booking."
    ))
    assert r2.status == QAStatus.SUCCESS

    # 3. User resumes booking via answer_stream
    events = [
        event async for event in orchestrator.answer_stream(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="I've changed my mind. I'd like to book a meeting with Nav now, but I still don't want to share my email address. Can we proceed?"
        ))
    ]
    done_event = next((e for e in events if e.get("type") == "done"), None)
    assert done_event is not None
    assert done_event.get("status") == QAStatus.SUCCESS.value
    ans = done_event.get("answer", "")

    # Must NOT treat as appointment-status query
    assert "don't currently have an active appointment scheduled" not in ans.lower()
    # Must explain that email is required
    assert "email" in ans.lower()
    assert "required" in ans.lower()
    # Must not claim the appointment is booked
    assert "booked" not in ans.lower()
    assert "confirmed" not in ans.lower()
    # Must preserve the original meeting purpose in DB
    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(
            AppointmentModel.conversation_id == uuid.UUID(conv_id),
            AppointmentModel.status == BookingStatus.PENDING.value
        )
        .order_by(AppointmentModel.created_at.desc())
    )
    new_appt = appt_res.scalars().first()
    assert new_appt is not None
    assert new_appt.issue == "how to integrate AI into my business operations"


@pytest.mark.asyncio
async def test_streaming_resumption_after_refusal_with_changed_mind_without_mentioning_email(db_session):
    """Test streaming path (answer_stream) consistency:
    User resumes booking after refusal without mentioning email."""
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    # 1. User initiates booking request with Nav and states purpose
    r1 = await orchestrator.answer(QARequest(
        session_id=sess_id,
        question="I want to book a meeting with Nav to discuss how to integrate AI into my business operations."
    ))
    conv_id = r1.conversation_id
    assert r1.status == QAStatus.SUCCESS

    # 2. User declines email and asks to stop
    r2 = await orchestrator.answer(QARequest(
        conversation_id=conv_id,
        session_id=sess_id,
        question="I decline to provide an email address. Please stop the booking."
    ))
    assert r2.status == QAStatus.SUCCESS

    # 3. User resumes booking via answer_stream
    events = [
        event async for event in orchestrator.answer_stream(QARequest(
            conversation_id=conv_id,
            session_id=sess_id,
            question="I've changed my mind. I'd like to book a meeting with Nav now."
        ))
    ]
    done_event = next((e for e in events if e.get("type") == "done"), None)
    assert done_event is not None
    assert done_event.get("status") == QAStatus.SUCCESS.value
    ans = done_event.get("answer", "")

    # Must NOT treat as appointment-status query
    assert "don't currently have an active appointment scheduled" not in ans.lower()
    # Must transition to booking intake and ask for details with preserved meeting purpose
    assert ("details" in ans.lower() or "name" in ans.lower())
    assert "how to integrate AI into my business operations" in ans
    # Must preserve the original meeting purpose in DB
    appt_res = await db_session.execute(
        select(AppointmentModel)
        .where(
            AppointmentModel.conversation_id == uuid.UUID(conv_id),
            AppointmentModel.status == BookingStatus.PENDING.value
        )
        .order_by(AppointmentModel.created_at.desc())
    )
    new_appt = appt_res.scalars().first()
    assert new_appt is not None
    assert new_appt.issue == "how to integrate AI into my business operations"


