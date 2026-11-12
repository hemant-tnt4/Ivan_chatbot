"""Deterministic chat routing for persisted email OTP verification."""

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.booking.email_otp import EmailOTPError
from app.booking.service import AppointmentBookingService
from app.db.models import AppointmentModel
from app.conversation.guest_sessions import GuestSession
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAResponse, QAPipelineMetadata, QAStatus


def _chat_state(question, booking, *, metadata=None, recent_messages=None):
    context = SimpleNamespace(
        conversation_id=str(booking.conversation_id),
        session_id="opaque-session",
        metadata=dict(metadata or {}),
        recent_messages=list(recent_messages or []),
    )
    session = MagicMock()
    result = MagicMock()
    result.scalars.return_value.first.return_value = booking
    session.execute = AsyncMock(return_value=result)
    orchestrator = ConversationQAOrchestrator(session)
    orchestrator._persist_conversation = AsyncMock()
    request = SimpleNamespace(question=question)
    guest = GuestSession("opaque-session", "session-hash", False)
    return orchestrator, request, context, guest


@pytest.mark.asyncio
async def test_chat_otp_success_persists_verification_and_resumes_at_next_missing_field(monkeypatch):
    booking = SimpleNamespace(id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="User@example.com", issue="AI strategy")
    orchestrator, request, context, guest = _chat_state(" 004281 ", booking, metadata={"email_verification_pending": True})
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=SimpleNamespace(
        verified_at=None, expires_at=datetime.now(timezone.utc) + timedelta(minutes=3)
    ))
    service.verify_for_appointment = AsyncMock()
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)
    calendar = AsyncMock()
    monkeypatch.setattr("app.booking.service.AppointmentBookingService.get_availability", calendar)
    continue_after_verification = AsyncMock(return_value=(
        "Email verified ✓ May I have your full name?",
        {"state": "collecting_details", "missing_fields": ["name"]},
    ))
    monkeypatch.setattr(
        AppointmentBookingService,
        "continue_after_verification",
        continue_after_verification,
    )

    response = await orchestrator._handle_chat_email_otp(request, context, guest, QAPipelineMetadata())

    assert "email verified" in response.answer.lower()
    assert "May I have your full name?" in response.answer
    assert response.metadata["appointment_booking"]["state"] == "collecting_details"
    service.verify_for_appointment.assert_awaited_once_with("opaque-session", booking.id, booking.email, "004281")
    calendar.assert_not_awaited()
    orchestrator._persist_conversation.assert_awaited_once()
    persisted_user_message = orchestrator._persist_conversation.await_args.args[1]
    assert "004281" not in persisted_user_message
    persisted_metadata = orchestrator._persist_conversation.await_args.kwargs["metadata"]
    assert persisted_metadata["booking_confirmation_state"] is None
    assert persisted_metadata["email_verification_pending"] is None
    continue_after_verification.assert_awaited_once_with(
        booking.id, uuid.UUID(context.conversation_id)
    )


@pytest.mark.asyncio
async def test_stale_pending_marker_does_not_intercept_verified_availability_confirmation(monkeypatch):
    booking = SimpleNamespace(
        id=uuid.uuid4(), conversation_id=uuid.uuid4(),
        email="user@example.com", issue="AI strategy",
    )
    orchestrator, request, context, guest = _chat_state(
        "sure",
        booking,
        metadata={
            "email_verification_pending": True,
            "booking_confirmation_state": "PENDING_AVAILABILITY_CONFIRMATION",
            "awaiting_booking_slot": "availability_confirmation",
            "pending_appointment_offer": {
                "topic": "AI strategy", "purpose": "availability_confirmation"
            },
        },
    )
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=SimpleNamespace(
        verified_at=datetime.now(timezone.utc),
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=3),
    ))
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._handle_chat_email_otp(
        request, context, guest, QAPipelineMetadata()
    )

    assert response is None
    orchestrator._persist_conversation.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "message"), [
    ("code_invalid", "incorrect"),
    ("code_expired", "expired"),
    ("attempts_exceeded", "too many incorrect attempts"),
])
async def test_chat_otp_errors_allow_safe_retry_or_resend(monkeypatch, code, message):
    booking = SimpleNamespace(id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="user@example.com", issue="AI strategy")
    orchestrator, request, context, guest = _chat_state("123456", booking, metadata={"email_verification_pending": True})
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=SimpleNamespace(
        verified_at=None, expires_at=datetime.now(timezone.utc) + timedelta(minutes=3)
    ))
    service.verify_for_appointment = AsyncMock(side_effect=EmailOTPError(code, "service error"))
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._handle_chat_email_otp(request, context, guest, QAPipelineMetadata())

    assert message in response.answer.lower()
    assert response.metadata["appointment_booking"]["state"] == "email_verification_pending"
    assert "123456" not in orchestrator._persist_conversation.await_args.args[1]
    if code == "code_expired":
        assert response.answer == orchestrator.CHAT_OTP_EXPIRED_RESEND_CONFIRMATION


@pytest.mark.asyncio
async def test_bare_six_digit_message_without_persisted_pending_verification_is_ordinary_chat(monkeypatch):
    booking = SimpleNamespace(id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="user@example.com", issue="AI strategy")
    orchestrator, request, context, guest = _chat_state("123456", booking)
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=None)
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._handle_chat_email_otp(request, context, guest, QAPipelineMetadata())

    assert response is None
    service.verify_for_appointment.assert_not_called()
    orchestrator._persist_conversation.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicit_otp_without_matching_pending_state_is_rejected_without_guessing(monkeypatch):
    booking = SimpleNamespace(id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="user@example.com", issue="AI strategy")
    orchestrator, request, context, guest = _chat_state("OTP: 123456", booking)
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=None)
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._handle_chat_email_otp(request, context, guest, QAPipelineMetadata())

    assert "couldn't match" in response.answer.lower()
    service.verify_for_appointment.assert_not_called()
    assert "123456" not in orchestrator._persist_conversation.await_args.args[1]


@pytest.mark.asyncio
async def test_resend_uses_same_session_appointment_and_email(monkeypatch):
    booking = SimpleNamespace(id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="user@example.com", issue="AI strategy")
    orchestrator, request, context, guest = _chat_state("Please resend the code", booking, metadata={"email_verification_pending": True})
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=SimpleNamespace(
        verified_at=None, expires_at=datetime.now(timezone.utc) + timedelta(minutes=3)
    ))
    service.send_for_appointment = AsyncMock()
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._handle_chat_email_otp(request, context, guest, QAPipelineMetadata())

    assert "provider accepted a request for a new 6-digit code" in response.answer.lower()
    service.send_for_appointment.assert_awaited_once_with(
        "opaque-session", booking.id, booking.email, resend=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer", ["Yes", "yeah!", "Sure", "OK", "go ahead", "please do", "yes please"]
)
async def test_affirmative_to_exact_expired_code_question_resends_for_bound_appointment(monkeypatch, answer):
    booking = SimpleNamespace(
        id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="user@example.com", issue="AI strategy"
    )
    orchestrator, request, context, guest = _chat_state(
        answer,
        booking,
        metadata={"email_verification_pending": True},
        recent_messages=[SimpleNamespace(
            role="assistant", content=ConversationQAOrchestrator.CHAT_OTP_EXPIRED_RESEND_CONFIRMATION
        )],
    )
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=SimpleNamespace(
        verified_at=None, expires_at=datetime.now(timezone.utc) - timedelta(seconds=1)
    ))
    service.send_for_appointment = AsyncMock()
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._handle_chat_email_otp(request, context, guest, QAPipelineMetadata())

    assert "provider accepted a request for a new 6-digit code" in response.answer.lower()
    service.get_verification_for_appointment.assert_awaited_once_with(
        guest.session_id, booking.id, booking.email
    )
    service.send_for_appointment.assert_awaited_once_with(
        guest.session_id, booking.id, booking.email, resend=True
    )


@pytest.mark.asyncio
async def test_negative_to_exact_expired_code_question_declines_without_resending(monkeypatch):
    booking = SimpleNamespace(
        id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="user@example.com", issue="AI strategy"
    )
    orchestrator, request, context, guest = _chat_state(
        "No thanks",
        booking,
        metadata={"email_verification_pending": True},
        recent_messages=[SimpleNamespace(
            role="assistant", content=ConversationQAOrchestrator.CHAT_OTP_EXPIRED_RESEND_CONFIRMATION
        )],
    )
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=SimpleNamespace(
        verified_at=None, expires_at=datetime.now(timezone.utc) - timedelta(seconds=1)
    ))
    service.send_for_appointment = AsyncMock()
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._handle_chat_email_otp(request, context, guest, QAPipelineMetadata())

    assert "won't send a new code" in response.answer.lower()
    service.send_for_appointment.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_expired_code_confirmation_uses_same_guarded_handler_in_unary_and_streaming(monkeypatch, streaming):
    booking = SimpleNamespace(
        id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="user@example.com", issue="AI strategy"
    )
    orchestrator, _, context, guest = _chat_state(
        "Yes",
        booking,
        metadata={"email_verification_pending": True},
        recent_messages=[SimpleNamespace(
            role="assistant", content=ConversationQAOrchestrator.CHAT_OTP_EXPIRED_RESEND_CONFIRMATION
        )],
    )
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=SimpleNamespace(
        verified_at=None, expires_at=datetime.now(timezone.utc) - timedelta(seconds=1)
    ))
    service.send_for_appointment = AsyncMock()
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)
    orchestrator.guest_session_service.resolve = AsyncMock(return_value=guest)
    orchestrator._load_conversation_context = AsyncMock(return_value=context)

    request = QARequest(
        question="Yes", conversation_id=context.conversation_id, session_id=guest.session_id
    )
    if streaming:
        events = [event async for event in orchestrator.answer_stream(request)]
        answer = events[-1]["answer"]
        assert events[0] == {"type": "token", "token": answer}
    else:
        response = await orchestrator.answer(request)
        answer = response.answer

    assert "provider accepted a request for a new 6-digit code" in answer.lower()
    service.send_for_appointment.assert_awaited_once_with(
        guest.session_id, booking.id, booking.email, resend=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state", ["no_prompt", "wrong_role", "no_pending_marker", "unexpired", "verified", "missing_record"]
)
async def test_short_affirmative_does_not_resend_without_valid_expired_confirmation_state(monkeypatch, state):
    booking = SimpleNamespace(
        id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="user@example.com", issue="AI strategy"
    )
    recent_messages = []
    if state != "no_prompt":
        recent_messages = [SimpleNamespace(
            role="user" if state == "wrong_role" else "assistant",
            content=ConversationQAOrchestrator.CHAT_OTP_EXPIRED_RESEND_CONFIRMATION,
        )]
    metadata = {"email_verification_pending": state != "no_pending_marker"}
    orchestrator, request, context, guest = _chat_state(
        "Yes", booking, metadata=metadata, recent_messages=recent_messages
    )
    expiry = (
        datetime.now(timezone.utc) + timedelta(minutes=1)
        if state == "unexpired"
        else datetime.now(timezone.utc) - timedelta(seconds=1)
    )
    verification = None if state == "missing_record" else SimpleNamespace(
        verified_at=datetime.now(timezone.utc) if state == "verified" else None,
        expires_at=expiry,
    )
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=verification)
    service.send_for_appointment = AsyncMock()
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._handle_chat_email_otp(request, context, guest, QAPipelineMetadata())

    if state in {"no_prompt", "wrong_role"}:
        # Existing pending-verification behavior still asks the user for the code.
        assert "enter the 6-digit code" in response.answer.lower()
    else:
        assert response is None
    service.send_for_appointment.assert_not_awaited()


def test_exact_email_authorization_response_is_routed_even_if_legacy_state_is_generic():
    assert ConversationQAOrchestrator._is_email_verification_gate_result(
        "Verify the appointment email address before continuing.",
        {"state": "invalid_request"},
    )
    assert not ConversationQAOrchestrator._is_email_verification_gate_result(
        "Please provide a valid email address.",
        {"state": "invalid_request"},
    )


@pytest.mark.asyncio
async def test_bot_only_requests_code_after_email_provider_accepts_delivery(monkeypatch):
    booking = SimpleNamespace(id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="user@example.com", issue="AI strategy")
    orchestrator, request, context, guest = _chat_state("sure", booking)
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=None)
    service.send_for_appointment = AsyncMock()
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._begin_chat_email_verification(
        booking, request, context, guest, {}, QAPipelineMetadata()
    )

    assert "enter it here" in response.answer.lower()
    assert "user@example.com" in response.answer.lower()
    service.send_for_appointment.assert_awaited_once_with(
        guest.session_id, booking.id, booking.email, resend=False
    )
    assert orchestrator._persist_conversation.await_args.kwargs["metadata"]["email_verification_pending"] is True


@pytest.mark.asyncio
async def test_already_verified_email_resumes_booking_without_resending(monkeypatch):
    booking = SimpleNamespace(id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="user@example.com", issue="AI strategy")
    orchestrator, request, context, guest = _chat_state("sure", booking)
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=SimpleNamespace(
        verified_at=datetime.now(timezone.utc), expires_at=datetime.now(timezone.utc) + timedelta(minutes=3)
    ))
    service.send_for_appointment = AsyncMock()
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)
    continue_after_verification = AsyncMock(return_value=(
        "currently available times are listed below",
        {"state": "slots_shown", "missing_fields": []},
    ))
    monkeypatch.setattr(
        AppointmentBookingService,
        "continue_after_verification",
        continue_after_verification,
    )

    response = await orchestrator._begin_chat_email_verification(
        booking, request, context, guest, {}, QAPipelineMetadata()
    )

    assert "currently available times" in response.answer.lower()
    assert "would you like" not in response.answer.lower()
    assert response.metadata["appointment_booking"]["state"] == "slots_shown"
    service.send_for_appointment.assert_not_awaited()


@pytest.mark.asyncio
async def test_delivery_failure_does_not_ask_for_code_or_mark_verification_pending(monkeypatch):
    booking = SimpleNamespace(id=uuid.uuid4(), conversation_id=uuid.uuid4(), email="user@example.com", issue="AI strategy")
    orchestrator, request, context, guest = _chat_state("sure", booking)
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=None)
    service.send_for_appointment = AsyncMock(side_effect=EmailOTPError("email_unavailable", "not accepted", 503))
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._begin_chat_email_verification(
        booking, request, context, guest, {"email_verification_pending": True}, QAPipelineMetadata()
    )

    assert "couldn't send" in response.answer.lower()
    assert "six-digit code" not in response.answer.lower()
    saved_metadata = orchestrator._persist_conversation.await_args.kwargs["metadata"]
    assert saved_metadata["email_verification_pending"] is None
    assert response.metadata["appointment_booking"]["state"] == "email_verification_delivery_failed"


@pytest.mark.asyncio
async def test_changed_booking_email_sends_code_to_current_email(monkeypatch):
    booking = SimpleNamespace(
        id=uuid.uuid4(), conversation_id=uuid.uuid4(),
        email="new-address@example.com", issue="AI strategy",
    )
    orchestrator, request, context, guest = _chat_state(
        "new-address@example.com", booking
    )
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=None)
    service.send_for_appointment = AsyncMock()
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._begin_chat_email_verification(
        booking, request, context, guest, {}, QAPipelineMetadata()
    )

    assert "new-address@example.com" in response.answer
    service.get_verification_for_appointment.assert_awaited_once_with(
        guest.session_id, booking.id, "new-address@example.com"
    )
    service.send_for_appointment.assert_awaited_once_with(
        guest.session_id, booking.id, "new-address@example.com", resend=False
    )


@pytest.mark.asyncio
async def test_unary_and_streaming_chat_both_dispatch_to_chat_otp_handler():
    orchestrator = ConversationQAOrchestrator(MagicMock())
    guest = GuestSession("opaque-session", "session-hash", False)
    context = SimpleNamespace(conversation_id=str(uuid.uuid4()), session_id=guest.session_id)
    orchestrator.guest_session_service.resolve = AsyncMock(return_value=guest)
    orchestrator._load_conversation_context = AsyncMock(return_value=context)
    otp_response = QAResponse(
        answer="Your email is verified. Would you like me to check available times?",
        status=QAStatus.SUCCESS,
        conversation_id=context.conversation_id,
        session_id=guest.session_id,
    )
    orchestrator._handle_chat_email_otp = AsyncMock(return_value=otp_response)
    request = QARequest(question="004281", session_id=guest.session_id)

    unary = await orchestrator.answer(request)
    stream = [event async for event in orchestrator.answer_stream(request)]

    assert unary.answer == stream[-1]["answer"]
    assert stream[0] == {"type": "token", "token": unary.answer}
    assert orchestrator._handle_chat_email_otp.await_count == 2


@pytest.mark.asyncio
async def test_streaming_affirmative_confirmation_sends_otp_for_exact_pending_appointment(monkeypatch):
    conversation_id = uuid.uuid4()
    booking = SimpleNamespace(
        id=uuid.uuid4(), conversation_id=conversation_id, status="pending",
        email="user@example.com", name="Ada Example", phone="+14155552671",
        company_name="Example Co", issue="AI strategy",
    )
    context = SimpleNamespace(
        conversation_id=str(conversation_id), session_id="opaque-session",
        contact_id=None, user_id=None,
        metadata={
            "booking_confirmation_state": "PENDING_AVAILABILITY_CONFIRMATION",
            "awaiting_booking_slot": "availability_confirmation",
            "pending_appointment_offer": {"topic": "AI strategy", "purpose": "availability_confirmation"},
            "lead_intent_state": "HIGH_INTENT",
        },
        recent_messages=[SimpleNamespace(role="assistant", content="Would you like me to check the currently available appointment times now?")],
    )
    guest = GuestSession("opaque-session", "session-hash", False)
    orchestrator = ConversationQAOrchestrator(MagicMock())
    orchestrator.guest_session_service.resolve = AsyncMock(return_value=guest)
    orchestrator._load_conversation_context = AsyncMock(return_value=context)
    orchestrator._handle_chat_email_otp = AsyncMock(return_value=None)
    orchestrator.context_manager.process_user_turn = AsyncMock(return_value=[])
    orchestrator.fact_ledger_service.get_facts_for_conversation = AsyncMock(return_value=[])
    orchestrator.user_memory_service.remember_from_message = AsyncMock(return_value={
        "name": booking.name, "email": booking.email, "phone": booking.phone,
        "company_name": booking.company_name, "issue": booking.issue,
    })
    orchestrator._persist_conversation = AsyncMock()

    db_result = MagicMock()
    db_result.scalars.return_value.first.return_value = booking
    orchestrator.session.execute = AsyncMock(return_value=db_result)
    monkeypatch.setattr(
        AppointmentBookingService,
        "handle_chat_turn",
        AsyncMock(return_value=(
            "Verify the appointment email address before continuing.",
            {"state": "invalid_request", "booking_id": str(booking.id)},
        )),
    )
    otp_service = MagicMock()
    otp_service.get_verification_for_appointment = AsyncMock(return_value=None)
    otp_service.send_for_appointment = AsyncMock()
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: otp_service)

    events = [event async for event in orchestrator.answer_stream(
        QARequest(question="Sure", conversation_id=str(conversation_id), session_id=guest.session_id)
    )]

    assert events[0]["type"] == "token"
    assert "provider accepted a request for a 6-digit code" in events[0]["token"].lower()
    assert "Verify the appointment email address before continuing" not in events[0]["token"]
    assert events[-1]["type"] == "done"
    assert events[-1]["metadata"]["appointment_booking"]["booking_id"] == str(booking.id)
    otp_service.send_for_appointment.assert_awaited_once_with(
        guest.session_id, booking.id, booking.email, resend=False
    )
    assert orchestrator.session.execute.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_explicit_booking_with_memory_hydrated_details_routes_gate_to_otp(monkeypatch, streaming):
    conversation_id = uuid.uuid4()
    booking = SimpleNamespace(
        id=uuid.uuid4(), conversation_id=conversation_id, status="pending",
        email="user@example.com", issue="AI strategy",
    )
    guest = GuestSession("opaque-session", "session-hash", False)
    context = SimpleNamespace(
        conversation_id=str(conversation_id), session_id=guest.session_id,
        contact_id=None, user_id=None,
        metadata={},
        recent_messages=[],
    )
    orchestrator = ConversationQAOrchestrator(MagicMock())
    orchestrator.guest_session_service.resolve = AsyncMock(return_value=guest)
    orchestrator._load_conversation_context = AsyncMock(return_value=context)
    orchestrator.context_manager.process_user_turn = AsyncMock(return_value=[])
    orchestrator.fact_ledger_service.get_facts_for_conversation = AsyncMock(return_value=[])
    hydrated_details = {"email": booking.email, "issue": booking.issue}
    orchestrator.user_memory_service.remember_from_message = AsyncMock(return_value=hydrated_details)
    orchestrator._persist_conversation = AsyncMock()

    no_booking_result = MagicMock()
    no_booking_result.scalars.return_value.first.return_value = None
    pending_booking_result = MagicMock()
    pending_booking_result.scalars.return_value.first.return_value = booking
    orchestrator.session.execute = AsyncMock(
        side_effect=[no_booking_result, pending_booking_result]
    )
    handle_turn = AsyncMock(return_value=(
        "Verify the appointment email address before continuing.",
        {"state": "email_verification_required", "booking_id": str(booking.id)},
    ))
    monkeypatch.setattr(AppointmentBookingService, "handle_chat_turn", handle_turn)

    otp_service = MagicMock()
    otp_service.get_verification_for_appointment = AsyncMock(return_value=None)
    otp_service.send_for_appointment = AsyncMock()
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: otp_service)

    request = QARequest(
        question="I want to book an appointment with Nav",
        conversation_id=str(conversation_id),
        session_id=guest.session_id,
    )
    if streaming:
        events = [event async for event in orchestrator.answer_stream(request)]
        answer = events[-1]["answer"]
        assert events[0] == {"type": "token", "token": answer}
        assert events[-1]["type"] == "done"
    else:
        response = await orchestrator.answer(request)
        answer = response.answer
        assert response.metadata["appointment_booking"]["booking_id"] == str(booking.id)

    assert "provider accepted a request for a 6-digit code" in answer.lower()
    assert booking.email in answer
    assert "Verify the appointment email address before continuing" not in answer
    handle_turn.assert_awaited_once()
    assert handle_turn.await_args.kwargs["initial_details"]["email"] == booking.email
    otp_service.send_for_appointment.assert_awaited_once_with(
        guest.session_id, booking.id, booking.email, resend=False
    )


@pytest.mark.asyncio
async def test_bare_availability_affirmative_while_otp_pending_reminds_user_to_enter_code(monkeypatch):
    booking = SimpleNamespace(
        id=uuid.uuid4(), conversation_id=uuid.uuid4(),
        email="user@example.com", issue="AI strategy",
    )
    orchestrator, request, context, guest = _chat_state(
        "sure", booking, metadata={"email_verification_pending": True}
    )
    service = MagicMock()
    service.get_verification_for_appointment = AsyncMock(return_value=SimpleNamespace(
        verified_at=None,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=3),
    ))
    monkeypatch.setattr("app.orchestration.qa_orchestrator.EmailOTPService", lambda _: service)

    response = await orchestrator._handle_chat_email_otp(
        request, context, guest, QAPipelineMetadata()
    )

    assert "enter the 6-digit code" in response.answer.lower()
    service.verify_for_appointment.assert_not_called()


@pytest.mark.asyncio
async def test_email_gate_does_not_use_cancelled_or_unrelated_fallback_booking():
    conversation_id = uuid.uuid4()
    fallback = SimpleNamespace(
        id=uuid.uuid4(), conversation_id=conversation_id, status="pending",
    )
    cancelled = SimpleNamespace(
        id=uuid.uuid4(), conversation_id=conversation_id, status="cancelled",
    )
    session = MagicMock()
    result = MagicMock()
    result.scalars.return_value.first.return_value = cancelled
    session.execute = AsyncMock(return_value=result)
    orchestrator = ConversationQAOrchestrator(session)

    resolved = await orchestrator._resolve_pending_booking_for_email_verification(
        {"booking_id": str(cancelled.id)}, str(conversation_id), fallback
    )

    assert resolved is None
    session.execute.assert_awaited_once()
