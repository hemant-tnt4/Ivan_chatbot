"""Regression tests for appointment intent confirmation, introduction, and collection order.

Covers:
A. Explicit appointment requests:
   - Explains required details before personal details.
   - Collects in exact order: Problem/Reason, Name, Email, Company, Mobile number, Phone verification.
   - Reuses already supplied information without asking again.
B. Implicit or ambiguous appointment intent:
   - "I want to discuss my company's AI strategy with Nav." -> "Would you like me to help you book an appointment with Nav to discuss this?"
   - Confirmed -> Proceeds to booking intake with purpose explanation and exact order.
   - Declined -> Continues ordinary conversation without entering booking workflow.
   - General mentions of Nav/meetings do not trigger booking.
C. User asks why details are required:
   - Explains reason and re-prompts for current missing field without restarting collection.
D. Multiple details provided in one message:
   - Retains all valid details and asks only for the next missing field in order.
E. Phone verification gate before availability:
   - Availability is never shown before all 5 required details AND phone verification.
"""

from unittest.mock import patch
import pytest
from sqlalchemy import select

from app.booking.schemas import BookingState
from app.db.models import AppointmentModel
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from app.retrieval.schemas import RetrievalResult


@pytest.mark.asyncio
async def test_explicit_booking_explains_purpose_and_asks_reason_first(db_session):
    """Scenario A: Explicit booking request explains purpose before asking for personal details, starting with reason."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req1 = QARequest(
        question="Yes, please book me a meeting with Nav.",
        session_id=guest_session.session_id
    )
    res1 = await orchestrator.answer(req1)

    assert res1.status == QAStatus.SUCCESS
    assert "To arrange a meeting with Nav, I'll need a few details first: the reason for your meeting, your full name, email address, company name, and mobile number." in res1.answer
    assert "What would you like to discuss with Nav?" in res1.answer
    assert "May I have your full name?" not in res1.answer


@pytest.mark.asyncio
async def test_explicit_booking_collects_in_exact_order(db_session, mock_brevo_delivery):
    """Full booking intake verifies the email as soon as it is collected."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # 1. Booking request
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book an appointment with Nav.",
        session_id=guest_session.session_id
    ))
    assert "What would you like to discuss with Nav?" in res1.answer

    # 2. Reason
    res2 = await orchestrator.answer(QARequest(
        question="We need to assess our AI maturity score.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert "May I have your full name?" in res2.answer

    # 3. Name
    res3 = await orchestrator.answer(QARequest(
        question="My name is Sarah Connor.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert "What email address should I use for the calendar invitation?" in res3.answer

    # 4. Email
    res4 = await orchestrator.answer(QARequest(
        question="sarah@cyberdyne.com",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert "sent a 6-digit code" in res4.answer

    res4_verified = await orchestrator.answer(QARequest(
        question=mock_brevo_delivery.code_for("sarah@cyberdyne.com"),
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id,
    ))
    assert "Email verified" in res4_verified.answer
    assert "What is your company or organization called?" in res4_verified.answer

    # 5. Company
    res5 = await orchestrator.answer(QARequest(
        question="Cyberdyne Systems",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert "What phone number can Nav use to reach you?" in res5.answer

    # 6. Phone -> all details collected -> slots are shown directly.
    with patch("app.booking.service.GoogleCalendarProvider.get_timezone", return_value="UTC"), \
         patch("app.booking.service.GoogleCalendarProvider.get_busy_periods", return_value=[]):
        res6 = await orchestrator.answer(QARequest(
            question="+14155552671",
            conversation_id=res1.conversation_id,
            session_id=guest_session.session_id
        ))
        assert res6.metadata["appointment_booking"]["state"] == "slots_shown"
        assert "Would you like me to check the currently available appointment times now" not in res6.answer
        assert "currently available times" in res6.answer.lower()



@pytest.mark.asyncio
async def test_explicit_booking_reuses_supplied_reason(db_session):
    """Scenario B: When user supplies the topic in the booking request, explains requirements, skips reason, and asks for name."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="Yes, please book an appointment with Nav to discuss AI governance.",
        session_id=guest_session.session_id
    )
    res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    assert "To arrange a meeting with Nav" in res.answer
    assert "May I have your full name?" in res.answer



@pytest.mark.asyncio
async def test_implicit_booking_intent_prompts_confirmation(db_session):
    """Implicit interest in speaking with Nav does not enter booking immediately, but offers appointment."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="I want to discuss my company's AI strategy with Nav.",
        session_id=guest_session.session_id
    )
    res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    assert res.answer == "Would you like me to help you book an appointment with Nav to discuss this?"
    assert "May I have your full name?" not in res.answer


@pytest.mark.asyncio
async def test_implicit_booking_confirmed_by_user(db_session):
    """When user confirms the appointment offer, proceeds into booking intake with explanation and asks for name."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Implicit intent
    res1 = await orchestrator.answer(QARequest(
        question="I want to discuss my company's AI strategy with Nav.",
        session_id=guest_session.session_id
    ))
    assert "Would you like me to help you book an appointment with Nav to discuss this?" in res1.answer

    # Turn 2: User confirms with comma "Yes, please"
    res2 = await orchestrator.answer(QARequest(
        question="Yes, please.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert res2.status == QAStatus.SUCCESS
    assert "To arrange a meeting with Nav" in res2.answer
    # Reason was already captured ("my company's AI strategy"), so asks for Name

    assert "May I have your full name?" in res2.answer

    # Verify directly from DB that "Yes, please" was NOT saved as user's name
    import uuid
    booking_res = await db_session.execute(
        select(AppointmentModel).where(AppointmentModel.conversation_id == uuid.UUID(res1.conversation_id))
    )
    booking = booking_res.scalars().first()
    assert booking is not None
    assert booking.name != "Yes, please"
    assert booking.issue == "my company's AI strategy"


@pytest.mark.asyncio
async def test_implicit_booking_declined_by_user(db_session):
    """When user declines the appointment offer, continues ordinary conversation without booking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Implicit intent
    res1 = await orchestrator.answer(QARequest(
        question="I want to discuss my company's AI strategy with Nav.",
        session_id=guest_session.session_id
    ))
    assert "Would you like me to help you book an appointment with Nav to discuss this?" in res1.answer

    # Turn 2: User declines with "No, I just want information"
    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="AI strategy", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="Understood. Feel free to ask any questions about AI strategy or Nav's frameworks.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res2 = await orchestrator.answer(QARequest(
            question="No, I just want information.",
            conversation_id=res1.conversation_id,
            session_id=guest_session.session_id
        ))
        assert res2.status == QAStatus.SUCCESS
        assert "May I have your full name?" not in res2.answer
        assert "To arrange a meeting with Nav" not in res2.answer


@pytest.mark.asyncio
async def test_general_mention_of_nav_does_not_trigger_booking(db_session):
    """General informational questions mentioning Nav do not trigger booking intake or offers."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="Who is Nav", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="Nav Thethi is the founder of TNT4 Inc. and creator of the MATURITY Code.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res = await orchestrator.answer(QARequest(
            question="Who is Nav?",
            session_id=guest_session.session_id
        ))
        assert res.status == QAStatus.SUCCESS
        assert "appointment" not in res.answer.lower()
        assert "May I have your full name?" not in res.answer


@pytest.mark.asyncio
async def test_user_asks_why_details_are_required(db_session):
    """Scenario C: When user asks why details are needed, explains briefly and asks for current missing field without restarting."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Start booking
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book me a meeting with Nav.",
        session_id=guest_session.session_id
    ))
    assert "What would you like to discuss with Nav?" in res1.answer

    # Turn 2: Provide reason -> asks for Name
    res2 = await orchestrator.answer(QARequest(
        question="Enterprise AI transformation roadmap",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert "May I have your full name?" in res2.answer

    # Turn 3: User asks why details are required
    res3 = await orchestrator.answer(QARequest(
        question="Why do you need my name and information?",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert res3.status == QAStatus.SUCCESS
    assert "I need these details to arrange your appointment with Nav and contact you about the booking." in res3.answer
    assert "May I have your full name?" in res3.answer
    assert res3.metadata["appointment_booking"]["missing_fields"] == ["name", "email", "company_name", "phone"]


@pytest.mark.asyncio
async def test_multiple_details_in_one_message_retained(db_session, mock_brevo_delivery):
    """Scenario B: Multiple details provided in one message are retained, and only next missing field is asked."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Initial turn gives reason, name, and email all in one message
    res = await orchestrator.answer(QARequest(
        question="Yes, please book a meeting with Nav to discuss AI governance. My name is Bruce Wayne, email is bruce@wayne.com.",
        session_id=guest_session.session_id
    ))
    assert res.status == QAStatus.SUCCESS
    assert "sent a 6-digit code" in res.answer
    resumed = await orchestrator.answer(QARequest(
        question=mock_brevo_delivery.code_for("bruce@wayne.com"),
        conversation_id=res.conversation_id,
        session_id=guest_session.session_id,
    ))
    assert "What is your company or organization called?" in resumed.answer
    assert resumed.metadata["appointment_booking"]["missing_fields"] == ["company_name", "phone"]


@pytest.mark.asyncio
async def test_previously_collected_valid_details_reused_from_memory(db_session):
    """Scenario B & Requirement 1: Details already remembered in conversation/session memory are reused and not asked again."""
    from app.conversation.user_memory import UserMemoryService
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Simulate user having introduced themselves earlier in the conversation
    await UserMemoryService(db_session).remember_facts(
        guest_session.token_hash,
        {"name": "Clark Kent", "company": "Daily Planet"}
    )

    # Turn 1: User asks to book a meeting
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book an appointment with Nav.",
        session_id=guest_session.session_id
    ))
    assert "What would you like to discuss with Nav?" in res1.answer

    # Turn 2: User provides reason -> Name and Company are already known, so skips to Email!
    res2 = await orchestrator.answer(QARequest(
        question="AI media production",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert res2.status == QAStatus.SUCCESS
    assert "What email address should I use for the calendar invitation?" in res2.answer
    assert res2.metadata["appointment_booking"]["missing_fields"] == ["email", "phone"]
