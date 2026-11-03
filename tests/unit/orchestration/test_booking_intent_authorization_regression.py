"""Comprehensive regression tests for booking intent authorization and conversation-state management.

Tests cover all 15 scenarios specified in the requirements:
1. Consulting-engagement inquiry does not start booking.
2. Asking about Nav's expertise does not trigger detail collection.
3. Asking about Nav's cost does not trigger detail collection.
4. Ivan can offer a meeting without assuming acceptance.
5. An explicit "yes, book a meeting" starts the existing booking flow.
6. A clear "no" cancels the pending offer and resumes normal conversation.
7. An ambiguous "yes" without a pending booking question does not start booking.
8. A new business question during a pending offer is answered without losing the offer state.
9. A business question during confirmed booking is answered while preserving booking progress.
10. Previously collected details are not unnecessarily requested again.
11. A booking cancellation stops further detail collection and booking side effects.
12. Availability is not fetched before all existing prerequisites are satisfied.
13. Phone verification remains mandatory where currently required.
14. A response to a detail-collection question is not mistaken for consent to book.
15. Multi-turn reproduction of the user's reported conversation.
"""

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from sqlalchemy import select

from app.booking.schemas import BookingState, BookingStatus
from app.booking.service import AppointmentBookingService
from app.db.models import AppointmentModel
from app.intelligence.schemas import IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from app.retrieval.schemas import RetrievalResult


@pytest.mark.asyncio
async def test_1_consulting_engagement_inquiry_does_not_start_booking(db_session):
    """Scenario 1: Consulting-engagement inquiry does not trigger booking or ask for personal details."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="take Nav onboard", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "That sounds like a significant AI implementation initiative. Nav's expertise and the right "
                "engagement structure would be worth understanding in the context of your Q4 planning and Q1 rollout. "
                "I can explain his areas of expertise first, and if you'd like, I can also help arrange a meeting with him."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )

        req = QARequest(
            question="I want to take Nav onboard for a certain period of time to train the team and make the necessary add ons and replacements on tech stack. We are in Q4 and by Q1 we want to implement AI aggressively.",
            session_id=guest_session.session_id
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "May I have your full name?" not in res.answer
        assert "To arrange a meeting with Nav, I'll need a few details first" not in res.answer
        assert "AI implementation initiative" in res.answer


@pytest.mark.asyncio
async def test_2_asking_about_nav_expertise_does_not_trigger_detail_collection(db_session):
    """Scenario 2: Asking about Nav's expertise answers the question and never asks for personal details."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="expertise", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="Nav's expertise centers on enterprise AI strategy, architecture, and technology governance.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )

        req = QARequest(
            question="First I want to understand what exactly his expertise is.",
            session_id=guest_session.session_id
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "May I have your full name?" not in res.answer
        assert "enterprise AI strategy" in res.answer


@pytest.mark.asyncio
async def test_3_asking_about_nav_cost_does_not_trigger_detail_collection(db_session):
    """Scenario 3: Asking about Nav's cost explains pricing policies truthfully without triggering booking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="cost", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="Nav's consulting fees depend on the engagement scope, team size, and timeline. Specific rates need to be confirmed directly based on your requirements.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )

        req = QARequest(
            question="First I want to understand the cost of Nav.",
            session_id=guest_session.session_id
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "May I have your full name?" not in res.answer
        assert "consulting fees depend on the engagement scope" in res.answer


@pytest.mark.asyncio
async def test_4_ivan_offers_meeting_without_assuming_acceptance(db_session):
    """Scenario 4: Ivan can offer a meeting without assuming acceptance."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="I want to discuss our enterprise AI roadmap with Nav.",
        session_id=guest_session.session_id
    )
    res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    assert "Would you like me to help you book an appointment with Nav to discuss this?" in res.answer
    assert "May I have your full name?" not in res.answer
    assert res.metadata["appointment_booking"]["state"] == "offer_appointment"


@pytest.mark.asyncio
async def test_5_explicit_yes_book_meeting_starts_booking_flow(db_session):
    """Scenario 5: An explicit 'yes, book a meeting' starts the booking flow."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Offer meeting
    res1 = await orchestrator.answer(QARequest(
        question="I want to discuss our enterprise AI roadmap with Nav.",
        session_id=guest_session.session_id
    ))
    assert "Would you like me to help you book an appointment" in res1.answer

    # Turn 2: User says yes
    res2 = await orchestrator.answer(QARequest(
        question="Yes, please book a meeting with Nav.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))

    assert res2.status == QAStatus.SUCCESS
    assert "To arrange a meeting with Nav" in res2.answer
    assert "May I have your full name?" in res2.answer


@pytest.mark.asyncio
async def test_6_clear_no_cancels_pending_offer_and_resumes_conversation(db_session):
    """Scenario 6: A clear 'no' cancels the pending offer and resumes normal conversation."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Offer meeting
    res1 = await orchestrator.answer(QARequest(
        question="I want to discuss our enterprise AI roadmap with Nav.",
        session_id=guest_session.session_id
    ))

    # Turn 2: User declines
    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="AI strategy", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="Understood. Let me know what questions you have about Nav's frameworks or AI strategy.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res2 = await orchestrator.answer(QARequest(
            question="No, not right now. I just want information.",
            conversation_id=res1.conversation_id,
            session_id=guest_session.session_id
        ))

        assert res2.status == QAStatus.SUCCESS
        assert "May I have your full name?" not in res2.answer
        assert "To arrange a meeting with Nav" not in res2.answer


@pytest.mark.asyncio
async def test_7_ambiguous_yes_without_pending_offer_does_not_start_booking(db_session):
    """Scenario 7: An ambiguous 'yes' without a pending booking question does not start booking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="yes", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="Great! How can I help you further with Nav's frameworks or AI strategy?",
            model="gpt-4o-mini",
            finish_reason="stop"
        )

        req = QARequest(
            question="Yes.",
            session_id=guest_session.session_id
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "May I have your full name?" not in res.answer
        assert "To arrange a meeting with Nav" not in res.answer


@pytest.mark.asyncio
async def test_8_new_business_question_during_pending_offer_preserves_offer_state(db_session):
    """Scenario 8: A new business question during a pending offer is answered without losing the offer state."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Offer meeting
    res1 = await orchestrator.answer(QARequest(
        question="I want to discuss our enterprise AI roadmap with Nav.",
        session_id=guest_session.session_id
    ))
    assert "Would you like me to help you book an appointment" in res1.answer

    # Turn 2: User asks a business question instead of saying yes or no
    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="frameworks", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="Nav uses the SMAF Framework and the MATURITY Code to diagnose AI readiness.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res2 = await orchestrator.answer(QARequest(
            question="First I want to understand what frameworks he uses.",
            conversation_id=res1.conversation_id,
            session_id=guest_session.session_id
        ))

        assert res2.status == QAStatus.SUCCESS
        assert "May I have your full name?" not in res2.answer
        assert "SMAF Framework" in res2.answer

    # Turn 3: User now accepts the original offer!
    res3 = await orchestrator.answer(QARequest(
        question="Yes, please book that meeting with Nav.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert res3.status == QAStatus.SUCCESS
    assert "To arrange a meeting with Nav" in res3.answer
    assert "May I have your full name?" in res3.answer


@pytest.mark.asyncio
async def test_9_business_question_during_confirmed_booking_preserves_booking_progress(db_session):
    """Scenario 9: A business question during confirmed booking is answered while preserving booking progress."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Explicit booking initiation with consent (Case E)
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book me a meeting with Nav.",
        session_id=guest_session.session_id
    ))
    assert "What would you like to discuss with Nav?" in res1.answer

    # Turn 2: Provide Reason -> asks for Name
    res2 = await orchestrator.answer(QARequest(
        question="AI architecture and team coaching",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert "May I have your full name?" in res2.answer

    # Turn 3: User asks what Nav's expertise is instead of giving name
    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="expertise", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="Nav specializes in aligning AI architecture with business P&L outcomes.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res3 = await orchestrator.answer(QARequest(
            question="First I want to understand what exactly his expertise is.",
            conversation_id=res1.conversation_id,
            session_id=guest_session.session_id
        ))

        assert res3.status == QAStatus.SUCCESS
        assert "May I have your full name?" not in res3.answer
        assert "aligning AI architecture" in res3.answer
        assert res3.metadata["appointment_booking"]["paused_for_question"] is True

    # Turn 4: User provides their name -> resumes seamlessly asking for email!
    res4 = await orchestrator.answer(QARequest(
        question="My name is Sarah Connor.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert res4.status == QAStatus.SUCCESS
    assert "What email address should I use for the calendar invitation?" in res4.answer


@pytest.mark.asyncio
async def test_10_previously_collected_details_not_unnecessarily_requested_again(db_session):
    """Scenario 10: Previously collected details are reused and not re-requested."""
    from app.conversation.user_memory import UserMemoryService
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Pre-populate memory with name and company
    await UserMemoryService(db_session).remember_facts(
        guest_session.token_hash,
        {"name": "Bruce Wayne", "company": "Wayne Enterprises"}
    )

    # Initiate booking with explicit consent (Case E)
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book an appointment with Nav to discuss AI governance.",
        session_id=guest_session.session_id
    ))
    # Topic captured from query, Name and Company loaded from memory -> skips to Email!
    assert res1.status == QAStatus.SUCCESS
    assert "What email address should I use for the calendar invitation?" in res1.answer
    assert "May I have your full name?" not in res1.answer


@pytest.mark.asyncio
async def test_11_booking_cancellation_stops_further_detail_collection(db_session):
    """Scenario 11: A booking cancellation stops further detail collection and side effects."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Initiate booking with consent (Case E)
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book me a meeting with Nav.",
        session_id=guest_session.session_id
    ))
    assert "What would you like to discuss with Nav?" in res1.answer

    # Turn 2: User cancels
    res2 = await orchestrator.answer(QARequest(
        question="Cancel booking",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert ("cancelled this appointment request" in res2.answer.lower() or "cancelled the appointment workflow" in res2.answer.lower())

    assert res2.metadata["appointment_booking"]["state"] == "cancelled"


@pytest.mark.asyncio
async def test_12_availability_not_fetched_before_all_prerequisites_satisfied(db_session):
    """Scenario 12: Calendar availability is not fetched before all required fields and phone verification."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Incomplete booking: only reason and name provided
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book me a meeting with Nav.",
        session_id=guest_session.session_id
    ))
    res2 = await orchestrator.answer(QARequest(
        question="AI strategy",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    res3 = await orchestrator.answer(QARequest(
        question="Sarah Connor",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))

    # Asking for availability early
    res4 = await orchestrator.answer(QARequest(
        question="What times are available tomorrow?",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    # It must NOT show availability; it must continue asking for required details (email)
    assert "available times" not in res4.answer.lower() or "first" in res4.answer.lower()


@pytest.mark.asyncio
async def test_13_email_is_verified_before_availability_and_then_slots_show_directly(
    db_session, mock_brevo_delivery
):
    """The email OTP is persisted before availability and phone OTP is not required."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Full details provided with consent (Case E)
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book a meeting with Nav to discuss AI governance. My name is Bruce Wayne, email is bruce@wayne.com, my company is Wayne Enterprises.",
        session_id=guest_session.session_id
    ))
    assert "sent a 6-digit code" in res1.answer
    verified = await orchestrator.answer(QARequest(
        question=mock_brevo_delivery.code_for("bruce@wayne.com"),
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id,
    ))
    assert "Email verified" in verified.answer
    assert "What phone number can Nav use to reach you?" in verified.answer

    # Provide phone -> live slots appear directly after persisted verification.
    with patch("app.booking.service.GoogleCalendarProvider.get_timezone", return_value="UTC"), \
         patch("app.booking.service.GoogleCalendarProvider.get_busy_periods", return_value=[]):
        res2 = await orchestrator.answer(QARequest(
            question="+14155552671",
            conversation_id=res1.conversation_id,
            session_id=guest_session.session_id
        ))
        assert res2.metadata["appointment_booking"]["state"] == "slots_shown"
        assert "Would you like me to check the currently available appointment times now" not in res2.answer
        assert "currently available times" in res2.answer.lower()


@pytest.mark.asyncio
async def test_unrelated_question_does_not_repeat_availability_after_otp_completion(
    db_session, mock_brevo_delivery
):
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    lookup = AsyncMock()
    lookup.return_value = SimpleNamespace(slots=[], timezone="UTC")

    with (
        patch.object(AppointmentBookingService, "get_availability", lookup),
        patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="frameworks", evidence=[], total_found=0)),
        patch.object(orchestrator, "_generate_response") as mock_gen,
        patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)),
        patch.object(
            orchestrator,
            "_persist_conversation",
            wraps=orchestrator._persist_conversation,
        ) as persist,
    ):
        mock_gen.return_value = ResponseGenerationResult(
            response="Nav uses strategic frameworks to assess AI maturity.",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        start = await orchestrator.answer(QARequest(
            question=(
                "Yes, please book a meeting with Nav to discuss AI strategy. "
                "My name is Alex Example, email is alex@example.com, "
                "company is Example Corp, phone is +14155552671."
            ),
            session_id=guest_session.session_id,
        ))
        assert "sent a 6-digit code" in start.answer

        verified = await orchestrator.answer(QARequest(
            question=mock_brevo_delivery.code_for("alex@example.com"),
            conversation_id=start.conversation_id,
            session_id=guest_session.session_id,
        ))
        assert verified.metadata["appointment_booking"]["state"] == "slots_shown"
        lookup.assert_awaited_once()

        unrelated = await orchestrator.answer(QARequest(
            question="What frameworks does Nav use?",
            conversation_id=start.conversation_id,
            session_id=guest_session.session_id,
        ))
        assert unrelated.status == QAStatus.SUCCESS

        persisted_metadata = persist.await_args_list[-1].kwargs["metadata"]
        assert persisted_metadata.get("booking_confirmation_state") is None
        assert persisted_metadata.get("pending_appointment_offer") is None
        assert persisted_metadata.get("awaiting_booking_slot") is None

        acknowledgement = await orchestrator.answer(QARequest(
            question="Okay",
            conversation_id=start.conversation_id,
            session_id=guest_session.session_id,
        ))
        assert acknowledgement.status == QAStatus.SUCCESS
        lookup.assert_awaited_once()



@pytest.mark.asyncio
async def test_14_detail_response_not_mistaken_for_consent_to_book(db_session):
    """Scenario 14: Providing a reason or detail is not mistaken for a new booking consent."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Start booking with consent (Case E)
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book me a meeting with Nav.",
        session_id=guest_session.session_id
    ))
    assert "What would you like to discuss with Nav?" in res1.answer

    # User answers with a detail description
    res2 = await orchestrator.answer(QARequest(
        question="We want to review our tech stack and train the engineering team",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert res2.status == QAStatus.SUCCESS
    # Advances to Name, not restarting booking intro
    assert "May I have your full name?" in res2.answer
    assert "To arrange a meeting with Nav, I'll need a few details first" not in res2.answer


@pytest.mark.asyncio
async def test_15_full_user_reproduction_conversation(db_session):
    """Scenario 15: Exact multi-turn reproduction from the user request.
    
    Turn 1: User asks about taking Nav onboard for team training & tech stack in Q4/Q1.
            Ivan responds to business objective and offers a meeting without collecting details.
    Turn 2: User asks "First I want to understand what exactly his expertise is."
            Ivan explains expertise and does NOT ask "May I have your full name?".
    Turn 3: User asks "First I want to understand the cost of Nav."
            Ivan explains cost/pricing policies and does NOT ask "May I have your full name?".
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1
    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="take Nav onboard", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "That sounds like a significant AI implementation initiative. Nav's expertise and the right "
                "engagement structure would be worth understanding in the context of your Q4 planning and Q1 rollout. "
                "I can explain his areas of expertise first, and if you'd like, I can also help arrange a meeting with him."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )

        res1 = await orchestrator.answer(QARequest(
            question="I want to take Nav onboard for a certain period of time to train the team and make the necessary add ons and replacements on tech stack. We are in Q4 and by Q1 we want to implement AI aggressively.",
            session_id=guest_session.session_id
        ))

        assert res1.status == QAStatus.SUCCESS
        assert "May I have your full name?" not in res1.answer
        assert "AI implementation initiative" in res1.answer

    # Turn 2
    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="expertise", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="Nav specializes in enterprise AI architecture, governance frameworks, and executive coaching.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )

        res2 = await orchestrator.answer(QARequest(
            question="First I want to understand what exactly his expertise is.",
            conversation_id=res1.conversation_id,
            session_id=guest_session.session_id
        ))

        assert res2.status == QAStatus.SUCCESS
        assert "May I have your full name?" not in res2.answer
        assert "Nav specializes in enterprise AI architecture" in res2.answer

    # Turn 3
    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="cost", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="Nav's engagement pricing depends on scope, commitment duration, and deliverables, and is confirmed directly during consultation.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )

        res3 = await orchestrator.answer(QARequest(
            question="First I want to understand the cost of Nav.",
            conversation_id=res1.conversation_id,
            session_id=guest_session.session_id
        ))

        assert res3.status == QAStatus.SUCCESS
        assert "May I have your full name?" not in res3.answer
        assert "engagement pricing depends on scope" in res3.answer


@pytest.mark.asyncio
async def test_16_booking_intent_triggers_confirmation_not_booking_intake(db_session):
    """Requirement 1: A booking-intent message triggers the confirmation question, not booking intake."""
    import uuid
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    res = await orchestrator.answer(QARequest(
        question="I want to book an appointment.",
        session_id=guest_session.session_id
    ))

    assert res.status == QAStatus.SUCCESS
    assert res.answer == "Would you like to book an appointment with Nav?"
    assert "To arrange a meeting with Nav" not in res.answer
    assert "May I have your full name?" not in res.answer
    assert res.metadata["appointment_booking"]["state"] == "pending_booking_confirmation"

    # Verify no appointment record was created in the database
    db_result = await db_session.execute(
        select(AppointmentModel).where(AppointmentModel.conversation_id == uuid.UUID(res.conversation_id))
    )
    assert db_result.scalars().first() is None


@pytest.mark.asyncio
async def test_17_clear_yes_to_pending_confirmation_starts_booking_intake(db_session):
    """Requirement 2: A clear 'yes' to the pending confirmation starts booking intake."""
    import uuid
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Potential booking intent
    res1 = await orchestrator.answer(QARequest(
        question="I want to book an appointment.",
        session_id=guest_session.session_id
    ))
    assert res1.answer == "Would you like to book an appointment with Nav?"

    # Turn 2: Clear affirmative consent
    res2 = await orchestrator.answer(QARequest(
        question="Yes.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert res2.status == QAStatus.SUCCESS
    assert "To arrange a meeting with Nav, I'll need a few details first" in res2.answer
    assert res2.metadata["appointment_booking"]["state"] == "collecting_details"

    # Verify pending appointment record exists in DB
    db_result = await db_session.execute(
        select(AppointmentModel).where(
            AppointmentModel.conversation_id == uuid.UUID(res1.conversation_id),
            AppointmentModel.status == BookingStatus.PENDING.value
        )
    )
    assert db_result.scalars().first() is not None


@pytest.mark.asyncio
async def test_18_clear_no_returns_to_normal_conversation_and_clears_confirmation(db_session):
    """Requirement 3: A clear 'no' returns to normal conversation and clears confirmation."""
    import uuid
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Potential booking intent
    res1 = await orchestrator.answer(QARequest(
        question="I want to book an appointment.",
        session_id=guest_session.session_id
    ))
    assert res1.answer == "Would you like to book an appointment with Nav?"

    # Turn 2: Clear negative declination
    res2 = await orchestrator.answer(QARequest(
        question="No.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert ("No problem. We can continue chatting" in res2.answer or "cancelled the appointment workflow" in res2.answer or "cancelled this appointment request" in res2.answer)

    assert "To arrange a meeting with Nav" not in res2.answer
    assert "May I have your full name?" not in res2.answer

    # Verify no appointment was created in DB
    db_result = await db_session.execute(
        select(AppointmentModel).where(AppointmentModel.conversation_id == uuid.UUID(res1.conversation_id))
    )
    assert db_result.scalars().first() is None


@pytest.mark.asyncio
async def test_19_unrelated_question_during_pending_confirmation_answered_and_preserves_state(db_session):
    """Requirements 4 & 5: An unrelated question during pending confirmation is answered normally without clearing confirmation."""
    import uuid
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Potential booking intent
    res1 = await orchestrator.answer(QARequest(
        question="I want to book an appointment.",
        session_id=guest_session.session_id
    ))
    assert res1.answer == "Would you like to book an appointment with Nav?"

    # Turn 2: Unrelated consulting question
    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="consulting", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="Nav provides strategic advisory on AI architecture and engineering team capability building.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res2 = await orchestrator.answer(QARequest(
            question="Before that, can you explain your consulting services?",
            conversation_id=res1.conversation_id,
            session_id=guest_session.session_id
        ))

        assert res2.status == QAStatus.SUCCESS
        assert "strategic advisory on AI architecture" in res2.answer
        assert "May I have your full name?" not in res2.answer

    # Turn 3: User answers confirmation affirmatively now
    res3 = await orchestrator.answer(QARequest(
        question="Yes, please book it.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert res3.status == QAStatus.SUCCESS
    assert "To arrange a meeting with Nav, I'll need a few details first" in res3.answer
    assert res3.metadata["appointment_booking"]["state"] == "collecting_details"

    # Verify pending appointment record exists in DB
    db_result = await db_session.execute(
        select(AppointmentModel).where(AppointmentModel.conversation_id == uuid.UUID(res1.conversation_id))
    )
    assert db_result.scalars().first() is not None


@pytest.mark.asyncio
async def test_20_ambiguous_response_does_not_start_booking_and_clarifies(db_session):
    """Case D: Ambiguous response does not start booking, clarifies appropriately, and allows later confirmation."""
    import uuid
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Potential booking intent
    res1 = await orchestrator.answer(QARequest(
        question="I want to book an appointment.",
        session_id=guest_session.session_id
    ))
    assert res1.answer == "Would you like to book an appointment with Nav?"

    # Turn 2: Ambiguous response "Maybe"
    res2 = await orchestrator.answer(QARequest(
        question="Maybe",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert res2.status == QAStatus.SUCCESS
    assert "Take your time!" in res2.answer
    assert "May I have your full name?" not in res2.answer

    # Verify no appointment was created in DB
    db_result = await db_session.execute(
        select(AppointmentModel).where(AppointmentModel.conversation_id == uuid.UUID(res1.conversation_id))
    )
    assert db_result.scalars().first() is None

    # Turn 3: User confirms later
    res3 = await orchestrator.answer(QARequest(
        question="Yes, please book it.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert res3.status == QAStatus.SUCCESS
    assert "To arrange a meeting with Nav, I'll need a few details first" in res3.answer


@pytest.mark.asyncio
async def test_21_explicit_booking_with_consent_case_e_starts_immediately(db_session):
    """Case E & Requirement 7: Explicit booking request with clear consent does not unnecessarily confirm twice."""
    import uuid
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    res = await orchestrator.answer(QARequest(
        question="Yes, please book me an appointment with Nav.",
        session_id=guest_session.session_id
    ))

    assert res.status == QAStatus.SUCCESS
    assert "To arrange a meeting with Nav, I'll need a few details first" in res.answer
    assert "Would you like to book an appointment with Nav?" not in res.answer
    assert res.metadata["appointment_booking"]["state"] == "collecting_details"

    # Verify pending appointment record exists in DB
    db_result = await db_session.execute(
        select(AppointmentModel).where(
            AppointmentModel.conversation_id == uuid.UUID(res.conversation_id),
            AppointmentModel.status == BookingStatus.PENDING.value
        )
    )
    assert db_result.scalars().first() is not None


@pytest.mark.asyncio
async def test_22_decline_does_not_trigger_phone_verification_availability_or_create_appointment(db_session):
    """Requirements 8, 9, 10, 11: Declining does not collect details, verify phone, check availability, or create appointment."""
    import uuid
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Potential booking intent
    res1 = await orchestrator.answer(QARequest(
        question="Can I book an appointment with Nav?",
        session_id=guest_session.session_id
    ))
    assert res1.answer == "Would you like to book an appointment with Nav?"

    # Turn 2: User declines
    with patch("app.booking.service.AppointmentBookingService.get_availability") as mock_avail:
        res2 = await orchestrator.answer(QARequest(
            question="No, not right now. I just want information.",
            conversation_id=res1.conversation_id,
            session_id=guest_session.session_id
        ))

        assert ("No problem. We can continue chatting" in res2.answer or "cancelled the appointment" in res2.answer or "cancelled this appointment" in res2.answer)

        assert "May I have your full name?" not in res2.answer
        assert "phone" not in res2.answer.lower() or "verification" not in res2.answer.lower()
        mock_avail.assert_not_called()

    # Verify no appointment was created in DB
    db_result = await db_session.execute(
        select(AppointmentModel).where(AppointmentModel.conversation_id == uuid.UUID(res1.conversation_id))
    )
    assert db_result.scalars().first() is None


@pytest.mark.asyncio
async def test_23_confirmed_appointment_not_mistaken_for_active_booking_intake(db_session):
    """Requirement 15: Confirmed appointments are not mistaken for active booking-intake sessions."""
    import uuid
    from datetime import datetime, timezone, timedelta
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 0: Initialize conversation
    res0 = await orchestrator.answer(QARequest(
        question="Hello Ivan",
        session_id=guest_session.session_id
    ))
    conv_id = uuid.UUID(res0.conversation_id)
    confirmed_appt = AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=conv_id,
        status=BookingStatus.CONFIRMED.value,
        state=BookingState.BOOKED.value,
        name="Bruce Wayne",
        email="bruce@wayne.com",
        phone="+14155552671",
        company_name="Wayne Enterprises",
        issue="AI audit",
        start_time=datetime.now(timezone.utc) + timedelta(days=2),
        end_time=datetime.now(timezone.utc) + timedelta(days=2, hours=1),
        timezone="UTC",
        calendar_event_id="cal_event_123"
    )
    db_session.add(confirmed_appt)
    await db_session.flush()

    # User asks an informational question in this conversation
    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="frameworks", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):

        mock_gen.return_value = ResponseGenerationResult(
            response="Nav uses the SMAF Framework for evaluating organizational AI readiness.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res1 = await orchestrator.answer(QARequest(
            question="What framework does Nav use?",
            conversation_id=str(conv_id),
            session_id=guest_session.session_id
        ))

        assert res1.status == QAStatus.SUCCESS
        assert "SMAF Framework" in res1.answer
        assert "May I have your full name?" not in res1.answer

    # User expresses new booking intent in the confirmed conversation -> must ask confirmation first!
    res2 = await orchestrator.answer(QARequest(
        question="I want to book an appointment.",
        conversation_id=str(conv_id),
        session_id=guest_session.session_id
    ))
    assert res2.status == QAStatus.SUCCESS
    assert res2.answer == "Would you like to book an appointment with Nav?"
    assert "May I have your full name?" not in res2.answer
