from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.conversation.schemas import MessageRole
from types import SimpleNamespace


def test_contextual_offer_reply_classification_helpers():
    affirmative = (
        "That would be helpful, please do",
        "I'd appreciate that",
        "Go ahead and set it up",
        "Book it",
    )
    for reply in affirmative:
        assert ConversationQAOrchestrator._is_affirmative_confirmation(reply)

    for reply in ("No thanks", "I don't want to book", "Just information for now"):
        assert ConversationQAOrchestrator.CONFIRMATION_DECLINATION_PATTERN.search(reply)

    assert ConversationQAOrchestrator._is_deferred_confirmation("Maybe next week")
    assert ConversationQAOrchestrator._is_deferred_confirmation("Not right now")
    assert not ConversationQAOrchestrator._is_deferred_confirmation("No thanks, I decline")
    assert not ConversationQAOrchestrator._is_deferred_confirmation(
        "No, not right now. I just want information."
    )
    # A bare affirmative is only interpreted by the caller while an offer is pending.
    assert ConversationQAOrchestrator._is_affirmative_confirmation("yes")


def test_same_topic_question_tracker_deduplicates_and_resets_unrelated_questions():
    metadata = {"original_problem_statement": "Our AI rollout has caused team alignment problems."}

    assert ConversationQAOrchestrator._track_meaningful_topic_question(
        "How can we improve alignment in the AI rollout?", metadata
    ) == 1
    assert ConversationQAOrchestrator._track_meaningful_topic_question(
        "How can we improve alignment in the AI rollout?", metadata
    ) == 1
    assert ConversationQAOrchestrator._track_meaningful_topic_question(
        "What leadership decisions would help with this problem?", metadata
    ) == 2
    assert ConversationQAOrchestrator._track_meaningful_topic_question(
        "What should our AI team measure to track alignment?", metadata
    ) == 3
    assert metadata["user_intent_stage"] == "ENGAGED_QUALIFICATION"
    assert ConversationQAOrchestrator._track_meaningful_topic_question(
        "What is the weather forecast in London?", metadata
    ) == 0
    assert not metadata["appointment_offer_eligible"]


def test_engagement_offer_is_grounded_and_records_pending_state():
    metadata = {
        "appointment_offer_eligible": True,
        "original_problem_statement": "Our AI rollout has caused team alignment problems.",
    }
    answer = ConversationQAOrchestrator._attach_appointment_engagement_offer(
        "Here are a few practical steps.", metadata, suppressed=False
    )
    assert "Would it be helpful to book an appointment with Nav" in answer
    assert metadata["booking_confirmation_state"] == "PENDING_BOOKING_CONFIRMATION"
    assert metadata["appointment_offer_response"] == "pending"
    assert metadata["pending_appointment_offer"]["topic"] == metadata["original_problem_statement"]


def test_engagement_offer_is_suppressed_for_objections_and_active_offers():
    metadata = {"appointment_offer_eligible": True, "original_problem_statement": "AI rollout"}
    answer = ConversationQAOrchestrator._attach_appointment_engagement_offer(
        "Answer.", metadata, suppressed=True
    )
    assert answer == "Answer."
    assert metadata["appointment_offer_eligible"] is True


def test_offer_clarification_is_contextual_to_a_pending_booking_offer():
    offer = {"topic": "AI governance"}
    assert ConversationQAOrchestrator._is_offer_clarification(
        "What would the meeting cover?", offer
    )
    assert not ConversationQAOrchestrator._is_offer_clarification(
        "What would the meeting cover?", None
    )


def test_meeting_purpose_uses_grounded_problem_and_outcome_and_retains_context():
    context = SimpleNamespace(
        recent_messages=[
            SimpleNamespace(role=MessageRole.USER, content="Our AI rollout is stalled because managers lack decision rights."),
            SimpleNamespace(role=MessageRole.USER, content="We need to define clear ownership so teams can execute."),
        ],
    )
    metadata = {}
    purpose = ConversationQAOrchestrator._compose_grounded_meeting_purpose(
        "AI rollout", context, metadata
    )
    assert "AI rollout" in purpose
    assert "decision rights" in purpose
    assert "clear ownership" in purpose
    assert metadata["meeting_purpose_context"]["primary_problem"] == "AI rollout"
    assert metadata["meeting_purpose_context"]["desired_outcome"] == "define clear ownership so teams can execute"
