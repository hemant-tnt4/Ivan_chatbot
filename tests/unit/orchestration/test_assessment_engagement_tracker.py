import pytest

from app.conversation.assessment_engagement import (
    AssessmentEngagementTracker,
    AssessmentReplyDecision,
)
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator


@pytest.mark.asyncio
async def test_assessment_offer_after_three_distinct_topic_questions_and_acceptance():
    metadata = {}
    topic = "manual customer support operations"

    ConversationQAOrchestrator._record_assessment_discovery(
        "How are requests routed today?", metadata, topic, eligible=True
    )
    ConversationQAOrchestrator._record_assessment_discovery(
        "Which team owns the manual triage?", metadata, topic, eligible=True
    )
    response = ConversationQAOrchestrator._record_assessment_discovery(
        "Where do delays affect customers most?", metadata, topic, eligible=True
    )

    assert "Strategic Maturity Assessment" in response
    assert "establish a baseline" in response
    assert "Would you like to take it?" in response
    assert "https://nav.ac/dma7t" not in response

    decision = await AssessmentEngagementTracker.resolve_offer(metadata, "Yes, please")

    assert decision.classification == "accepted"
    assert decision.standalone_reply is True
    assert decision.has_follow_up_request is False
    assert decision.follow_up_request is None
    assert decision.confidence == 1.0
    assert metadata["assessment_engagement"]["status"] == "accepted"
    assert ConversationQAOrchestrator._ensure_assessment_recommendation_link(
        "I can share it.", None, consent=True
    ).endswith("https://nav.ac/dma7t")


@pytest.mark.asyncio
async def test_assessment_tracking_ignores_repeats_unrelated_topics_and_honors_declines():
    metadata = {}
    topic = "manual customer support operations"
    question = "How are requests routed today?"

    AssessmentEngagementTracker.record_response(metadata, question, topic, True)
    assert not AssessmentEngagementTracker.record_response(
        metadata, question, topic, True
    )
    assert not AssessmentEngagementTracker.record_response(
        metadata, "What is the weather forecast today?", "weather", True
    )

    state = metadata["assessment_engagement"]
    state["status"] = "offered"

    decision = await AssessmentEngagementTracker.resolve_offer(metadata, "No thanks")

    assert decision.classification == "declined"
    assert decision.standalone_reply is True
    assert state["status"] == "declined"
    assert not ConversationQAOrchestrator._record_assessment_discovery(
        "We can continue with practical steps.", metadata, topic, eligible=True
    ).endswith("this challenge?")

    # A terminal decline means there is no longer a pending offer to resolve.
    no_pending_decision = await AssessmentEngagementTracker.resolve_offer(
        metadata, "maybe later"
    )
    assert no_pending_decision.classification == "none"


@pytest.mark.asyncio
async def test_assessment_offer_remains_pending_across_unrelated_interruption(monkeypatch):
    metadata = {
        "assessment_engagement": {
            "topic": "customer operations",
            "questions": ["q1", "q2", "q3"],
            "status": "offered",
        }
    }

    unrelated_decision = AssessmentReplyDecision(
        classification="unrelated",
        standalone_reply=False,
        has_follow_up_request=True,
        follow_up_request="What is a vector database?",
        confidence=0.98,
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            "app.conversation.assessment_engagement."
            "_classify_offer_response_with_llm",
            lambda _message, **_kwargs: unrelated_decision,
        )
        decision = await AssessmentEngagementTracker.resolve_offer(
            metadata, "First, what is a vector database?"
        )

    assert decision.classification == "unrelated"
    assert decision.has_follow_up_request is True
    assert decision.follow_up_request == "What is a vector database?"
    assert metadata["assessment_engagement"]["status"] == "offered"

    deferred = await AssessmentEngagementTracker.resolve_offer(metadata, "Maybe later")
    assert deferred.classification == "deferred"
    assert deferred.standalone_reply is True
    assert metadata["assessment_engagement"]["status"] == "deferred"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "classification"),
    [
        ("Yes, please send it", "accepted"),
        ("I'd like that", "accepted"),
        ("No, I don't want it", "declined"),
    ],
)
async def test_assessment_offer_understands_natural_replies_only_when_pending(
    monkeypatch, message, classification
):
    metadata = {
        "assessment_engagement": {
            "topic": "operations",
            "questions": ["one", "two", "three"],
            "status": "offered",
        }
    }
    expected_decision = AssessmentReplyDecision(
        classification=classification,
        standalone_reply=True,
        has_follow_up_request=False,
        follow_up_request=None,
        confidence=0.99,
    )
    monkeypatch.setattr(
        "app.conversation.assessment_engagement."
        "_classify_offer_response_with_llm",
        lambda _message, **_kwargs: expected_decision,
    )

    decision = await AssessmentEngagementTracker.resolve_offer(metadata, message)

    assert decision.classification == classification
    assert decision.standalone_reply is True
    assert metadata["assessment_engagement"]["status"] == classification


@pytest.mark.asyncio
async def test_assessment_reply_is_ignored_when_no_offer_is_pending():
    decision = await AssessmentEngagementTracker.resolve_offer({}, "yes")
    assert decision.classification == "none"
    assert decision.standalone_reply is False
    assert decision.has_follow_up_request is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "status"),
    [
        ("Yes, please", "accepted"),
        ("No thanks", "declined"),
        ("Maybe later", "deferred"),
    ],
)
async def test_assessment_accept_reject_and_defer_states_are_respected(reply, status):
    metadata = {
        "assessment_engagement": {
            "topic": "operations",
            "status": "offered",
        }
    }

    decision = await AssessmentEngagementTracker.resolve_offer(metadata, reply)

    assert decision.classification == status
    assert decision.standalone_reply is True
    assert decision.has_follow_up_request is False
    assert decision.follow_up_request is None
    assert decision.confidence == 1.0
    assert metadata["assessment_engagement"]["status"] == status


@pytest.mark.asyncio
async def test_decline_with_follow_up_request_preserves_both_meanings(monkeypatch):
    metadata = {
        "assessment_engagement": {
            "topic": "approval workflow",
            "status": "offered",
        }
    }
    expected_decision = AssessmentReplyDecision(
        classification="declined",
        standalone_reply=False,
        has_follow_up_request=True,
        follow_up_request="Help me improve our approval workflow",
        confidence=0.98,
    )
    monkeypatch.setattr(
        "app.conversation.assessment_engagement."
        "_classify_offer_response_with_llm",
        lambda _message, **_kwargs: expected_decision,
    )

    decision = await AssessmentEngagementTracker.resolve_offer(
        metadata,
        "I don't want the assessment, but help me improve our approval workflow.",
    )

    assert decision.classification == "declined"
    assert decision.standalone_reply is False
    assert decision.has_follow_up_request is True
    assert decision.follow_up_request == "Help me improve our approval workflow"
    assert metadata["assessment_engagement"]["status"] == "declined"


def test_three_questions_in_one_assistant_turn_do_not_trigger_multi_turn_offer():
    metadata = {}
    one_turn = (
        "How are requests routed today? Which team handles escalations? "
        "Where do customers wait the longest?"
    )

    assert not AssessmentEngagementTracker.record_response(
        metadata,
        one_turn,
        "customer support operations",
        eligible=True,
    )
    assert metadata["assessment_engagement"].get("status") != "offered"
