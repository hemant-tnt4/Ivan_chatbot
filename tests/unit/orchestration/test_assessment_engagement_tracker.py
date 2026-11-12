import pytest

from app.conversation.assessment_engagement import AssessmentEngagementTracker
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
    assert "https://nav.ac/dma7t" in response
    assert response.count("https://nav.ac/dma7t") == 1

    result = await AssessmentEngagementTracker.resolve_offer(
        metadata,
        "Yes, please",
    )

    assert result == "accepted"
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
        metadata,
        "What is the weather forecast today?",
        "weather",
        True,
    )

    state = metadata["assessment_engagement"]
    state["status"] = "offered"

    result = await AssessmentEngagementTracker.resolve_offer(
        metadata,
        "No thanks",
    )

    assert result == "declined"
    assert state["status"] == "declined"
    assert not ConversationQAOrchestrator._record_assessment_discovery(
        "We can continue with practical steps.", metadata, topic, eligible=True
    ).endswith("this challenge?")

    # A terminal decline means there is no longer a pending offer to resolve.
    assert await AssessmentEngagementTracker.resolve_offer(
        metadata,
        "maybe later",
    ) == "none"


@pytest.mark.asyncio
async def test_assessment_offer_remains_pending_across_unrelated_interruption(
    monkeypatch,
):
    metadata = {
        "assessment_engagement": {
            "topic": "customer operations",
            "questions": ["q1", "q2", "q3"],
            "status": "offered",
        }
    }

    monkeypatch.setattr(
        "app.conversation.assessment_engagement."
        "_classify_offer_response_with_llm",
        lambda _message: "unrelated",
    )

    result = await AssessmentEngagementTracker.resolve_offer(
        metadata,
        "First, what is a vector database?",
    )

    assert result == "unrelated"
    assert metadata["assessment_engagement"]["status"] == "offered"

    deferred = await AssessmentEngagementTracker.resolve_offer(
        metadata,
        "Maybe later",
    )

    assert deferred == "deferred"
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
    monkeypatch,
    message,
    classification,
):
    metadata = {
        "assessment_engagement": {
            "topic": "operations",
            "questions": ["one", "two", "three"],
            "status": "offered",
        }
    }

    monkeypatch.setattr(
        "app.conversation.assessment_engagement."
        "_classify_offer_response_with_llm",
        lambda _message: classification,
    )

    result = await AssessmentEngagementTracker.resolve_offer(
        metadata,
        message,
    )

    assert result == classification
    assert metadata["assessment_engagement"]["status"] == classification


@pytest.mark.asyncio
async def test_assessment_reply_is_ignored_when_no_offer_is_pending():
    assert await AssessmentEngagementTracker.resolve_offer({}, "yes") == "none"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "status"),
    [
        ("Yes, please", "accepted"),
        ("No thanks", "declined"),
        ("Maybe later", "deferred"),
    ],
)
async def test_assessment_accept_reject_and_defer_states_are_respected(
    reply,
    status,
):
    metadata = {
        "assessment_engagement": {
            "topic": "operations",
            "status": "offered",
        }
    }

    result = await AssessmentEngagementTracker.resolve_offer(
        metadata,
        reply,
    )

    assert result == status
    assert metadata["assessment_engagement"]["status"] == status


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
