from copy import deepcopy
from types import SimpleNamespace

import pytest

from app.conversation.assessment_engagement import (
    AssessmentEngagementTracker,
    AssessmentReplyDecision,
)
from app.conversation.schemas import ConversationContext
from app.conversation.semantic_engagement import SemanticEngagementTracker
from app.intelligence.schemas import IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest

def intent(topic, *, relation="continuation", relevance="strong", progress=True,
           problem=False, impact=False, outcome=False, repeated=False,
           intent_type=IntentType.DIAGNOSTIC, sensitivity="ordinary"):
    return SimpleNamespace(
        topics=[topic],
        assessment_relevance=relevance,
        intent_type=intent_type,
        context_sensitivity=sensitivity,
        metadata={},
        engagement_signals={
            "topic": topic,
            "topic_relation": relation,
            "meaningful_progress": progress,
            "problem_understood": problem,
            "impact_understood": impact,
            "desired_outcome_understood": outcome,
            "repeated_information": repeated,
        },
    )

def apply_turn(metadata, message, analysis, *, history=None, sensitive=False):
    context = SimpleNamespace(
        recent_messages=history or [],
        summary=None,
        metadata=metadata,
    )

    state = SemanticEngagementTracker.update(
        metadata,
        analysis,
        message,
        context,
        is_org_business_problem=analysis.assessment_relevance == "strong",
        suppressed=sensitive,
    )

    answer, _assessment_offer_presented = (
        ConversationQAOrchestrator._apply_engagement_offers(
            "I understand. What would a better outcome look like for your team?",
            metadata,
            topic=state.get("active_topic", ""),
            eligible=True,
            assessment_suppressed=sensitive,
            appointment_suppressed=sensitive,
        )
    )

    return state, answer

@pytest.mark.parametrize(
    "turns",
    [
        [
            ("founder operations", "I make almost every operational decision.", dict(problem=True)),
            ("leadership autonomy", "Managers lack confidence to decide independently, so I spend the day resolving internal issues.", dict(impact=True)),
            ("business expansion", "I want to build an autonomous management team so we can expand into new markets.", dict(outcome=True)),
        ],
        [
            ("employee ownership", "My employees wait for me to make routine decisions.", dict(problem=True)),
            ("accountability", "Work is delayed because nobody owns the final result.", dict(impact=True)),
            ("organizational performance", "I want teams to take responsibility and improve delivery.", dict(outcome=True)),
        ],
        [
            ("manual operations", "Several core processes still require manual handoffs.", dict(problem=True)),
            ("operational efficiency", "Those handoffs cause delays and rework across the team.", dict(impact=True)),
            ("scalability", "We want to handle more customers without adding the same amount of work.", dict(outcome=True)),
        ],
        [
            ("customer experience", "Customers receive different answers from different teams.", dict(problem=True)),
            ("delivery consistency", "That inconsistency leads to repeat contacts and lost trust.", dict(impact=True)),
            ("organizational alignment", "Our goal is to align teams around a consistent customer experience.", dict(outcome=True)),
        ],
    ],
)
def test_multi_turn_semantic_scenarios_offer_once_when_context_is_understood(turns):
    metadata = {}
    answers = []
    for index, (topic, message, flags) in enumerate(turns):
        analysis = intent(
            topic,
            relation="new_topic" if index == 0 else "continuation",
            problem=flags.get("problem", index > 0),
            impact=flags.get("impact", False),
            outcome=flags.get("outcome", False),
        )
        state, answer = apply_turn(metadata, message, analysis)
        answers.append(answer)
    assert state["readiness"] is True

    offer_indexes = [
        index
        for index, answer in enumerate(answers)
        if "Strategic Maturity Assessment" in answer
    ]

    # The assessment must be offered exactly once, after the second or third
    # meaningful user contribution, rather than necessarily on the final turn.
    assert len(offer_indexes) == 1
    assert offer_indexes[0] in {1, 2}

    assessment_answer = answers[offer_indexes[0]]
    assert "establish a baseline" in assessment_answer
    assert "Would you like to take it?" in assessment_answer
    assert "https://nav.ac/dma7t" not in assessment_answer
    assert all(
        "Would it be helpful to book an appointment" not in answer
        for answer in answers
    )
    assert metadata["assessment_engagement"]["status"] == "offered"

    repeat, repeat_presented = ConversationQAOrchestrator._apply_engagement_offers(
        "Here is a practical next step.",
        metadata,
        topic=state["active_topic"],
        eligible=True,
        assessment_suppressed=False,
        appointment_suppressed=False,
    )
    assert repeat_presented is False
    assert "Strategic Maturity Assessment" not in repeat
    assert "https://nav.ac/dma7t" not in repeat
    assert "book an appointment" not in repeat

def test_substantial_context_can_be_ready_in_two_turns():
    metadata = {}
    apply_turn(metadata, "Our managers cannot make decisions without me.", intent(
        "management autonomy", relation="new_topic", problem=True
    ))
    state, answer = apply_turn(
        metadata,
        "That delays operations; we want an independent team so we can expand.",
        intent("organizational autonomy", problem=True, impact=True, outcome=True),
    )
    assert state["readiness"] is True
    assert "Strategic Maturity Assessment" in answer
    assert "Would you like to take it?" in answer
    assert "https://nav.ac/dma7t" not in answer

def test_short_answers_and_repeated_questions_do_not_create_false_readiness():
    metadata = {}
    state, _ = apply_turn(metadata, "Yes.", intent("operations", relation="new_topic", progress=False))
    for _ in range(4):
        state, answer = apply_turn(
            metadata, "I am not sure.",
            intent("operations", progress=False, repeated=True),
        )
        assert "Strategic Maturity Assessment" not in answer
    assert state["meaningful_user_turns"] == 0
    assert state["readiness"] is False

def test_semantic_paraphrase_preserves_topic_and_repeated_information_is_not_new():
    metadata = {}
    state, _ = apply_turn(metadata, "My managers defer decisions to me.", intent(
        "leadership autonomy", relation="new_topic", problem=True
    ))
    first_count = state["meaningful_user_turns"]
    state, _ = apply_turn(metadata, "The team still depends on my approval.", intent(
        "organizational independence", relation="continuation", problem=True, repeated=True
    ))
    assert state["active_topic"] == "leadership autonomy"
    assert state["meaningful_user_turns"] == first_count

def test_uncertain_related_business_elaboration_does_not_reset_readiness():
    metadata = {}
    state, _ = apply_turn(metadata, "Our managers depend on me for decisions.", intent(
        "founder dependency", relation="new_topic", problem=True
    ))
    assert state["meaningful_user_turns"] == 1

    state, answer = apply_turn(
        metadata,
        "Client escalations and delayed projects keep getting sent to me.",
        intent("client escalations", relation="uncertain", impact=True),
    )

    assert state["active_topic"] == "founder dependency"
    assert state["meaningful_user_turns"] == 2
    assert state["readiness"] is True
    assert "Strategic Maturity Assessment" in answer

def test_suppressed_turn_does_not_erase_accumulated_readiness():
    metadata = {}
    state, _ = apply_turn(metadata, "My managers cannot decide without me.", intent(
        "management autonomy", relation="new_topic", problem=True
    ))
    state, _ = apply_turn(metadata, "This delays delivery and growth.", intent(
        "delivery impact", relation="uncertain", impact=True
    ))
    assert state["readiness"] is True

    sensitive_turn = intent("personal matter", relevance="none", progress=False)
    state = SemanticEngagementTracker.update(
        metadata,
        sensitive_turn,
        "I need help with a sensitive personal matter.",
        SimpleNamespace(recent_messages=[], summary=None),
        suppressed=True,
    )

    assert state["readiness"] is True
    assert state["last_turn_relevant"] is False

@pytest.mark.parametrize(
    "question,topic",
    [
        ("My team depends too much on me for daily decisions.", "leadership autonomy"),
        ("We are struggling to scale operations as we grow.", "operational scalability"),
        ("Everyone waits for approval and projects are delayed.", "decision-making"),
        ("Departments work in silos and accountability is weak.", "team alignment"),
        ("Client escalations are increasing and delivery is inconsistent.", "customer experience"),
    ],
)
def test_semantic_assessment_relevance_recognizes_natural_org_problems(question, topic):
    orchestrator = ConversationQAOrchestrator.__new__(ConversationQAOrchestrator)
    context = SimpleNamespace(recent_messages=[], summary=None)
    analysis = intent(topic, relation="new_topic", relevance="potential")

    _access, _objection, is_org_problem = orchestrator._evaluate_org_context(
        question, context, {}, intent_result=analysis
    )

    assert is_org_problem is True

def test_personal_assessment_and_unrelated_turns_are_not_org_problems():
    orchestrator = ConversationQAOrchestrator.__new__(ConversationQAOrchestrator)
    context = SimpleNamespace(recent_messages=[], summary=None)
    personal = intent(
        "personal confidence", relation="new_topic", relevance="strong",
        intent_type=IntentType.PERSONAL_ASSESSMENT,
    )
    unrelated = intent("weather", relation="uncertain", relevance="none", progress=False)

    assert orchestrator._evaluate_org_context(
        "I want to assess my personal confidence.", context, {}, intent_result=personal
    )[2] is False
    assert orchestrator._evaluate_org_context(
        "What is the weather today?", context, {}, intent_result=unrelated
    )[2] is False

def test_new_topic_resets_engagement_while_interruption_preserves_it():
    metadata = {}
    state, _ = apply_turn(metadata, "Our customer handoffs are slow.", intent(
        "customer operations", relation="new_topic", problem=True
    ))
    before = state["meaningful_user_turns"]
    interrupted = intent("weather", relation="interruption", relevance="none", progress=False)
    state, _ = apply_turn(metadata, "What's the weather in London?", interrupted)
    assert state["active_topic"] == "customer operations"
    assert state["meaningful_user_turns"] == before
    state, _ = apply_turn(metadata, "It causes repeat contacts for customers.", intent(
        "customer experience", relation="continuation", impact=True
    ))
    assert state["active_topic"] == "customer operations"
    assert state["meaningful_user_turns"] == before + 1

    state, _ = apply_turn(metadata, "A separate issue is our hiring pipeline.", intent(
        "talent acquisition", relation="new_topic", problem=True
    ))
    assert state["active_topic"] == "talent acquisition"
    assert state["meaningful_user_turns"] == 1

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply,status",
    [("Yes, please", "accepted"), ("No thanks", "declined"), ("Maybe later", "deferred")],
)
async def test_assessment_accept_reject_and_defer_states_are_respected(reply, status):
    metadata = {"assessment_engagement": {"topic": "operations", "status": "offered"}}
    decision = await AssessmentEngagementTracker.resolve_offer(metadata, reply)
    assert decision.classification == status
    assert decision.standalone_reply is True
    assert decision.has_follow_up_request is False
    assert decision.follow_up_request is None
    assert decision.confidence == 1.0
    assert metadata["assessment_engagement"]["status"] == status

    answer, assessment_offer_presented = ConversationQAOrchestrator._apply_engagement_offers(
        "I can help with that.", metadata, topic="operations", eligible=True,
        assessment_suppressed=False, appointment_suppressed=False,
    )
    assert assessment_offer_presented is False
    assert "Strategic Maturity Assessment" not in answer
    assert "book an appointment" not in answer

@pytest.mark.asyncio
async def test_decline_with_follow_up_request_preserves_both_meanings(monkeypatch):
    metadata = {
        "assessment_engagement": {
            "topic": "approval workflow",
            "status": "offered",
        }
    }
    monkeypatch.setattr(
        "app.conversation.assessment_engagement."
        "_classify_offer_response_with_llm",
        lambda _message, **_kwargs: AssessmentReplyDecision(
            classification="declined",
            standalone_reply=False,
            has_follow_up_request=True,
            follow_up_request="Help me improve our approval workflow",
            confidence=0.98,
        ),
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

def test_direct_appointment_intent_does_not_become_assessment_engagement():
    metadata = {}
    state, _ = apply_turn(
        metadata, "Please schedule a call with Nav.",
        intent("appointment booking", intent_type=IntentType.APPOINTMENT_BOOKING),
    )
    assert state["readiness"] is False
    assert state.get("meaningful_user_turns", 0) == 0

def test_sensitive_turn_after_prior_engagement_suppresses_both_offers():
    metadata = {}
    state, _ = apply_turn(metadata, "My team is dependent on my decisions.", intent(
        "management autonomy", relation="new_topic", problem=True
    ))
    state["readiness"] = True
    metadata["appointment_offer_eligible"] = True
    _, answer = apply_turn(metadata, "A serious personal health crisis is affecting me.", intent(
        "management autonomy", sensitivity="sensitive", problem=True
    ), sensitive=True)
    assert "Strategic Maturity Assessment" not in answer
    assert "book an appointment" not in answer

def test_streaming_and_non_streaming_share_identical_offer_decision():
    base = {
        "semantic_engagement": {
            "active_topic": "operational autonomy",
            "readiness": True,
            "readiness_basis": "rich_context",
            "meaningful_user_turns": 2,
            "problem_understood": True,
            "impact_understood": True,
            "desired_outcome_understood": True,
            "last_turn_relevant": True,
        }
    }
    sync_metadata, stream_metadata = deepcopy(base), deepcopy(base)
    def run(metadata):
        return ConversationQAOrchestrator._apply_engagement_offers(
            "The team depends on you, which delays decisions. What outcome matters most?",
            metadata, topic="operational autonomy", eligible=True,
            assessment_suppressed=False, appointment_suppressed=False,
        )
    assert run(sync_metadata) == run(stream_metadata)
    assert sync_metadata == stream_metadata

@pytest.mark.asyncio
async def test_streaming_and_non_streaming_share_assessment_state_decision():
    orchestrator = ConversationQAOrchestrator.__new__(ConversationQAOrchestrator)
    analysis = intent(
        "operational accountability", relation="new_topic", relevance="potential"
    )
    question = "Our managers hesitate to own decisions, which delays client delivery."

    async def resolve():
        outcomes = []
        for _mode in ("non_streaming", "streaming"):
            metadata = {}
            context = SimpleNamespace(recent_messages=[], summary=None)
            outcome = await orchestrator._prepare_assessment_engagement_turn(
                question, context, metadata, analysis, active_booking=False
            )
            outcomes.append((metadata, outcome))
        return outcomes

    (sync_metadata, sync), (stream_metadata, stream) = await resolve()
    compared = (
        "is_org_business_problem",
        "engagement_suppressed",
        "assessment_eligible",
        "assessment_suppressed",
        "assessment_offer_reply",
        "assessment_consent",
    )
    assert {key: sync[key] for key in compared} == {
        key: stream[key] for key in compared
    }
    assert sync_metadata == stream_metadata

@pytest.mark.asyncio
async def test_methodology_interest_is_not_suppressed_but_explicit_access_is():
    orchestrator = ConversationQAOrchestrator.__new__(ConversationQAOrchestrator)
    context = SimpleNamespace(recent_messages=[], summary=None)
    methodology = intent(
        "leadership maturity", relation="continuation", relevance="potential",
        intent_type=IntentType.ASSESSMENT_METHODOLOGY,
    )
    methodology_result = await orchestrator._prepare_assessment_engagement_turn(
        "How does the assessment evaluate leadership maturity?",
        context, {}, methodology, active_booking=False,
    )
    assert methodology_result["assessment_eligible"] is True
    assert methodology_result["engagement_suppressed"] is False
    assert methodology_result["assessment_suppressed"] is False

    access_metadata = {
        "semantic_engagement": {
            "active_topic": "leadership maturity",
            "readiness": True,
            "meaningful_user_turns": 2,
        }
    }
    access_result = await orchestrator._prepare_assessment_engagement_turn(
        "Please send me the assessment link.",
        context, access_metadata,
        intent("assessment access", relevance="none", progress=False),
        active_booking=False,
    )
    assert access_result["explicit_assessment_request"] is True
    assert access_result["assessment_suppressed"] is True
    assert access_metadata["semantic_engagement"]["readiness"] is True

def test_generated_offer_is_registered_without_appending_a_second_offer():
    metadata = {
        "semantic_engagement": {
            "active_topic": "management autonomy",
            "readiness": True,
            "readiness_basis": "rich_context",
            "last_turn_relevant": True,
        },
        "original_problem_statement": "Managers depend on founder decisions",
        "appointment_offer_eligible": True,
    }
    generated = (
        "We have identified the issue. A Strategic Maturity Assessment could help clarify priorities."
    )
    result, assessment_offer_presented = ConversationQAOrchestrator._apply_engagement_offers(
        generated, metadata, topic="management autonomy", eligible=True,
        assessment_suppressed=False, appointment_suppressed=False,
    )
    assert assessment_offer_presented is True
    assert "Strategic Maturity Assessment" in result
    assert "management autonomy" in result
    assert "Would you like to take it?" in result
    assert "https://nav.ac/dma7t" not in result
    assert metadata["assessment_engagement"]["status"] == "offered"
    assert metadata["appointment_offer_eligible"] is False

def test_suppressed_context_removes_generated_promotional_sentences():
    response = (
        "I am sorry this is happening. A Strategic Maturity Assessment may help. "
        "Would you like to book an appointment with Nav?"
    )
    result, assessment_offer_presented = ConversationQAOrchestrator._apply_engagement_offers(
        response,
        {"appointment_offer_eligible": True, "original_problem_statement": "operations"},
        topic="operations", eligible=True,
        assessment_suppressed=True, appointment_suppressed=True,
    )
    assert result == "I am sorry this is happening."
    assert assessment_offer_presented is False
    assert "https://nav.ac/dma7t" not in result

def test_semantic_engagement_metadata_isolated_between_conversations():
    first, second = {}, {}
    first_state, _ = apply_turn(first, "Our delivery is inconsistent.", intent(
        "customer delivery", relation="new_topic", problem=True
    ))
    second_state, _ = apply_turn(second, "We need help.", intent(
        "operations", relation="new_topic", relevance="potential", progress=False
    ))
    assert first_state["active_topic"] == "customer delivery"
    assert second_state["active_topic"] == "operations"
    assert first["semantic_engagement"] is not second["semantic_engagement"]

@pytest.mark.parametrize(
    "response, expected_question",
    [
        (
            "I understand. What would a better outcome look like for your team?",
            "What would a better outcome look like for your team?",
        ),
        (
            "That sounds challenging. Why are these delays happening?",
            "Why are these delays happening?",
        ),
        (
            "Let's explore this further. How does this affect your customers?",
            "How does this affect your customers?",
        ),
    ],
)
def test_extract_questions_excludes_preceding_statements(
    response, expected_question
):
    questions = SemanticEngagementTracker._extract_questions(response)

    assert expected_question in questions
    assert SemanticEngagementTracker._is_diagnostic_question(
        expected_question
    )


def test_record_assistant_response_tracks_diagnostic_question():
    metadata = {
        SemanticEngagementTracker.STATE_KEY: {
            "active_topic": "support operations",
            "last_turn_relevant": True,
            "readiness": False,
            "diagnostic_exchanges": 0,
            "diagnostic_question_sequence": 0,
        }
    }

    state = SemanticEngagementTracker.record_assistant_response(
        metadata,
        "I understand. What would a better outcome look like for your team?",
    )

    assert state["awaiting_diagnostic_answer"] is True
    assert state["diagnostic_question_sequence"] == 1
    assert state["pending_diagnostic_question"] == {
        "question": "What would a better outcome look like for your team?",
        "topic": "support operations",
        "sequence": 1,
        "status": "awaiting_answer",
    }


def test_generated_diagnostic_question_and_user_answer_count_as_exchange():
    metadata = {}
    state, _ = apply_turn(metadata, "Our support queues are growing.", intent(
        "support operations", relation="new_topic", problem=True
    ))
    assert state["awaiting_diagnostic_answer"] is True
    state, _ = apply_turn(metadata, "That delays responses for existing customers.", intent(
        "customer support", impact=True
    ))
    assert state["diagnostic_exchanges"] == 1

def test_response_prompt_receives_semantic_readiness_and_pending_offer_state():
    context = ConversationContext(
        conversation_id="conversation-1",
        session_id="session-1",
        metadata={
            "semantic_engagement": {
                "active_topic": "management autonomy",
                "problem_understood": True,
                "impact_understood": True,
                "desired_outcome_understood": True,
                "readiness": True,
                "assessment_status": "not_offered",
            },
            "assessment_engagement": {"topic": "management autonomy", "questions": [], "status": "not offered"},
        },
        recent_messages=[],
    )
    request = ResponseGenerationRequest(
        current_user_message="What should I do next?",
        conversation_context=context,
    )
    messages = ResponsePromptBuilder(ivan_prompt="Ivan").build(request)
    prompt_text = "\n".join(message.content for message in messages)
    assert "Active topic: management autonomy" in prompt_text
    assert "Assessment readiness: ready" in prompt_text
    assert "stop asking generic discovery questions" in prompt_text
