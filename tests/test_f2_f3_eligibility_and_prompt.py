"""F2 (turn/tactical-aware eligibility) and F3 (prompt recency & narrowed follow-ups)."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest

TURN2 = (
    "what do you suggest on picking models when it comes to automate workflows "
    "that involves research, copywriting, and images creation"
)
ORG_PROBLEM = "we are struggling with inconsistent CX across our support teams"


# --------------------------------------------------------------------- F2
def _intent():
    return SimpleNamespace(
        intent_type=IntentType.INFORMATIONAL,
        assessment_relevance="strong",
        engagement_signals={"topic_relation": "new_topic"},
        dynamic_problem_statement="Digital Transformation",
        metadata={},
        nav_concern=None,
    )


def _evaluate(question):
    orch = object.__new__(ConversationQAOrchestrator)
    context = SimpleNamespace(recent_messages=[], metadata={})
    metadata = {}

    return orch._evaluate_org_context(question, context, metadata, intent_result=_intent())


def test_tactical_model_selection_is_not_an_org_problem():
    _access, _objection, is_org_business_problem, _smaf = _evaluate(TURN2)

    assert is_org_business_problem is False


def test_explicit_org_problem_still_qualifies():
    _access, _objection, is_org_business_problem, _smaf = _evaluate(ORG_PROBLEM)

    assert is_org_business_problem is True


def test_recalled_problem_label_prefers_user_wording():
    orch = object.__new__(ConversationQAOrchestrator)
    metadata = {}
    context = SimpleNamespace(recent_messages=[], metadata={})

    orch._evaluate_org_context(TURN2, context, metadata, intent_result=_intent())

    label = metadata.get("original_problem_statement", "")
    assert "Digital Transformation" not in label


def test_bypass_does_not_force_assessment_eligibility():
    import inspect

    import app.orchestration.qa_orchestrator as module

    src = inspect.getsource(module)
    assert "assessment_eligible = True\n" not in src


def test_bypass_counts_user_turns():
    import inspect

    import app.orchestration.qa_orchestrator as module

    src = inspect.getsource(module)
    assert 'if getattr(m, "role", None) in (MessageRole.USER, "user", "USER")' in src


# --------------------------------------------------------------------- F3
def _request(current_user_message, *, prior_assistant):
    intent = MagicMock()
    intent.intent_type = IntentType.INFORMATIONAL
    intent.assessment_relevance = "strong"
    intent.metadata = {}
    intent.topics = []
    intent.entities = []
    intent.confidence = 0.9
    intent.query = current_user_message
    intent.requires_knowledge = True
    intent.nav_concern = None
    intent.privacy_intent = None
    intent.context_sensitivity = None

    context = SimpleNamespace(
        summary=None,
        recent_messages=[
            SimpleNamespace(role=MessageRole.USER, content="help me choose models"),
            SimpleNamespace(role=MessageRole.ASSISTANT, content=prior_assistant),
            SimpleNamespace(role=MessageRole.USER, content=current_user_message),
        ],
        metadata={"normalized_meeting_reason": "AI workflow automation"},
    )

    return SimpleNamespace(
        current_user_message=current_user_message,
        conversation_context=context,
        user_memory=None,
        intent_result=intent,
        routing_decision=MagicMock(knowledge_bases=["Company"], source_types=[], confidence=0.9),
        retrieved_evidence=[],
        external_state=None,
        metadata={},
        validation_feedback=None,
    )


PITCHED = (
    "For research, copywriting, and image creation you can combine several tools. "
    "A Strategic Maturity Assessment could help establish a baseline."
)


def test_termination_directive_moved_to_user_message():
    builder = ResponsePromptBuilder(ivan_prompt="BASE PROMPT")
    request = _request("can you suggest the best model for research? someone told me Grok is best", prior_assistant=PITCHED)

    user_content = builder._build_current_user_message(request).content
    system_content = builder._build_system_message().content

    assert "RESPONSE TERMINATION & ANTI-REPETITION" in user_content
    assert "RESPONSE TERMINATION & ANTI-REPETITION" not in system_content
    assert user_content.index("CURRENT USER MESSAGE") < user_content.index("RESPONSE TERMINATION")


def test_narrowed_followup_rule_is_present():
    builder = ResponsePromptBuilder(ivan_prompt="BASE PROMPT")
    request = _request("can you suggest the best model for research?", prior_assistant=PITCHED)

    content = builder._build_current_user_message(request).content

    assert "answer only that narrowed question" in content
    assert "Do not re-list the categories or structure of your previous answer" in content


def test_program_catalog_codes_are_forbidden_in_evidence_block():
    builder = ResponsePromptBuilder(ivan_prompt="BASE PROMPT")

    block = builder._format_retrieved_evidence([])

    assert "P10, P13" in block


def test_user_message_never_carries_raw_assessment_url():
    builder = ResponsePromptBuilder(ivan_prompt="You are Ivan.")
    ctx = ConversationContext(
        conversation_id="c-1",
        session_id="s-1",
        metadata={},
        recent_messages=[
            Message(id="1", conversation_id="c-1", role=MessageRole.USER, content="Help with AI", created_at=datetime.now(timezone.utc)),
            Message(id="2", conversation_id="c-1", role=MessageRole.ASSISTANT, content="Have you considered SMAF?", created_at=datetime.now(timezone.utc)),
        ],
    )
    req = ResponseGenerationRequest(
        current_user_message="We need to identify gaps in our staff AI capability.",
        conversation_context=ctx,
        intent_result=IntentResult(
            intent_type=IntentType.STRATEGIC,
            requires_knowledge=False,
            query="We need to identify gaps in our staff AI capability.",
            assessment_relevance="strong",
        ),
    )
    user_prompt = builder.build(req)[-1].content
    assert "STRICT CONSENT GUARD: Never output the assessment URL (https://nav.ac/dma7t)" in user_prompt
    assert "Here is the link to the Strategic Maturity Assessment: https://nav.ac/dma7t" not in user_prompt