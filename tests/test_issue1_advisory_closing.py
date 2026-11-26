"""Advisory closing & paragraph preservation regression tests (Issue 1).

Covers:
  * ``_strip_contextual_offers`` preserving ``\\n\\n`` paragraph breaks
  * the ``smaf_already_pitched and has_assessment_need`` prompt branch requiring
    exactly one next-step question while withholding the assessment URL
  * the system-level RESPONSE TERMINATION & ANTI-REPETITION directive
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.conversation.schemas import MessageRole
from app.intelligence.schemas import IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.response.prompt_builder import ResponsePromptBuilder


# --------------------------------------------------------------- stripper
def test_strip_contextual_offers_preserves_paragraph_breaks():
    text = (
        "First insight stays.\n\n"
        "Second paragraph stays. Would you like to take the Strategic Maturity Assessment?"
    )

    cleaned = ConversationQAOrchestrator._strip_contextual_offers(text, assessment=True)

    paragraphs = cleaned.split("\n\n")
    assert len(paragraphs) == 2
    assert "First insight stays." in paragraphs[0]
    assert "Second paragraph stays." in paragraphs[1]
    assert "Strategic Maturity Assessment" not in cleaned


def test_strip_contextual_offers_preserves_three_paragraphs():
    text = "A one.\n\nB two.\n\nC three."

    cleaned = ConversationQAOrchestrator._strip_contextual_offers(text)

    assert cleaned == text


def test_strip_contextual_offers_keeps_single_paragraph_behaviour():
    text = "One sentence. Another sentence."

    assert ConversationQAOrchestrator._strip_contextual_offers(text) == text


def test_strip_contextual_offers_removes_appointment_offer_only():
    text = "Guidance here.\n\nWould you like to schedule a meeting with Nav?"

    cleaned = ConversationQAOrchestrator._strip_contextual_offers(text, appointment=True)

    assert cleaned == "Guidance here."


# ----------------------------------------------------------- prompt builder
def _request(current_user_message, *, prior_assistant, relevance="strong"):
    intent = MagicMock()
    intent.intent_type = IntentType.INFORMATIONAL
    intent.assessment_relevance = relevance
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
            SimpleNamespace(role=MessageRole.USER, content="We want to scale AI across CX."),
            SimpleNamespace(role=MessageRole.ASSISTANT, content=prior_assistant),
            SimpleNamespace(role=MessageRole.USER, content=current_user_message),
        ],
        metadata={},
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
    "Based on what you've shared about inconsistent CX, a Strategic Maturity "
    "Assessment could help establish a baseline. Would you like to take it?"
)


def test_advisory_turn_requires_one_next_step_question():
    builder = ResponsePromptBuilder(ivan_prompt="BASE PROMPT")
    request = _request(
        "We must safeguard confidential data and invest millions across CX, logistics "
        "and internal daily task agents.",
        prior_assistant=PITCHED,
    )

    message = builder._build_current_user_message(request)
    content = message.content

    assert "end with exactly one specific decision or next-step question" in content
    assert "Do not ask broad discovery questions again" in content
    assert "DO NOT ask any more diagnostic questions" not in content


def test_advisory_turn_does_not_leak_assessment_url():
    builder = ResponsePromptBuilder(ivan_prompt="BASE PROMPT")
    request = _request(
        "We must safeguard confidential data and invest millions across CX and logistics.",
        prior_assistant=PITCHED,
    )

    content = builder._build_current_user_message(request).content

    assert "nav.ac/dma7t" not in content


def test_system_message_carries_termination_directive():
    builder = ResponsePromptBuilder(ivan_prompt="BASE PROMPT")

    content = builder._build_system_message().content

    assert "RESPONSE TERMINATION & ANTI-REPETITION" in content
    assert "Never close by restating" in content
    assert "exactly one forward move" in content


def test_termination_directive_survives_retry_feedback():
    builder = ResponsePromptBuilder(ivan_prompt="BASE PROMPT")

    content = builder._build_system_message("Remove the unsupported claim.").content

    assert "RESPONSE TERMINATION & ANTI-REPETITION" in content
    assert "RESPONSE REVISION REQUIREMENT" in content
