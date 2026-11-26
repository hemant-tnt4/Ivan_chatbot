"""F4: deterministic forward-move guard on advisory turns."""
from app.orchestration.qa_orchestrator import (
    ConversationQAOrchestrator,
    _FORWARD_MOVE_QUESTION,
)

PASSIVE = "Gaps exist.\n\nIdentifying these gaps can inform training programs and strategic hiring."


def test_question_appended_to_passive_advisory_tail():
    out = ConversationQAOrchestrator._ensure_forward_move(
        PASSIVE, is_advisory=True, has_objection=False
    )

    assert out.endswith(_FORWARD_MOVE_QUESTION)
    assert out.startswith("Gaps exist.\n\n")


def test_question_uses_single_paragraph_separator():
    out = ConversationQAOrchestrator._ensure_forward_move(
        "Only one paragraph.", is_advisory=True, has_objection=False
    )

    assert out == f"Only one paragraph.\n\n{_FORWARD_MOVE_QUESTION}"


def test_existing_closing_question_is_respected():
    text = "Options below.\n\nWhich area matters most?"

    assert ConversationQAOrchestrator._ensure_forward_move(
        text, is_advisory=True, has_objection=False
    ) == text


def test_url_tail_is_respected():
    text = "Read more at https://nav.ac/dmars"

    assert ConversationQAOrchestrator._ensure_forward_move(
        text, is_advisory=True, has_objection=False
    ) == text


def test_objection_suppresses_append():
    assert ConversationQAOrchestrator._ensure_forward_move(
        PASSIVE, is_advisory=True, has_objection=True
    ) == PASSIVE


def test_non_advisory_turn_is_untouched():
    assert ConversationQAOrchestrator._ensure_forward_move(
        PASSIVE, is_advisory=False, has_objection=False
    ) == PASSIVE


def test_empty_text_is_safe():
    assert ConversationQAOrchestrator._ensure_forward_move(
        "", is_advisory=True, has_objection=False
    ) == ""


def test_question_in_earlier_paragraph_still_appends():
    text = "What is your goal?\n\nThat is the short view."

    out = ConversationQAOrchestrator._ensure_forward_move(
        text, is_advisory=True, has_objection=False
    )

    assert out.endswith(_FORWARD_MOVE_QUESTION)


def test_guard_is_wired_into_both_transports():
    import inspect

    import app.orchestration.qa_orchestrator as module

    src = inspect.getsource(module)
    assert src.count("self._ensure_forward_move(") == 2
