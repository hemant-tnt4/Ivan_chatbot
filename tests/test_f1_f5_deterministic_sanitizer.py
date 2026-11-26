"""F1 (nested-list indentation) and F5 (program catalog IDs)."""
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator


# --------------------------------------------------------------------- F1
def test_nested_list_indentation_is_preserved():
    text = (
        "- Understanding AI Concepts:\n"
        "  - Foundational Knowledge: core terminology\n"
        "    - Deeper item: hands-on detail"
    )

    assert ConversationQAOrchestrator._collapse_interior_spaces(text) == text


def test_multi_space_child_stays_nested():
    out = ConversationQAOrchestrator._collapse_interior_spaces("- Parent:\n    - Child: value")

    assert out.split("\n")[1].startswith("    - ")


def test_interior_runs_are_still_collapsed():
    assert ConversationQAOrchestrator._collapse_interior_spaces("a   b") == "a b"
    assert ConversationQAOrchestrator._collapse_interior_spaces("a\t\tb") == "a b"


def test_leading_tabs_are_preserved():
    assert ConversationQAOrchestrator._collapse_interior_spaces("\t- item") == "\t- item"


def test_empty_string_is_safe():
    assert ConversationQAOrchestrator._collapse_interior_spaces("") == ""


def test_sanitize_response_keeps_nested_lists():
    """End-to-end guard on the path that flattened Turn 4."""
    text = "- Category:\n  - Child: detail"

    cleaned = ConversationQAOrchestrator._sanitize_response_text(
        text, evidence=[], question="what gaps exist in my team?", assessment_link_allowed=False
    )

    assert "\n  - Child: detail" in cleaned


# --------------------------------------------------------------------- F5
def test_program_ids_removed_before_descriptive_title():
    src = (
        "Programs like P10 AI-Native Workflow Engineering and "
        "P13 Workforce Fluency are designed to address these gaps."
    )

    out = ConversationQAOrchestrator._scrub_program_catalog_ids(src)

    assert "P10" not in out
    assert "P13" not in out
    assert "AI-Native Workflow Engineering" in out
    assert "Workforce Fluency" in out


def test_standalone_program_reference_is_untouched():
    assert ConversationQAOrchestrator._scrub_program_catalog_ids("Track P10.") == "Track P10."


def test_lowercase_follower_is_untouched():
    assert ConversationQAOrchestrator._scrub_program_catalog_ids("P10 tooling") == "P10 tooling"


def test_no_program_code_is_noop():
    text = "No identifiers here."
    assert ConversationQAOrchestrator._scrub_program_catalog_ids(text) == text
