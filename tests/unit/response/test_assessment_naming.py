from app.response.assessment_naming import (
    ASSESSMENT_NAMING_INSTRUCTION,
    normalize_assessment_naming,
)
from app.response.prompt_builder import ResponsePromptBuilder


def test_first_standalone_name_is_preserved_and_later_mentions_are_lowercase():
    text = (
        "The Strategic Maturity Assessment establishes a baseline. "
        "The Strategic Maturity Assessment identifies gaps, and another "
        "Strategic Maturity Assessment discussion can clarify priorities."
    )

    assert normalize_assessment_naming(text) == (
        "The Strategic Maturity Assessment establishes a baseline. "
        "The assessment identifies gaps, and another assessment discussion can clarify priorities."
    )


def test_framework_title_is_preserved_and_does_not_count_as_assessment_name():
    text = (
        "The Strategic Maturity Assessment Framework is the methodology. "
        "The Strategic Maturity Assessment applies it. "
        "The Strategic Maturity Assessment also identifies gaps."
    )

    assert normalize_assessment_naming(text) == (
        "The Strategic Maturity Assessment Framework is the methodology. "
        "The Strategic Maturity Assessment applies it. "
        "The assessment also identifies gaps."
    )


def test_first_valid_occurrence_is_canonicalized_without_inserting_a_name():
    assert normalize_assessment_naming("strategic maturity assessment is available.") == (
        "Strategic Maturity Assessment is available."
    )
    assert normalize_assessment_naming("The assessment is available.") == (
        "The assessment is available."
    )
    assert normalize_assessment_naming("The Strategic Maturity Assessment Framework explains it.") == (
        "The Strategic Maturity Assessment Framework explains it."
    )


def test_protected_urls_links_citations_code_and_quotations_are_unchanged():
    text = (
        "[Strategic Maturity Assessment](https://example.test/Strategic-Maturity-Assessment) "
        "https://example.test/Strategic-Maturity-Assessment [Strategic Maturity Assessment] "
        "`Strategic Maturity Assessment` \"Strategic Maturity Assessment\" "
        "Strategic Maturity Assessment then Strategic Maturity Assessment.\n"
        "> Strategic Maturity Assessment is a verbatim source quotation."
    )

    expected = (
        "[Strategic Maturity Assessment](https://example.test/Strategic-Maturity-Assessment) "
        "https://example.test/Strategic-Maturity-Assessment [Strategic Maturity Assessment] "
        "`Strategic Maturity Assessment` \"Strategic Maturity Assessment\" "
        "Strategic Maturity Assessment then assessment.\n"
        "> Strategic Maturity Assessment is a verbatim source quotation."
    )
    assert normalize_assessment_naming(text) == expected


def test_normalization_is_idempotent():
    once = normalize_assessment_naming(
        "Strategic Maturity Assessment Framework; Strategic Maturity Assessment; "
        "Strategic Maturity Assessment."
    )
    assert normalize_assessment_naming(once) == once


def test_prompt_builder_includes_the_shared_naming_instruction():
    system_message = ResponsePromptBuilder("Canonical Ivan prompt")._build_system_message()
    assert ASSESSMENT_NAMING_INSTRUCTION in system_message.content
