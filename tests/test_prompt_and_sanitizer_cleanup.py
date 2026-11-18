import re

from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest


def test_sanitize_response_strips_program_catalog_code():
    cleaned = ConversationQAOrchestrator._sanitize_response_text(
        "program P11, Predictive Intent capabilities improve retention."
    )

    assert "P11" not in cleaned
    assert re.match(r"program Predictive Intent capabilities", cleaned, re.IGNORECASE)


def test_sanitize_response_removes_dangling_evidence_lead_in():
    cleaned = ConversationQAOrchestrator._sanitize_response_text(
        "Predictive capabilities, as mentioned in [Evidence 2], can also improve retention."
    )

    assert cleaned == "Predictive capabilities, can also improve retention."
    assert "as mentioned in" not in cleaned


def test_prompt_places_termination_block_last_and_suppresses_legacy_versions():
    builder = ResponsePromptBuilder(ivan_prompt="Ivan canonical prompt")
    messages = builder.build(ResponseGenerationRequest(current_user_message="How should we proceed?"))
    system_prompt = messages[0].content
    user_prompt = messages[-1].content

    assert "Model & Vendor References" in system_prompt
    assert "GPT-4" in system_prompt
    assert "Claude 3" in system_prompt
    assert "RESPONSE TERMINATION & ANTI-REPETITION (ADVISORY TURNS):" in user_prompt
    assert user_prompt.rstrip().endswith("- Do not reuse a closing sentence that already appeared in a previous assistant turn.")
