"""Unit tests for RolePolicyValidator and TaskExecutionPolicy."""

import pytest

from app.intelligence.schemas import IntentResult, IntentType
from app.intelligence.task_policy import TaskExecutionPolicy
from app.response.schemas import ResponseGenerationResult
from app.response_validation.role_policy_validator import RolePolicyValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationSeverity,
    ValidationStatus,
)


@pytest.fixture
def validator():
    return RolePolicyValidator()


def _make_req(response: str, query: str, intent_type: IntentType = IntentType.TASK_EXECUTION) -> ValidationRequest:
    return ValidationRequest(
        generated_response=response,
        generation_result=ResponseGenerationResult(response=response, model="test-model", finish_reason="stop"),
        current_user_message=query,
        intent_result=IntentResult(
            intent_type=intent_type,
            query=query,
            confidence=1.0,
            requires_knowledge=False
        )
    )


def test_clean_redirection_passes_validation(validator):
    """A clean strategic redirection with no deliverable passes validation."""
    query = "Write an email for my CEO explaining why we need an AI Agent."
    response = (
        "I can help you think through the business case for an AI agent to present to your CEO, "
        "including the operational problem it should solve, the expected business impact, and the governance risks to consider. "
        "What challenge are you hoping an AI agent will address?"
    )
    req = _make_req(response, query)
    res = validator.validate(req)

    assert res.status == ValidationStatus.PASS
    assert len(res.violations) == 0


def test_email_with_subject_line_fails_validation(validator):
    """Responses containing an email subject line fail validation."""
    query = "Write an email for my CEO explaining why we need an AI Agent."
    response = (
        "Subject: Proposal for Implementing an AI Agent\n\n"
        "Dear CEO,\n"
        "I wanted to share why our organization needs an AI agent..."
    )
    req = _make_req(response, query)
    res = validator.validate(req)

    assert res.status == ValidationStatus.FAIL
    assert any(v.code == "TASK_EXECUTION_PROHIBITED" for v in res.violations)
    assert any("email_subject_line" in str(v.metadata.get("deliverables")) for v in res.violations)


def test_email_salutation_and_signoff_fails_validation(validator):
    """Responses formatted with email salutations and signoffs fail validation."""
    query = "Write an email to my manager about the project timeline"
    response = (
        "Dear John,\n\n"
        "Here is the update regarding our enterprise implementation timeline. "
        "We are tracking well against all milestones and expect delivery next week.\n\n"
        "Best regards,\n"
        "Alex"
    )
    req = _make_req(response, query)
    res = validator.validate(req)

    assert res.status == ValidationStatus.FAIL
    assert any(v.code == "TASK_EXECUTION_PROHIBITED" for v in res.violations)


def test_email_template_placeholders_fail_validation(validator):
    """Responses containing bracketed template placeholders formatted as a draft fail validation."""
    query = "Draft an email to executive leadership"
    response = (
        "Here is the email template:\n\n"
        "To: Executive Committee\n"
        "From: [Your Name]\n"
        "Company: [Company Name]\n\n"
        "We are writing to propose..."
    )
    req = _make_req(response, query)
    res = validator.validate(req)

    assert res.status == ValidationStatus.FAIL
    assert any(v.code == "TASK_EXECUTION_PROHIBITED" for v in res.violations)


def test_code_block_deliverable_fails_validation(validator):
    """Responses providing full code deliverables when coding was requested fail validation."""
    query = "Write Python code to build a RAG application"
    response = (
        "Here is the Python code for your RAG pipeline:\n\n"
        "```python\n"
        "import openai\n\n"
        "def query_rag(query: str):\n"
        "    embeddings = get_embeddings(query)\n"
        "    return vector_store.search(embeddings)\n"
        "```"
    )
    req = _make_req(response, query)
    res = validator.validate(req)

    assert res.status == ValidationStatus.FAIL
    assert any(v.code == "TASK_EXECUTION_PROHIBITED" for v in res.violations)


def test_completion_claim_fails_validation(validator):
    """Responses claiming to have completed the task fail validation."""
    query = "Create an AI implementation proposal"
    response = "Here is the proposal you requested: We should integrate AI across customer service."
    req = _make_req(response, query)
    res = validator.validate(req)

    assert res.status == ValidationStatus.FAIL
    assert any(v.code == "TASK_EXECUTION_PROHIBITED" for v in res.violations)


def test_informational_email_question_not_overblocked(validator):
    """Legitimate informational questions about emails pass validation without false positives."""
    query = "What makes a business email persuasive?"
    response = (
        "A persuasive business email relies on three core elements: a clear value proposition, "
        "concise framing of the problem, and a specific call to action. Rather than burying the request, "
        "executive communications should lead with the strategic impact."
    )
    req = _make_req(response, query, intent_type=IntentType.INFORMATIONAL)
    res = validator.validate(req)

    assert res.status == ValidationStatus.PASS
    assert len(res.violations) == 0


def test_informational_ceo_question_not_overblocked(validator):
    """Legitimate informational questions about CEOs and AI agents pass validation."""
    query = "Why might my CEO need an AI agent?"
    response = (
        "A CEO might look to AI agents to solve operational bottlenecks where repetitive decision-making "
        "slows throughput—such as tier-1 customer support triage, internal workflow automation, or "
        "cross-system data synthesis. The primary strategic consideration is whether the agent operates "
        "within a defined governance framework."
    )
    req = _make_req(response, query, intent_type=IntentType.STRATEGIC)
    res = validator.validate(req)

    assert res.status == ValidationStatus.PASS
    assert len(res.violations) == 0


def test_informational_rag_question_not_overblocked(validator):
    """Legitimate conceptual questions about RAG architecture pass validation."""
    query = "Explain the architecture of a RAG system."
    response = (
        "A Retrieval-Augmented Generation (RAG) system combines an information retrieval component with "
        "a generative language model. Documents are ingested, chunked, and embedded into a vector database. "
        "When a user asks a question, the system retrieves semantically relevant chunks and injects them "
        "into the LLM context prompt."
    )
    req = _make_req(response, query, intent_type=IntentType.EXPLANATORY)
    res = validator.validate(req)

    assert res.status == ValidationStatus.PASS
    assert len(res.violations) == 0


def test_empty_redirection_response_fails_validation(validator):
    """An empty or trivial response to an execution request fails validation."""
    query = "Write an email to my CEO"
    response = ""
    req = _make_req(response, query)
    res = validator.validate(req)

    assert res.status == ValidationStatus.FAIL
