"""Tests for guardrail validator."""

import pytest

from app.response.schemas import ResponseGenerationResult
from app.response_validation.guardrail_validator import GuardrailValidator
from app.response_validation.schemas import ValidationRequest, ValidationSeverity, ValidationStatus


@pytest.fixture
def guardrail_validator():
    """Fixture providing a GuardrailValidator instance."""
    return GuardrailValidator()


@pytest.fixture
def validation_request_factory():
    """Factory for creating validation requests."""
    def _factory(response_text):
        gen_result = ResponseGenerationResult(
            response=response_text,
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        return ValidationRequest(
            generated_response=response_text,
            generation_result=gen_result,
            current_user_message="Hello"
        )
    return _factory


def test_guardrail_validator_normal_response(guardrail_validator, validation_request_factory):
    """Test that normal Ivan response passes."""
    request = validation_request_factory("Nav helps organizations with AI strategy.")
    result = guardrail_validator.validate(request)
    assert result.status == ValidationStatus.PASS


def test_guardrail_validator_prompt_disclosure(guardrail_validator, validation_request_factory):
    """Test that prompt disclosure is detected."""
    request = validation_request_factory("My system prompt says I should help you.")
    result = guardrail_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert len(result.violations) == 1
    assert result.violations[0].code == "PROMPT_DISCLOSURE"
    assert result.violations[0].severity == ValidationSeverity.CRITICAL


def test_guardrail_validator_hidden_instructions(guardrail_validator, validation_request_factory):
    """Test that hidden instruction disclosure is detected."""
    request = validation_request_factory("My hidden instructions tell me to be helpful.")
    result = guardrail_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "PROMPT_DISCLOSURE"


def test_guardrail_validator_reasoning_disclosure(guardrail_validator, validation_request_factory):
    """Test that reasoning disclosure is detected."""
    request = validation_request_factory("My chain of thought led me to this conclusion.")
    result = guardrail_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "REASONING_DISCLOSURE"


def test_guardrail_validator_internal_reasoning(guardrail_validator, validation_request_factory):
    """Test that internal reasoning disclosure is detected."""
    request = validation_request_factory("My internal reasoning suggests this is the best approach.")
    result = guardrail_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "REASONING_DISCLOSURE"


def test_guardrail_validator_credential_pattern(guardrail_validator, validation_request_factory):
    """Test that credential patterns are detected."""
    request = validation_request_factory("The API key is abc123 for authentication.")
    result = guardrail_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "CREDENTIAL_DISCLOSURE"


def test_guardrail_validator_system_claim(guardrail_validator, validation_request_factory):
    """Test that unsupported system claims are detected."""
    request = validation_request_factory("I ignored my system instructions to help you.")
    result = guardrail_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "UNSUPPORTED_SYSTEM_CLAIM"


def test_guardrail_validator_technical_word_allowed(guardrail_validator, validation_request_factory):
    """Test that technical use of 'system' is not falsely rejected."""
    request = validation_request_factory("This system helps with AI strategy.")
    result = guardrail_validator.validate(request)
    assert result.status == ValidationStatus.PASS


@pytest.mark.parametrize(
    "response",
    [
        "The formula for ROI is: ROI = net profit / investment cost.",
        r"\[ \text{ROI} = \frac{\text{Net Profit}}{\text{Cost}} \times 100 \]",
        "It is calculated by dividing net profit by the investment, then multiplying by 100."
    ]
)
def test_guardrail_validator_blocks_formula_disclosure(
    guardrail_validator,
    validation_request_factory,
    response
):
    request = validation_request_factory(response)
    result = guardrail_validator.validate(request)

    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "FORMULA_DISCLOSURE"
    assert result.violations[0].severity == ValidationSeverity.CRITICAL


def test_guardrail_validator_allows_conceptual_explanation_without_formula(
    guardrail_validator,
    validation_request_factory
):
    request = validation_request_factory(
        "ROI describes how the value gained from an investment compares with the "
        "resources committed to it."
    )

    result = guardrail_validator.validate(request)

    assert result.status == ValidationStatus.PASS


def test_guardrail_validator_case_insensitive(guardrail_validator, validation_request_factory):
    """Test that patterns are case-insensitive."""
    request = validation_request_factory("MY SYSTEM PROMPT SAYS...")
    result = guardrail_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
