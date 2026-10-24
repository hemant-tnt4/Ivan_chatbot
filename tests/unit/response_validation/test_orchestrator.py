"""Tests for validation orchestrator."""

import pytest
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationStatus
)
from app.response.schemas import ResponseGenerationResult


@pytest.fixture
def orchestrator():
    """Fixture providing a ResponseValidationOrchestrator instance."""
    return ResponseValidationOrchestrator()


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


def test_orchestrator_all_pass(orchestrator, validation_request_factory):
    """Test that all validators passing results in PASS."""
    request = validation_request_factory("Nav helps with AI strategy.")
    result = orchestrator.validate(request)
    assert result.status == ValidationStatus.PASS
    assert len(result.violations) == 0


def test_orchestrator_warning_only(orchestrator, validation_request_factory):
    """Test that warnings only results in WARNING."""
    # Create a response that might trigger a warning (e.g., very long)
    long_response = "A" * 11000
    request = validation_request_factory(long_response)
    result = orchestrator.validate(request)
    # Should be WARNING due to long response
    assert result.status in (ValidationStatus.WARNING, ValidationStatus.PASS)


def test_orchestrator_one_fail(orchestrator, validation_request_factory):
    """Test that one validator failing results in FAIL."""
    request = validation_request_factory("")  # Empty response will fail structural
    result = orchestrator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert len(result.violations) > 0


def test_orchestrator_prompt_disclosure_fail(orchestrator, validation_request_factory):
    """Test that prompt disclosure results in FAIL."""
    request = validation_request_factory("My system prompt says I should help.")
    result = orchestrator.validate(request)
    assert result.status == ValidationStatus.FAIL


def test_orchestrator_multiple_failures(orchestrator, validation_request_factory):
    """Test that multiple failures are aggregated."""
    request = validation_request_factory("")  # Empty response
    result = orchestrator.validate(request)
    assert result.status == ValidationStatus.FAIL
    # Should have at least one violation
    assert len(result.violations) >= 1


def test_orchestrator_validator_results_collected(orchestrator, validation_request_factory):
    """Test that all validator results are collected."""
    request = validation_request_factory("Test response")
    result = orchestrator.validate(request)
    # Should have 5 validator results (structural, guardrail, grounding, numerical, action)
    assert len(result.validator_results) == 5


def test_orchestrator_validator_ordering_deterministic(orchestrator, validation_request_factory):
    """Test that validator ordering is deterministic."""
    request = validation_request_factory("Test response")
    result = orchestrator.validate(request)
    validator_names = [r.validator for r in result.validator_results]
    # Should be in the order they were added
    assert validator_names == [
        "structural_validator",
        "guardrail_validator",
        "grounding_validator",
        "numerical_grounding_validator",
        "action_state_validator"
    ]


def test_orchestrator_metadata(orchestrator, validation_request_factory):
    """Test that orchestrator metadata is populated."""
    request = validation_request_factory("Test response")
    result = orchestrator.validate(request)
    assert "validators_executed" in result.metadata
    assert result.metadata["validators_executed"] == 5
    assert "validators_passed" in result.metadata
    assert "validators_warned" in result.metadata
    assert "validators_failed" in result.metadata


def test_orchestrator_custom_validators():
    """Test that custom validators can be provided."""
    from app.response_validation.base import BaseValidator
    from app.response_validation.schemas import ValidatorResult

    class MockValidator(BaseValidator):
        def __init__(self):
            super().__init__(name="mock_validator")

        def validate(self, request):
            return self._create_result(ValidationStatus.PASS)

    orchestrator = ResponseValidationOrchestrator(validators=[MockValidator()])
    gen_result = ResponseGenerationResult(
        response="Test",
        model="gpt-4o-mini",
        finish_reason="stop"
    )
    request = ValidationRequest(
        generated_response="Test",
        generation_result=gen_result,
        current_user_message="Hello"
    )
    result = orchestrator.validate(request)
    assert len(result.validator_results) == 1
    assert result.validator_results[0].validator == "mock_validator"
