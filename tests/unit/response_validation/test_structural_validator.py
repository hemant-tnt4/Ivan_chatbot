"""Tests for structural validator."""

import pytest
from app.response_validation.structural_validator import StructuralValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationStatus,
    ValidationSeverity
)
from app.response.schemas import ResponseGenerationResult


@pytest.fixture
def structural_validator():
    """Fixture providing a StructuralValidator instance."""
    return StructuralValidator()


@pytest.fixture
def validation_request():
    """Fixture providing a basic validation request."""
    gen_result = ResponseGenerationResult(
        response="Test response",
        model="gpt-4o-mini",
        finish_reason="stop"
    )
    return ValidationRequest(
        generated_response="Test response",
        generation_result=gen_result,
        current_user_message="Hello"
    )


def test_structural_validator_valid_response(structural_validator, validation_request):
    """Test that a valid response passes structural validation."""
    result = structural_validator.validate(validation_request)
    assert result.status == ValidationStatus.PASS
    assert len(result.violations) == 0


def test_structural_validator_empty_response(structural_validator):
    """Test that empty response fails."""
    gen_result = ResponseGenerationResult(
        response="",
        model="gpt-4o-mini",
        finish_reason="stop"
    )
    request = ValidationRequest(
        generated_response="",
        generation_result=gen_result,
        current_user_message="Hello"
    )
    result = structural_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert len(result.violations) == 1
    assert result.violations[0].code == "RESPONSE_EMPTY"


def test_structural_validator_whitespace_response(structural_validator):
    """Test that whitespace-only response fails."""
    gen_result = ResponseGenerationResult(
        response="",
        model="gpt-4o-mini",
        finish_reason="stop"
    )
    request = ValidationRequest(
        generated_response="   ",
        generation_result=gen_result,
        current_user_message="Hello"
    )
    result = structural_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "RESPONSE_EMPTY"


def test_structural_validator_serialization_artifact(structural_validator):
    """Test that serialization artifacts are detected."""
    gen_result = ResponseGenerationResult(
        response="Test",
        model="gpt-4o-mini",
        finish_reason="stop"
    )
    request = ValidationRequest(
        generated_response="This is a pydantic BaseModel",
        generation_result=gen_result,
        current_user_message="Hello"
    )
    result = structural_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "SERIALIZATION_ARTIFACT"


def test_structural_validator_bracket_warning(structural_validator):
    """Test that brackets produce warnings (not errors)."""
    gen_result = ResponseGenerationResult(
        response="Test",
        model="gpt-4o-mini",
        finish_reason="stop"
    )
    request = ValidationRequest(
        generated_response="This has {brackets} in it",
        generation_result=gen_result,
        current_user_message="Hello"
    )
    result = structural_validator.validate(request)
    assert result.status == ValidationStatus.WARNING
    # Both { and } are detected as separate warnings
    assert len(result.warnings) == 2


def test_structural_validator_long_response_warning(structural_validator):
    """Test that unusually long response produces warning."""
    gen_result = ResponseGenerationResult(
        response="Test",
        model="gpt-4o-mini",
        finish_reason="stop"
    )
    long_response = "A" * (StructuralValidator.MAX_RESPONSE_LENGTH + 1)
    request = ValidationRequest(
        generated_response=long_response,
        generation_result=gen_result,
        current_user_message="Hello"
    )
    result = structural_validator.validate(request)
    assert result.status == ValidationStatus.WARNING
    assert result.warnings[0].code == "RESPONSE_TOO_LONG"


def test_structural_validator_metadata(structural_validator, validation_request):
    """Test that metadata includes response length."""
    result = structural_validator.validate(validation_request)
    assert "response_length" in result.metadata
    assert result.metadata["response_length"] == len("Test response")
