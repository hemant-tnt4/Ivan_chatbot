"""Unit tests for Phase 9 validation schemas."""

import pytest
from app.response_validation.schemas import (
    ValidationStatus,
    ValidationSeverity,
    ValidationViolation,
    ValidatorResult,
    ValidationResult,
    ValidationRequest
)
from app.conversation.schemas import ConversationContext
from app.intelligence.schemas import IntentResult, IntentType
from app.retrieval.schemas import RetrievedEvidence
from app.response.schemas import ExternalState, ResponseGenerationResult


def test_validation_status_enum():
    """Test ValidationStatus enum values."""
    assert ValidationStatus.PASS.value == "pass"
    assert ValidationStatus.WARNING.value == "warning"
    assert ValidationStatus.FAIL.value == "fail"


def test_validation_severity_enum():
    """Test ValidationSeverity enum values."""
    assert ValidationSeverity.INFO.value == "info"
    assert ValidationSeverity.WARNING.value == "warning"
    assert ValidationSeverity.ERROR.value == "error"
    assert ValidationSeverity.CRITICAL.value == "critical"


def test_validation_violation():
    """Test ValidationViolation creation."""
    violation = ValidationViolation(
        validator="test_validator",
        code="TEST_CODE",
        message="Test violation message",
        severity=ValidationSeverity.WARNING
    )
    assert violation.validator == "test_validator"
    assert violation.code == "TEST_CODE"
    assert violation.message == "Test violation message"
    assert violation.severity == ValidationSeverity.WARNING


def test_validator_result():
    """Test ValidatorResult creation."""
    violation = ValidationViolation(
        validator="test_validator",
        code="TEST_CODE",
        message="Test violation"
    )
    result = ValidatorResult(
        validator="test_validator",
        status=ValidationStatus.FAIL,
        violations=[violation]
    )
    assert result.validator == "test_validator"
    assert result.status == ValidationStatus.FAIL
    assert len(result.violations) == 1
    assert result.violations[0].code == "TEST_CODE"


def test_validation_result():
    """Test ValidationResult creation."""
    violation = ValidationViolation(
        validator="test_validator",
        code="TEST_CODE",
        message="Test violation"
    )
    validator_result = ValidatorResult(
        validator="test_validator",
        status=ValidationStatus.FAIL,
        violations=[violation]
    )
    result = ValidationResult(
        status=ValidationStatus.FAIL,
        validator_results=[validator_result],
        violations=[violation]
    )
    assert result.status == ValidationStatus.FAIL
    assert len(result.validator_results) == 1
    assert len(result.violations) == 1


def test_validation_result_has_critical_or_error():
    """Test has_critical_or_error property."""
    # With CRITICAL
    violation_critical = ValidationViolation(
        validator="test",
        code="TEST",
        message="Test",
        severity=ValidationSeverity.CRITICAL
    )
    result = ValidationResult(
        status=ValidationStatus.FAIL,
        violations=[violation_critical]
    )
    assert result.has_critical_or_error is True

    # With ERROR
    violation_error = ValidationViolation(
        validator="test",
        code="TEST",
        message="Test",
        severity=ValidationSeverity.ERROR
    )
    result = ValidationResult(
        status=ValidationStatus.FAIL,
        violations=[violation_error]
    )
    assert result.has_critical_or_error is True

    # With WARNING only
    violation_warning = ValidationViolation(
        validator="test",
        code="TEST",
        message="Test",
        severity=ValidationSeverity.WARNING
    )
    result = ValidationResult(
        status=ValidationStatus.WARNING,
        violations=[violation_warning]
    )
    assert result.has_critical_or_error is False


def test_validation_result_totals():
    """Test total_violations and total_warnings properties."""
    violations = [
        ValidationViolation(validator="test", code="V1", message="V1"),
        ValidationViolation(validator="test", code="V2", message="V2")
    ]
    warnings = [
        ValidationViolation(validator="test", code="W1", message="W1")
    ]
    result = ValidationResult(
        status=ValidationStatus.FAIL,
        violations=violations,
        warnings=warnings
    )
    assert result.total_violations == 2
    assert result.total_warnings == 1


def test_validation_request_minimal():
    """Test ValidationRequest with minimal fields."""
    gen_result = ResponseGenerationResult(
        response="Test response",
        model="gpt-4o-mini",
        finish_reason="stop"
    )
    request = ValidationRequest(
        generated_response="Test response",
        generation_result=gen_result,
        current_user_message="Hello"
    )
    assert request.generated_response == "Test response"
    assert request.current_user_message == "Hello"
    assert request.conversation_context is None
    assert request.intent_result is None
    assert request.routing_decision is None
    assert request.retrieved_evidence == []
    assert request.external_state is None


def test_validation_request_full():
    """Test ValidationRequest with all fields."""
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="What is SMAF?",
        confidence=0.9
    )
    evidence = RetrievedEvidence(
        chunk_id="chunk1",
        document_id="doc1",
        document_name="SMAF 5x5",
        content="SMAF content...",
        source_type="FRAMEWORK",
        scope_type="shared",
        token_count=100,
        similarity_score=0.95
    )
    external_state = ExternalState(phone_verified=True)
    gen_result = ResponseGenerationResult(
        response="Test response",
        model="gpt-4o-mini",
        finish_reason="stop"
    )

    request = ValidationRequest(
        generated_response="Test response",
        generation_result=gen_result,
        current_user_message="What is SMAF?",
        intent_result=intent,
        retrieved_evidence=[evidence],
        external_state=external_state,
        request_id="test-123"
    )

    assert request.generated_response == "Test response"
    assert request.intent_result.intent_type == IntentType.INFORMATIONAL
    assert len(request.retrieved_evidence) == 1
    assert request.external_state.phone_verified is True
    assert request.request_id == "test-123"
