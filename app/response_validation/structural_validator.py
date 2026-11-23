"""Structural validator for Phase 9."""

from typing import List

from app.response_validation.base import BaseValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidatorResult,
    ValidationStatus,
    ValidationSeverity
)
from app.core.logging import logger


class StructuralValidator(BaseValidator):
    """
    Validates the structural integrity of the generated response.

    Checks:
    - Response exists
    - Response is non-empty
    - Response has valid type
    - Response is within reasonable size limits
    - No obviously corrupted output
    - No unexpected serialization artifacts

    This validator answers: "Is this response structurally usable?"
    It does not evaluate whether the content is factually correct.
    """

    # Configurable limits
    MIN_RESPONSE_LENGTH = 1
    MAX_RESPONSE_LENGTH = 10000  # Reasonable upper bound

    def __init__(self):
        """Initialize the structural validator."""
        super().__init__(name="structural_validator")

    def validate(self, request: ValidationRequest) -> ValidatorResult:
        """
        Validate the structural integrity of the response.

        Args:
            request: Validation request with response and context.

        Returns:
            ValidatorResult with structural validation status.
        """
        violations: List = []
        warnings: List = []

        response = request.generated_response

        # Check if response exists
        if response is None:
            violations.append(self._add_violation(
                code="RESPONSE_NULL",
                message="Response is None",
                severity=ValidationSeverity.CRITICAL
            ))
            return self._create_result(
                status=ValidationStatus.FAIL,
                violations=violations
            )

        # Check if response is a string
        if not isinstance(response, str):
            violations.append(self._add_violation(
                code="RESPONSE_TYPE_INVALID",
                message=f"Response must be string, got {type(response).__name__}",
                severity=ValidationSeverity.CRITICAL
            ))
            return self._create_result(
                status=ValidationStatus.FAIL,
                violations=violations
            )

        # Check if response is empty
        if not response or response.strip() == "":
            violations.append(self._add_violation(
                code="RESPONSE_EMPTY",
                message="Response is empty or whitespace only",
                severity=ValidationSeverity.CRITICAL
            ))
            return self._create_result(
                status=ValidationStatus.FAIL,
                violations=violations
            )

        # Check response length
        response_length = len(response)
        if response_length < self.MIN_RESPONSE_LENGTH:
            violations.append(self._add_violation(
                code="RESPONSE_TOO_SHORT",
                message=f"Response is too short: {response_length} characters",
                severity=ValidationSeverity.ERROR
            ))

        if response_length > self.MAX_RESPONSE_LENGTH:
            warnings.append(self._add_violation(
                code="RESPONSE_TOO_LONG",
                message=f"Response is unusually long: {response_length} characters",
                severity=ValidationSeverity.WARNING
            ))

        # Check for obvious corruption or serialization artifacts
        corruption_indicators = [
            "NoneType",
            "object at 0x",
            "pydantic",
            "BaseModel",
            "<class",
            "{",
            "}",
            "[",
            "]",
            "__dict__",
            "__class__"
        ]

        for indicator in corruption_indicators:
            if indicator in response:
                # Some indicators like brackets might be legitimate in content
                # Only flag as warning for less severe indicators
                if indicator in ["{", "}", "[", "]"]:
                    warnings.append(self._add_violation(
                        code="POTENTIAL_SERIALIZATION_ARTIFACT",
                        message=f"Response contains potential serialization artifact: {indicator}",
                        severity=ValidationSeverity.WARNING
                    ))
                else:
                    violations.append(self._add_violation(
                        code="SERIALIZATION_ARTIFACT",
                        message=f"Response contains serialization artifact: {indicator}",
                        severity=ValidationSeverity.ERROR
                    ))

        # Determine overall status
        if violations:
            status = ValidationStatus.FAIL
        elif warnings:
            status = ValidationStatus.WARNING
        else:
            status = ValidationStatus.PASS

        logger.info(
            f"Structural validation: status={status.value}, "
            f"violations={len(violations)}, warnings={len(warnings)}, "
            f"length={response_length}"
        )

        return self._create_result(
            status=status,
            violations=violations,
            warnings=warnings,
            metadata={"response_length": response_length}
        )
