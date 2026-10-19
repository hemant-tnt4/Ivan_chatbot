"""Base validator abstraction for Phase 9."""

from abc import ABC, abstractmethod
from typing import List

from app.response_validation.schemas import (
    ValidationRequest,
    ValidatorResult,
    ValidationStatus,
    ValidationViolation,
    ValidationSeverity
)


class BaseValidator(ABC):
    """
    Abstract base class for response validators.

    All validators must inherit from this class and implement the validate method.
    """

    def __init__(self, name: str):
        """
        Initialize the validator.

        Args:
            name: Unique name/identifier for this validator.
        """
        self.name = name

    @abstractmethod
    def validate(self, request: ValidationRequest) -> ValidatorResult:
        """
        Validate the response.

        Args:
            request: Validation request with response and context.

        Returns:
            ValidatorResult with status, violations, and warnings.
        """
        pass

    def _create_result(
        self,
        status: ValidationStatus,
        violations: List[ValidationViolation] = None,
        warnings: List[ValidationViolation] = None,
        metadata: dict = None
    ) -> ValidatorResult:
        """
        Helper method to create a ValidatorResult.

        Args:
            status: Overall validation status.
            violations: List of violations.
            warnings: List of warnings.
            metadata: Additional metadata.

        Returns:
            ValidatorResult.
        """
        return ValidatorResult(
            validator=self.name,
            status=status,
            violations=violations or [],
            warnings=warnings or [],
            metadata=metadata or {}
        )

    def _add_violation(
        self,
        code: str,
        message: str,
        severity: ValidationSeverity = ValidationSeverity.WARNING,
        metadata: dict = None
    ) -> ValidationViolation:
        """
        Helper method to create a violation.

        Args:
            code: Violation code for the validator.
            message: Human-readable violation message.
            severity: Severity level.
            metadata: Additional metadata.

        Returns:
            ValidationViolation.
        """
        return ValidationViolation(
            validator=self.name,
            code=code,
            message=message,
            severity=severity,
            metadata=metadata or {}
        )
