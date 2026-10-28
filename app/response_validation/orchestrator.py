"""Validation orchestrator for Phase 9."""

from typing import List, Optional

from app.response_validation.base import BaseValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationResult,
    ValidationStatus,
    ValidatorResult
)
from app.response_validation.structural_validator import StructuralValidator
from app.response_validation.guardrail_validator import GuardrailValidator
from app.response_validation.role_policy_validator import RolePolicyValidator
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.numerical_validator import NumericalGroundingValidator
from app.response_validation.action_validator import ActionStateValidator
from app.core.logging import logger


class ResponseValidationOrchestrator:
    """
    Orchestrates response validation across multiple validators.

    Responsibilities:
    - Receive ValidationRequest
    - Execute validators in order
    - Collect validator results
    - Aggregate status
    - Return ValidationResult

    Does NOT:
    - Call FastAPI
    - Call PostgreSQL
    - Call OpenRouter
    - Perform retrieval
    - Execute actions
    - Modify conversations
    - Send response to user
    """

    def __init__(self, validators: Optional[List[BaseValidator]] = None):
        """
        Initialize the orchestrator.

        Args:
            validators: Optional custom list of validators.
                       If not provided, uses default validators.
        """
        if validators is None:
            self.validators = [
                StructuralValidator(),
                GuardrailValidator(),
                GroundingValidator(),
                NumericalGroundingValidator(),
                ActionStateValidator()
            ]
        else:
            self.validators = validators

        logger.info(
            f"ResponseValidationOrchestrator initialized with {len(self.validators)} validators: "
            f"{[v.name for v in self.validators]}"
        )

    def validate(self, request: ValidationRequest) -> ValidationResult:
        """
        Validate the response using all configured validators.

        Args:
            request: Validation request with response and context.

        Returns:
            ValidationResult with aggregated status and all validator results.
        """
        logger.info(
            f"Starting validation for request_id={request.request_id}, "
            f"response_length={len(request.generated_response)}"
        )

        validator_results: List[ValidatorResult] = []
        all_violations: List = []
        all_warnings: List = []

        # Execute each validator
        for validator in self.validators:
            try:
                logger.info(f"Running validator: {validator.name}")
                result = validator.validate(request)
                validator_results.append(result)

                # Collect violations and warnings
                all_violations.extend(result.violations)
                all_warnings.extend(result.warnings)

                logger.info(
                    f"Validator {validator.name} completed: status={result.status.value}, "
                    f"violations={len(result.violations)}, warnings={len(result.warnings)}"
                )

            except Exception as e:
                logger.error(f"Validator {validator.name} failed with error: {e}")
                # Create a failed result for the validator
                failed_result = ValidatorResult(
                    validator=validator.name,
                    status=ValidationStatus.FAIL,
                    violations=[],
                    warnings=[],
                    metadata={"error": str(e)}
                )
                validator_results.append(failed_result)

        # Aggregate overall status
        overall_status = self._aggregate_status(validator_results, all_violations)

        logger.info(
            f"Validation complete: status={overall_status.value}, "
            f"total_violations={len(all_violations)}, total_warnings={len(all_warnings)}"
        )

        return ValidationResult(
            status=overall_status,
            validator_results=validator_results,
            violations=all_violations,
            warnings=all_warnings,
            metadata={
                "validators_executed": len(self.validators),
                "validators_passed": sum(1 for r in validator_results if r.status == ValidationStatus.PASS),
                "validators_warned": sum(1 for r in validator_results if r.status == ValidationStatus.WARNING),
                "validators_failed": sum(1 for r in validator_results if r.status == ValidationStatus.FAIL),
            }
        )

    def _aggregate_status(
        self,
        validator_results: List[ValidatorResult],
        all_violations: List
    ) -> ValidationStatus:
        """
        Aggregate validator results into overall status.

        Policy:
        - Any CRITICAL/ERROR violation → FAIL
        - Warnings only → WARNING
        - No violations → PASS

        Args:
            validator_results: Results from all validators.
            all_violations: All violations collected.

        Returns:
            Aggregated ValidationStatus.
        """
        # Check for any CRITICAL or ERROR violations
        for violation in all_violations:
            if violation.severity.value in ("critical", "error"):
                return ValidationStatus.FAIL

        # Check for any validator that returned FAIL status
        for result in validator_results:
            if result.status == ValidationStatus.FAIL:
                return ValidationStatus.FAIL

        # Check for warnings
        if all_violations:
            return ValidationStatus.WARNING

        # Check for any validator that returned WARNING status
        for result in validator_results:
            if result.status == ValidationStatus.WARNING:
                return ValidationStatus.WARNING

        # All passed
        return ValidationStatus.PASS
