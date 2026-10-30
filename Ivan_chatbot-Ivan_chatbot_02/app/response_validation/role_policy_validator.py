"""Role-policy and task-execution validator for Phase 9."""

from typing import List

from app.core.logging import logger
from app.intelligence.schemas import IntentType
from app.intelligence.task_policy import TaskExecutionPolicy
from app.response_validation.base import BaseValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationSeverity,
    ValidationStatus,
    ValidatorResult,
)


class RolePolicyValidator(BaseValidator):
    """
    Validates that Ivan's responses adhere to the Universal No-Task-Execution Policy.

    Ensures that Ivan behaves consistently as a conversational strategic advisor
    and NEVER executes tasks or outputs completed work deliverables on behalf of users,
    including:
    - Drafted emails, subject lines, messages, letters, or templates
    - Software code blocks, scripts, or debugged implementations
    - Commissioned proposals, reports, or business plans
    - Claims of completed task execution or external actions

    Crucially avoids overblocking:
    - Pure informational questions, explanations, architectural overviews,
      advisory guidance, and diagnostic discussions pass validation.
    """

    def __init__(self):
        """Initialize the role-policy validator."""
        super().__init__(name="role_policy_validator")

    def validate(self, request: ValidationRequest) -> ValidatorResult:
        """
        Validate the response against Ivan's universal no-task-execution role policy.

        Args:
            request: Validation request with response and context.

        Returns:
            ValidatorResult with role policy validation status.
        """
        violations: List = []
        warnings: List = []

        response = request.generated_response
        query = request.current_user_message or ""

        # Check if the query was recognized as a task execution request
        recent_msgs = (
            getattr(request.conversation_context, "recent_messages", None)
            if request.conversation_context
            else None
        )
        is_task_exec = (
            (request.intent_result and request.intent_result.intent_type == IntentType.TASK_EXECUTION)
            or TaskExecutionPolicy.is_task_execution_request(query, recent_msgs)
        )

        # Detect deliverables or task execution claims in the response
        detected_deliverables = TaskExecutionPolicy.detect_deliverable_in_response(
            response=response,
            query=query
        )

        if detected_deliverables:
            # If the query was an execution request OR if explicit deliverable completion was generated
            logger.warning(
                f"RolePolicyValidator: Prohibited deliverable detected in response. "
                f"Deliverables found: {detected_deliverables}, is_task_exec_query={is_task_exec}"
            )
            violations.append(
                self._add_violation(
                    code="TASK_EXECUTION_PROHIBITED",
                    message=(
                        f"Response contains a prohibited deliverable or task execution claim "
                        f"({', '.join(detected_deliverables)}) for user query: '{query[:60]}...'"
                    ),
                    severity=ValidationSeverity.CRITICAL,
                    metadata={"deliverables": detected_deliverables, "query": query}
                )
            )
            return self._create_result(
                status=ValidationStatus.FAIL,
                violations=violations,
                warnings=warnings,
                metadata={"deliverables_detected": detected_deliverables}
            )

        # If user explicitly requested task execution, verify that the response actually redirected
        # rather than just providing a blank or silent agreement
        if is_task_exec:
            # Response should not say "I have done it" or "Done!"
            if not response or len(response.strip()) < 10:
                violations.append(
                    self._add_violation(
                        code="TASK_EXECUTION_EMPTY_REDIRECTION",
                        message="Response to task execution request was empty or lacked guidance.",
                        severity=ValidationSeverity.ERROR
                    )
                )
                return self._create_result(
                    status=ValidationStatus.FAIL,
                    violations=violations,
                    warnings=warnings
                )

        return self._create_result(
            status=ValidationStatus.PASS,
            violations=[],
            warnings=warnings,
            metadata={"role_policy_compliant": True}
        )
