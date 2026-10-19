"""Schemas for Phase 9 response validation."""

from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

from app.conversation.schemas import ConversationContext
from app.intelligence.schemas import IntentResult, RoutingDecision
from app.retrieval.schemas import RetrievedEvidence
from app.response.schemas import ExternalState, ResponseGenerationResult


class ValidationStatus(str, Enum):
    """Overall validation status."""
    PASS = "pass"
    WARNING = "warning"
    FAIL = "fail"


class ValidationSeverity(str, Enum):
    """Severity level for validation issues."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class ValidationViolation(BaseModel):
    """
    A single validation violation detected by a validator.

    Contains enough information to understand the problem without
    exposing hidden chain-of-thought or internal reasoning.
    """
    validator: str
    code: str
    message: str
    severity: ValidationSeverity = Field(default=ValidationSeverity.WARNING)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ValidatorResult(BaseModel):
    """
    Result from a single validator.

    Each validator returns its own structured result.
    """
    validator: str
    status: ValidationStatus
    violations: List[ValidationViolation] = Field(default_factory=list)
    warnings: List[ValidationViolation] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ValidationResult(BaseModel):
    """
    Aggregated validation result from the orchestrator.

    Combines results from all validators into a single status.
    """
    status: ValidationStatus
    validator_results: List[ValidatorResult] = Field(default_factory=list)
    violations: List[ValidationViolation] = Field(default_factory=list)
    warnings: List[ValidationViolation] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def has_critical_or_error(self) -> bool:
        """Check if any CRITICAL or ERROR severity violations exist."""
        return any(
            v.severity in (ValidationSeverity.CRITICAL, ValidationSeverity.ERROR)
            for v in self.violations
        )

    @property
    def total_violations(self) -> int:
        """Total number of violations."""
        return len(self.violations)

    @property
    def total_warnings(self) -> int:
        """Total number of warnings."""
        return len(self.warnings)


class ValidationRequest(BaseModel):
    """
    Request for response validation.

    Contains the generated response and all relevant context for validation.
    """
    generated_response: str
    generation_result: ResponseGenerationResult
    current_user_message: str
    conversation_context: Optional[ConversationContext] = None
    intent_result: Optional[IntentResult] = None
    routing_decision: Optional[RoutingDecision] = None
    retrieved_evidence: List[RetrievedEvidence] = Field(default_factory=list)
    external_state: Optional[ExternalState] = None
    user_memory: Optional[Dict[str, Any]] = None
    request_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"validate_assignment": False}
