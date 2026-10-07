"""Schemas for Phase 10 QA orchestration."""

from enum import Enum
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field

from app.response_validation.schemas import ValidationStatus


class QAStatus(str, Enum):
    """Overall QA orchestration status."""
    SUCCESS = "success"
    VALIDATION_WARNING = "validation_warning"
    VALIDATION_FAILED = "validation_failed"
    PIPELINE_ERROR = "pipeline_error"


class QARequest(BaseModel):
    """
    Request for question answering.
    
    Contains the user question and optional conversation context.
    """
    question: str
    conversation_id: Optional[str] = None
    request_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class QAResponse(BaseModel):
    """
    Response from QA orchestration.
    
    Contains the user-facing answer and orchestration metadata.
    """
    answer: str
    status: QAStatus
    conversation_id: Optional[str] = None
    session_id: Optional[str] = None
    validation_status: Optional[ValidationStatus] = None
    request_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_successful(self) -> bool:
        """Check if the QA request was successful."""
        return self.status == QAStatus.SUCCESS

    @property
    def has_validation_warning(self) -> bool:
        """Check if validation produced a warning."""
        return self.status == QAStatus.VALIDATION_WARNING


class QAPipelineMetadata(BaseModel):
    """
    Internal metadata about pipeline execution.
    
    Not exposed to end users by default.
    """
    intent_type: Optional[str] = None
    routing_decision: Optional[Dict[str, Any]] = None
    evidence_count: int = 0
    generation_model: Optional[str] = None
    generation_tokens: int = 0
    retrieval_metadata: Optional[Dict[str, Any]] = None
    validation_summary: Optional[Dict[str, Any]] = None
    error_stage: Optional[str] = None
    error_message: Optional[str] = None
