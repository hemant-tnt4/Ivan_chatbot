"""Schemas for Phase 10 QA orchestration."""

import re
from enum import Enum
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator

from app.response_validation.schemas import ValidationStatus


class QAStatus(str, Enum):
    """Overall QA orchestration status."""
    SUCCESS = "success"
    VALIDATION_WARNING = "validation_warning"
    VALIDATION_FAILED = "validation_failed"
    PIPELINE_ERROR = "pipeline_error"


# GHL contact IDs are alphanumeric strings, typically 20 chars.
# We enforce 10–64 chars and alphanumeric-only.
_CONTACT_ID_RE = re.compile(r"^[A-Za-z0-9]{10,64}$")


class QARequest(BaseModel):
    """
    Request for question answering.

    Contains the user question and optional conversation context.
    """
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User question (max 2000 characters).",
    )
    conversation_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional conversation UUID (max 128 characters).",
    )
    contact_id: Optional[str] = Field(
        default=None,
        description="GHL contact ID: alphanumeric, 10–64 characters.",
    )
    session_id: Optional[str] = Field(
        default=None,
        max_length=255,
        description="Optional session identifier (max 255 characters).",
    )
    request_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional request correlation ID (max 128 characters).",
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("contact_id")
    @classmethod
    def validate_contact_id(cls, v: Optional[str]) -> Optional[str]:
        """Enforce alphanumeric-only, 10–64 characters.

        Do NOT silently modify the value — reject invalid IDs with 422.
        """
        if v is None:
            return v
        if not _CONTACT_ID_RE.match(v):
            raise ValueError(
                "contact_id must be alphanumeric and between 10 and 64 characters."
            )
        return v


class QAResponse(BaseModel):
    """
    Response from QA orchestration.

    Contains the user-facing answer and orchestration metadata.
    """
    answer: str
    status: QAStatus
    conversation_id: Optional[str] = None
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
    validation_summary: Optional[Dict[str, Any]] = None
    error_stage: Optional[str] = None
    error_message: Optional[str] = None
