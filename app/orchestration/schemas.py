"""Schemas for Phase 10 QA orchestration."""

import re
from enum import Enum
from typing import Any, Dict, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.response_validation.schemas import ValidationStatus
from app.response.punctuation_sanitizer import sanitize_em_dashes


class QAStatus(str, Enum):
    """Overall QA orchestration status."""
    SUCCESS = "success"
    VALIDATION_WARNING = "validation_warning"
    VALIDATION_FAILED = "validation_failed"
    PIPELINE_ERROR = "pipeline_error"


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
    conversation_id: Optional[str] = None
    session_id: Optional[str] = None
    contact_id: Optional[str] = None
    request_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        try:
            return str(UUID(value))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("conversation_id must be a valid UUID") from exc

    @field_validator("contact_id")
    @classmethod
    def validate_contact_id(cls, v: Optional[str]) -> Optional[str]:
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
    session_id: Optional[str] = None
    validation_status: Optional[ValidationStatus] = None
    request_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("answer", mode="before")
    @classmethod
    def sanitize_answer_em_dashes(cls, v: Any) -> Any:
        """Ensure no Unicode em dash (\\u2014) is ever present in user-facing answers."""
        if isinstance(v, str):
            return sanitize_em_dashes(v)
        return v

    @property
    def is_successful(self) -> bool:
        """Check if the QA request was successful."""
        return self.status == QAStatus.SUCCESS

    @property
    def has_validation_warning(self) -> bool:
        """Check if validation produced a warning."""
        return self.status == QAStatus.VALIDATION_WARNING

    def to_public_response(self) -> "QAResponse":
        """
        Return a safe public projection of the response.

        Strips internal execution telemetry (pipeline_metadata, model names,
        token economics, routing traces, and validator internals) from public exposure
        while preserving all user-facing fields and frontend contract properties.
        """
        public_meta = {
            k: v for k, v in (self.metadata or {}).items()
            if k != "pipeline_metadata"
        }
        return QAResponse(
            answer=self.answer,
            status=self.status,
            conversation_id=self.conversation_id,
            session_id=self.session_id,
            validation_status=self.validation_status,
            request_id=self.request_id,
            metadata=public_meta
        )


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
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: Optional[int] = None
    visible_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    is_truncated: bool = False
    cached_tokens: int = 0
    llm_call_count: int = 0
    embedding_tokens: int = 0
    embedding_cost_usd: float = 0.0
    generation_cost_usd: float = 0.0
    total_estimated_cost_usd: float = 0.0
    cost_breakdown: Dict[str, Any] = Field(default_factory=dict)
    retrieval_metadata: Optional[Dict[str, Any]] = None
    retrieved_evidence_debug: Optional[list[Dict[str, Any]]] = None
    validation_summary: Optional[Dict[str, Any]] = None
    lead_intent_state: Optional[str] = None
    objection_active: bool = False
    error_stage: Optional[str] = None
    error_message: Optional[str] = None
