"""Schemas for Phase 8 response generation."""

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.conversation.schemas import ConversationContext
from app.intelligence.schemas import IntentResult, RoutingDecision
from app.retrieval.schemas import RetrievedEvidence


class ActionState(str, Enum):
    """Generic action state for external operations."""
    NOT_REQUESTED = "not_requested"
    REQUESTED = "requested"
    PENDING = "pending"
    CONFIRMED = "confirmed"
    FAILED = "failed"
    NOT_AVAILABLE = "not_available"
    NOT_FOUND = "not_found"
    NOT_ATTEMPTED = "not_attempted"


class BookingState(BaseModel):
    """State information for appointment booking."""
    status: ActionState = Field(default=ActionState.NOT_REQUESTED)
    problem_reason_captured: bool = False
    name_captured: bool = False
    email_captured: bool = False
    company_captured: bool = False
    phone_captured: bool = False
    phone_verified: bool = False
    business_name_saved: bool = False
    booking_state_reached: bool = False
    preferred_date_provided: bool = False
    slot_selected: bool = False
    booking_confirmed: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AssessmentState(BaseModel):
    """State information for Strategic Maturity Assessment."""
    status: ActionState = Field(default=ActionState.NOT_REQUESTED)
    assessment_started: bool = False
    assessment_completed: bool = False
    report_available: bool = False
    maturity_score: Optional[int] = None  # 0-100
    maturity_stage: Optional[str] = None
    pillar_scores: Optional[Dict[str, float]] = None  # 1-5 per pillar
    veto_protocol_score: Optional[int] = None  # 0-100
    veto_weakest_factor: Optional[str] = None
    veto_strongest_factor: Optional[str] = None
    lowest_pillar: Optional[str] = None
    pdf_link: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ContactState(BaseModel):
    """State information for contact details."""
    name: Optional[str] = None
    email: Optional[str] = None
    company: Optional[str] = None
    mobile: Optional[str] = None
    phone_verified: bool = False
    business_name_saved: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ExternalState(BaseModel):
    """
    External action and state information provided by the application.

    This represents the current state of external systems and actions
    that the response generator should respect but not execute.
    """
    booking: Optional[BookingState] = None
    assessment: Optional[AssessmentState] = None
    contact: Optional[ContactState] = None
    phone_verified: bool = False
    additional_context: Dict[str, Any] = Field(default_factory=dict)


class ResponseGenerationRequest(BaseModel):
    """
    Request for Ivan response generation.

    Combines all necessary context for generating the final response.
    """
    current_user_message: str
    conversation_context: Optional[ConversationContext] = None
    user_memory: Optional[Dict[str, Any]] = None
    intent_result: Optional[IntentResult] = None
    routing_decision: Optional[RoutingDecision] = None
    retrieved_evidence: List[RetrievedEvidence] = Field(default_factory=list)
    external_state: Optional[ExternalState] = None
    validation_feedback: Optional[str] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    seed: Optional[int] = None
    request_id: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_executor: Optional[Any] = Field(default=None, exclude=True)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ResponseGenerationResult(BaseModel):
    """
    Result of Ivan response generation.

    Contains only the user-facing response and generation metadata.
    """
    response: str
    model: str
    finish_reason: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: Optional[int] = None
    visible_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    request_id: Optional[str] = None
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def usage_summary(self) -> str:
        """Human-readable usage summary."""
        base = f"{self.prompt_tokens} + {self.completion_tokens} = {self.total_tokens} tokens"
        if self.reasoning_tokens is not None:
            return f"{base} (reasoning: {self.reasoning_tokens}, visible: {self.visible_tokens})"
        return base

