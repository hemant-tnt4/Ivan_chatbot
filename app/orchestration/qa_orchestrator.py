import re
import uuid
from typing import Any, Dict, List, Optional
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.assessment.service import AssessmentService
from app.booking.schemas import BookingStatus
from app.booking.service import AppointmentBookingService
from app.db.models import AppointmentModel
from app.context.assembler import ContextAssembler
from app.conversation.guest_sessions import (
    ConversationAccessError,
    GuestSession,
    GuestSessionService,
)
from app.conversation.schemas import MessageRole
from app.conversation.service import ConversationContextService
from app.conversation.user_memory import UserMemoryService
from app.core.config import settings
from app.core.exceptions import AIEngineException
from app.core.logging import logger
from app.db.repositories.documents import DocumentRepository
from ingestion.loader import calculate_content_hash
from ingestion.loader import calculate_content_hash
from app.intelligence.intent_analyzer import IntentAnalysisInput, IntentAnalyzer
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentResult, IntentType
from app.orchestration.schemas import QAPipelineMetadata, QARequest, QAResponse, QAStatus
from app.response.generator import ResponseGenerator
from app.response.schemas import (
    ActionState,
    AssessmentState,
    BookingState,
    ExternalState,
    ResponseGenerationRequest,
    ResponseGenerationResult,
)
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.schemas import ValidationRequest, ValidationStatus
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalResult
from app.llm.pricing import calculate_embedding_cost
from app.core.token_counter import get_token_counter


def _is_assessment_active(assessment_state: Optional[Any]) -> bool:
    """
    Check if assessment state was actively referenced or used.
    Null-guards every property access on assessment_state.

    Edge case decision:
    An assessment in PENDING, FAILED, or REQUESTED state that is present in the prompt
    is treated as active dynamic assessment data (recording its status in assessment_context)
    rather than silently classifying the turn as NOT_APPLICABLE.
    """
    if assessment_state is None:
        return False

    status_val = None
    if isinstance(assessment_state, dict):
        raw_status = assessment_state.get("status")
        has_scores = bool(
            assessment_state.get("maturity_score") is not None
            or assessment_state.get("report_available")
            or assessment_state.get("pillar_scores")
        )
    else:
        raw_status = getattr(assessment_state, "status", None)
        has_scores = bool(
            getattr(assessment_state, "maturity_score", None) is not None
            or getattr(assessment_state, "report_available", False)
            or getattr(assessment_state, "pillar_scores", None)
        )

    if hasattr(raw_status, "value"):
        status_val = str(raw_status.value).lower()
    elif raw_status is not None:
        status_val = str(raw_status).lower()

    if status_val in {"confirmed", "pending", "failed", "requested"}:
        return True

    return has_scores


def classify_source(
    retrieved_evidence: Optional[List[Any]],
    assessment_state: Optional[Any]
) -> str:
    """
    Pure function to classify the source of an assistant response into one of four
    Phase 1 categories: STATIC_KB, DYNAMIC_ASSESSMENT, MIXED, or NOT_APPLICABLE.

    PROVENANCE_UNAVAILABLE is derived at read-time for legacy messages lacking
    provenance_version; it is never written here.
    """
    has_kb = bool(retrieved_evidence and len(retrieved_evidence) > 0)
    has_assessment = _is_assessment_active(assessment_state)

    if has_kb and has_assessment:
        return "MIXED"
    elif has_kb and not has_assessment:
        return "STATIC_KB"
    elif not has_kb and has_assessment:
        return "DYNAMIC_ASSESSMENT"
    else:
        return "NOT_APPLICABLE"


def build_provenance_payload(
    retrieved_evidence: Optional[List[Any]],
    assessment_state: Optional[Any],
    memory_used: bool = False,
    max_chunk_chars: Optional[int] = None,
    contact_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Builds the standardized Phase 1 provenance payload stored in message metadata.

    Edge case decisions:
    1. Memory influence: If stored user memory influenced the answer, record `memory_used: True`
       without changing the source classification (which strictly reflects knowledge / assessment sources).
    2. Pending/Failed assessment: If an assessment in pending or failed state is referenced in the prompt,
       its status is recorded in `assessment_context` and classified as DYNAMIC_ASSESSMENT (or MIXED)
       instead of silently classifying as NOT_APPLICABLE.
    3. Content hash: Every retrieved chunk includes `content_hash` computed over the full un-truncated
       chunk text using canonical SHA-256 (identical to ingestion hashing).
    4. Contact ID: If provided from authoritative runtime context, recorded in `assessment_context`.
    """
    classification = classify_source(retrieved_evidence, assessment_state)
    max_chars = max_chunk_chars or settings.PROVENANCE_MAX_CHUNK_CONTENT_LENGTH

    chunks_payload: List[Dict[str, Any]] = []
    if retrieved_evidence:
        for c in retrieved_evidence:
            if isinstance(c, dict):
                cid = str(c.get("chunk_id", ""))
                did = str(c.get("document_id", ""))
                dname = str(c.get("document_name", ""))
                hpath = c.get("heading_path")
                sim = float(c.get("similarity_score", 0.0))
                tokens = int(c.get("token_count", 0))
                is_ctx = bool(c.get("is_context", True))
                raw_text = str(c.get("content", ""))
            else:
                cid = str(getattr(c, "chunk_id", ""))
                did = str(getattr(c, "document_id", ""))
                dname = str(getattr(c, "document_name", ""))
                hpath = getattr(c, "heading_path", None)
                sim = float(getattr(c, "similarity_score", 0.0))
                tokens = int(getattr(c, "token_count", 0))
                is_ctx = bool(getattr(c, "is_context", True))
                raw_text = str(getattr(c, "content", ""))

            # Calculate content hash on original full content before any snapshot truncation
            chunk_hash = calculate_content_hash(raw_text)

            is_truncated = len(raw_text) > max_chars
            content = raw_text[:max_chars] if is_truncated else raw_text

            chunks_payload.append({
                "chunk_id": cid,
                "document_id": did,
                "document_name": dname,
                "heading_path": hpath,
                "similarity_score": sim,
                "token_count": tokens,
                "is_context": is_ctx,
                "content": content,
                "content_hash": chunk_hash,
                "truncated": is_truncated,
            })

    assessment_context: Optional[Dict[str, Any]] = None
    if _is_assessment_active(assessment_state):
        if isinstance(assessment_state, dict):
            raw_status = assessment_state.get("status")
            status_val = (
                raw_status.value if hasattr(raw_status, "value")
                else str(raw_status).lower() if raw_status else "not_requested"
            )
            assessment_context = {
                "status": status_val,
                "contact_id": contact_id or assessment_state.get("contact_id"),
                "maturity_score": assessment_state.get("maturity_score"),
                "maturity_stage": assessment_state.get("maturity_stage"),
                "pillar_scores": assessment_state.get("pillar_scores"),
                "lowest_pillar": assessment_state.get("lowest_pillar"),
                "veto_protocol_score": assessment_state.get("veto_protocol_score"),
                "veto_weakest_factor": assessment_state.get("veto_weakest_factor"),
                "veto_strongest_factor": assessment_state.get("veto_strongest_factor"),
                "report_available": bool(assessment_state.get("report_available", False)),
                "pdf_link": assessment_state.get("pdf_link"),
            }
        else:
            raw_status = getattr(assessment_state, "status", None)
            status_val = (
                raw_status.value if hasattr(raw_status, "value")
                else str(raw_status).lower() if raw_status else "not_requested"
            )
            assessment_context = {
                "status": status_val,
                "contact_id": contact_id or getattr(assessment_state, "contact_id", None),
                "maturity_score": getattr(assessment_state, "maturity_score", None),
                "maturity_stage": getattr(assessment_state, "maturity_stage", None),
                "pillar_scores": getattr(assessment_state, "pillar_scores", None),
                "lowest_pillar": getattr(assessment_state, "lowest_pillar", None),
                "veto_protocol_score": getattr(assessment_state, "veto_protocol_score", None),
                "veto_weakest_factor": getattr(assessment_state, "veto_weakest_factor", None),
                "veto_strongest_factor": getattr(assessment_state, "veto_strongest_factor", None),
                "report_available": bool(getattr(assessment_state, "report_available", False)),
                "pdf_link": getattr(assessment_state, "pdf_link", None),
            }

    return {
        "provenance_version": 1,
        "source_classification": classification,
        "retrieved_chunks": chunks_payload,
        "assessment_context": assessment_context,
        "memory_used": bool(memory_used),
    }


def get_message_provenance(msg_metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extracts or derives provenance from message metadata.
    If provenance_version is missing (e.g. legacy messages), derives
    source_classification as PROVENANCE_UNAVAILABLE.
    """
    meta = msg_metadata or {}
    if "provenance_version" not in meta:
        return {
            "provenance_version": None,
            "source_classification": "PROVENANCE_UNAVAILABLE",
            "retrieved_chunks": [],
            "assessment_context": None,
            "memory_used": False,
        }
    return {
        "provenance_version": meta.get("provenance_version", 1),
        "source_classification": meta.get("source_classification", "PROVENANCE_UNAVAILABLE"),
        "retrieved_chunks": meta.get("retrieved_chunks", []),
        "assessment_context": meta.get("assessment_context"),
        "memory_used": meta.get("memory_used", False),
    }


def _is_assessment_active(assessment_state: Optional[Any]) -> bool:
    """
    Check if assessment state was actively referenced or used.
    Null-guards every property access on assessment_state.

    Edge case decision:
    An assessment in PENDING, FAILED, or REQUESTED state that is present in the prompt
    is treated as active dynamic assessment data (recording its status in assessment_context)
    rather than silently classifying the turn as NOT_APPLICABLE.
    """
    if assessment_state is None:
        return False

    status_val = None
    if isinstance(assessment_state, dict):
        raw_status = assessment_state.get("status")
        has_scores = bool(
            assessment_state.get("maturity_score") is not None
            or assessment_state.get("report_available")
            or assessment_state.get("pillar_scores")
        )
    else:
        raw_status = getattr(assessment_state, "status", None)
        has_scores = bool(
            getattr(assessment_state, "maturity_score", None) is not None
            or getattr(assessment_state, "report_available", False)
            or getattr(assessment_state, "pillar_scores", None)
        )

    if hasattr(raw_status, "value"):
        status_val = str(raw_status.value).lower()
    elif raw_status is not None:
        status_val = str(raw_status).lower()

    if status_val in {"confirmed", "pending", "failed", "requested"}:
        return True

    return has_scores


def classify_source(
    retrieved_evidence: Optional[List[Any]],
    assessment_state: Optional[Any]
) -> str:
    """
    Pure function to classify the source of an assistant response into one of four
    Phase 1 categories: STATIC_KB, DYNAMIC_ASSESSMENT, MIXED, or NOT_APPLICABLE.

    PROVENANCE_UNAVAILABLE is derived at read-time for legacy messages lacking
    provenance_version; it is never written here.
    """
    has_kb = bool(retrieved_evidence and len(retrieved_evidence) > 0)
    has_assessment = _is_assessment_active(assessment_state)

    if has_kb and has_assessment:
        return "MIXED"
    elif has_kb and not has_assessment:
        return "STATIC_KB"
    elif not has_kb and has_assessment:
        return "DYNAMIC_ASSESSMENT"
    else:
        return "NOT_APPLICABLE"


def build_provenance_payload(
    retrieved_evidence: Optional[List[Any]],
    assessment_state: Optional[Any],
    memory_used: bool = False,
    max_chunk_chars: Optional[int] = None,
    contact_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Builds the standardized Phase 1 provenance payload stored in message metadata.

    Edge case decisions:
    1. Memory influence: If stored user memory influenced the answer, record `memory_used: True`
       without changing the source classification (which strictly reflects knowledge / assessment sources).
    2. Pending/Failed assessment: If an assessment in pending or failed state is referenced in the prompt,
       its status is recorded in `assessment_context` and classified as DYNAMIC_ASSESSMENT (or MIXED)
       instead of silently classifying as NOT_APPLICABLE.
    3. Content hash: Every retrieved chunk includes `content_hash` computed over the full un-truncated
       chunk text using canonical SHA-256 (identical to ingestion hashing).
    4. Contact ID: If provided from authoritative runtime context, recorded in `assessment_context`.
    """
    classification = classify_source(retrieved_evidence, assessment_state)
    max_chars = max_chunk_chars or settings.PROVENANCE_MAX_CHUNK_CONTENT_LENGTH

    chunks_payload: List[Dict[str, Any]] = []
    if retrieved_evidence:
        for c in retrieved_evidence:
            if isinstance(c, dict):
                cid = str(c.get("chunk_id", ""))
                did = str(c.get("document_id", ""))
                dname = str(c.get("document_name", ""))
                hpath = c.get("heading_path")
                sim = float(c.get("similarity_score", 0.0))
                tokens = int(c.get("token_count", 0))
                is_ctx = bool(c.get("is_context", True))
                raw_text = str(c.get("content", ""))
            else:
                cid = str(getattr(c, "chunk_id", ""))
                did = str(getattr(c, "document_id", ""))
                dname = str(getattr(c, "document_name", ""))
                hpath = getattr(c, "heading_path", None)
                sim = float(getattr(c, "similarity_score", 0.0))
                tokens = int(getattr(c, "token_count", 0))
                is_ctx = bool(getattr(c, "is_context", True))
                raw_text = str(getattr(c, "content", ""))

            # Calculate content hash on original full content before any snapshot truncation
            chunk_hash = calculate_content_hash(raw_text)

            is_truncated = len(raw_text) > max_chars
            content = raw_text[:max_chars] if is_truncated else raw_text

            chunks_payload.append({
                "chunk_id": cid,
                "document_id": did,
                "document_name": dname,
                "heading_path": hpath,
                "similarity_score": sim,
                "token_count": tokens,
                "is_context": is_ctx,
                "content": content,
                "content_hash": chunk_hash,
                "truncated": is_truncated,
            })

    assessment_context: Optional[Dict[str, Any]] = None
    if _is_assessment_active(assessment_state):
        if isinstance(assessment_state, dict):
            raw_status = assessment_state.get("status")
            status_val = (
                raw_status.value if hasattr(raw_status, "value")
                else str(raw_status).lower() if raw_status else "not_requested"
            )
            assessment_context = {
                "status": status_val,
                "contact_id": contact_id or assessment_state.get("contact_id"),
                "maturity_score": assessment_state.get("maturity_score"),
                "maturity_stage": assessment_state.get("maturity_stage"),
                "pillar_scores": assessment_state.get("pillar_scores"),
                "lowest_pillar": assessment_state.get("lowest_pillar"),
                "veto_protocol_score": assessment_state.get("veto_protocol_score"),
                "veto_weakest_factor": assessment_state.get("veto_weakest_factor"),
                "veto_strongest_factor": assessment_state.get("veto_strongest_factor"),
                "report_available": bool(assessment_state.get("report_available", False)),
                "pdf_link": assessment_state.get("pdf_link"),
            }
        else:
            raw_status = getattr(assessment_state, "status", None)
            status_val = (
                raw_status.value if hasattr(raw_status, "value")
                else str(raw_status).lower() if raw_status else "not_requested"
            )
            assessment_context = {
                "status": status_val,
                "contact_id": contact_id or getattr(assessment_state, "contact_id", None),
                "maturity_score": getattr(assessment_state, "maturity_score", None),
                "maturity_stage": getattr(assessment_state, "maturity_stage", None),
                "pillar_scores": getattr(assessment_state, "pillar_scores", None),
                "lowest_pillar": getattr(assessment_state, "lowest_pillar", None),
                "veto_protocol_score": getattr(assessment_state, "veto_protocol_score", None),
                "veto_weakest_factor": getattr(assessment_state, "veto_weakest_factor", None),
                "veto_strongest_factor": getattr(assessment_state, "veto_strongest_factor", None),
                "report_available": bool(getattr(assessment_state, "report_available", False)),
                "pdf_link": getattr(assessment_state, "pdf_link", None),
            }

    return {
        "provenance_version": 1,
        "source_classification": classification,
        "retrieved_chunks": chunks_payload,
        "assessment_context": assessment_context,
        "memory_used": bool(memory_used),
    }


def get_message_provenance(msg_metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extracts or derives provenance from message metadata.
    If provenance_version is missing (e.g. legacy messages), derives
    source_classification as PROVENANCE_UNAVAILABLE.
    """
    meta = msg_metadata or {}
    if "provenance_version" not in meta:
        return {
            "provenance_version": None,
            "source_classification": "PROVENANCE_UNAVAILABLE",
            "retrieved_chunks": [],
            "assessment_context": None,
            "memory_used": False,
        }
    return {
        "provenance_version": meta.get("provenance_version", 1),
        "source_classification": meta.get("source_classification", "PROVENANCE_UNAVAILABLE"),
        "retrieved_chunks": meta.get("retrieved_chunks", []),
        "assessment_context": meta.get("assessment_context"),
        "memory_used": meta.get("memory_used", False),
    }


class QAOrchestrationError(AIEngineException):
    """Raised when QA orchestration fails."""
    pass


class ConversationQAOrchestrator:
    """
    Orchestrates the complete question-answering pipeline.

    Pipeline:
    1. Receive user question
    2. Load conversation context (if conversation_id provided)
    3. Intent analysis (Phase 7)
    4. KB routing (Phase 7)
    5. Knowledge retrieval (Phase 3)
    6. Context assembly (Phase 5)
    7. Ivan response generation (Phase 8)
    8. Response validation (Phase 9)
    9. Return final answer

    Responsibilities:
    - Coordinate existing Phase 1-9 components
    - Execute pipeline in correct order
    - Handle errors appropriately
    - Return structured QA response

    Does NOT:
    - Implement duplicate retrieval/routing/validation logic
    - Call OpenRouter directly
    - Access PostgreSQL directly
    - Execute GHL actions
    - Automatically regenerate on validation failure
    """

    EXPLICIT_CONSENT_BOOKING_PATTERN = re.compile(
        r"\b(?:yes\s*,?\s*(?:please\s+)?(?:book|schedule|set\s+up)|"
        r"please\s+book\s+(?:me\s+)?(?:an?\s+)?(?:appointment|meeting|call|session|consultation)|"
        r"yes\s*,?\s*(?:i'd|i\s+would)\s+like\s+to\s+book)\b",
        re.IGNORECASE
    )
    CONFIRMATION_AFFIRMATIVE_PATTERN = re.compile(
        r"^(?:yes|sure|please|yes\s+please|yep|yeah|definitely|that\s+would\s+be\s+great|i\s+would|sounds\s+good|ok|okay|certainly)\b|"
        r"\b(?:yes\s+please|book\s+it|let's\s+do\s+it|please\s+book)\b",
        re.IGNORECASE
    )
    CONFIRMATION_DECLINATION_PATTERN = re.compile(
        r"^(?:no|nope|not\s+now|not\s+right\s+now|no\s+thanks|no\s+thank\s+you|never\s+mind|don't\s+book|do\s+not\s+book)\b|"
        r"\b(?:no|nope|not\s+now|not\s+right\s+now|no\s+thanks|no\s+thank\s+you|just\s+(?:want\s+)?information|only\s+(?:want\s+)?information|just\s+curious|don't\s+book|do\s+not\s+book)\b",
        re.IGNORECASE
    )
    CONFIRMATION_AMBIGUOUS_PATTERN = re.compile(
        r"^(?:maybe|perhaps|not\s+sure|i'm\s+not\s+sure|i\s+don't\s+know|possibly|depends|might\s+be)[.?!]?$",
        re.IGNORECASE
    )

    _NAV_RESIDENCE_PRIVACY_PATTERN = re.compile(
        r"\b(?:"
        r"where\s+(?:(?:does|is|do)\s+nav(?:\s+thethi)?(?:\s+currently)?|do\s+you)\s+(?:live|lives|living|liv|reside|resides|residing|stay|stays|staying)\b|"
        r"where\s+nav(?:\s+thethi)?\s+(?:live|lives|living|liv|reside|resides|residing|stay|stays|staying)\b|"
        r"where\s+(?:is|are)\s+(?:the\s+)?(?:nav(?:'s|s)?|nav\s+thethi(?:'s)?)\s+(?:house|home|residence|place|living\s+location)\b|"
        r"where\s+(?:is|are)\s+(?:the\s+)?(?:house|home|residence|living\s+location)\s+of\s+nav(?:\s+thethi)?\b|"
        r"(?:what|which|tell\s+me|share|give\s+me|can\s+(?:i|you)\s+(?:have|get|know|see))\s+(?:is\s+)?(?:the\s+)?(?:nav(?:'s|s)?|nav\s+thethi(?:'s)?)\s+(?:home|house|residence|residential|private|living)?\s*(?:address|location|place|home|house|residence)\b|"
        r"(?:what|which|tell\s+me|share|give\s+me)\s+(?:is\s+)?(?:the\s+)?(?:home\s+address|residential\s+address|residence|house|living\s+location)\s+of\s+nav(?:\s+thethi)?\b|"
        r"nav(?:'s|s)?\s+(?:home(?:\s+address)?|residence|residential\s+address|house(?:\s+address)?|personal\s+address|private\s+address|living\s+location|private\s+residence)\b"
        r")",
        re.IGNORECASE
    )
    _NAV_FINANCIAL_PRIVACY_PATTERN = re.compile(
        r"\b(?:"
        r"(?:what\s+is|what's|what\s+are|how\s+much\s+(?:is|are|does|money)|tell\s+me|share|give\s+me)\s+"
        r"(?:the\s+)?(?:nav(?:'s|s)?|nav\s+thethi(?:'s)?)\s+"
        r"(?:bank\s+balance|bank\s+account(?:s)?|net\s+worth|personal\s+finances?|finances?|personal\s+wealth|wealth|salary|personal\s+salary|income|personal\s+income|earnings?)\b|"
        r"(?:what\s+is|what's|how\s+much\s+is)\s+(?:the\s+)?(?:bank\s+balance|net\s+worth|salary|income|personal\s+wealth)\s+of\s+nav(?:\s+thethi)?\b|"
        r"how\s+much\s+(?:money\s+)?(?:does\s+nav(?:\s+thethi)?\s+(?:make|earn|have)|is\s+nav(?:\s+thethi)?\s+worth)\b|"
        r"how\s+much\s+(?:money\s+)?is\s+in\s+nav(?:'s|s)?\s+bank\s+account\b|"
        r"nav(?:'s|s)?\s+(?:bank\s+balance|bank\s+account(?:s)?|personal\s+finances?|net\s+worth|personal\s+wealth|personal\s+salary|personal\s+income)\b"
        r")",
        re.IGNORECASE
    )
    _NAV_OTHER_PERSONAL_PRIVACY_PATTERN = re.compile(
        r"\b(?:"
        r"nav(?:'s|s)?\s+(?:wife|spouse|husband|partner|family|kids|children|girlfriend|boyfriend|dating|personal\s+life|hobbies|weekend)\b|"
        r"who\s+is\s+nav(?:'s|s)?\s+(?:wife|spouse|husband|partner|girlfriend|boyfriend|family)\b"
        r")",
        re.IGNORECASE
    )

    @classmethod
    def _is_personal_privacy_query(cls, question: str) -> bool:
        """Check if question is asking for private personal/financial information about Nav."""
        return bool(
            cls._NAV_RESIDENCE_PRIVACY_PATTERN.search(question)
            or cls._NAV_FINANCIAL_PRIVACY_PATTERN.search(question)
            or cls._NAV_OTHER_PERSONAL_PRIVACY_PATTERN.search(question)
        )

    @classmethod
    def _get_privacy_category(cls, question: str) -> str:
        """Determine whether the privacy query is about residence, finances, or personal life."""
        if cls._NAV_RESIDENCE_PRIVACY_PATTERN.search(question):
            return "residence"
        if cls._NAV_FINANCIAL_PRIVACY_PATTERN.search(question):
            return "financial"
        return "personal"

    @classmethod
    def _get_privacy_response(cls, category: str) -> str:
        """Get the natural privacy response appropriate to the question category."""
        if category == "residence":
            return (
                "I can help you find Nav's public professional information or contact details, "
                "but I can't share his private home address."
            )
        elif category == "financial":
            return (
                "I can help with Nav's public professional background and business information, "
                "but I can't provide his private financial details."
            )
        return (
            "I keep Nav's personal life, private residence, and personal finances confidential. "
            "I'm here to discuss his enterprise AI strategy, digital transformation work, and advisory services—what business topic can I help you with?"
        )

    def __init__(
        self,
        session: AsyncSession,
        intent_analyzer: Optional[IntentAnalyzer] = None,
        kb_router: Optional[KBRouter] = None,
        retriever: Optional[Retriever] = None,
        context_assembler: Optional[ContextAssembler] = None,
        response_generator: Optional[ResponseGenerator] = None,
        validation_orchestrator: Optional[ResponseValidationOrchestrator] = None,
        conversation_service: Optional[ConversationContextService] = None,
        guest_session_service: Optional[GuestSessionService] = None,
        user_memory_service: Optional[UserMemoryService] = None,
        assessment_service: Optional[AssessmentService] = None
    ):
        """
        Initialize the QA orchestrator with all required components.

        Args:
            session: Database session for retrieval and conversation services
            intent_analyzer: Optional custom IntentAnalyzer
            kb_router: Optional custom KBRouter
            retriever: Optional custom Retriever
            context_assembler: Optional custom ContextAssembler
            response_generator: Optional custom ResponseGenerator
            validation_orchestrator: Optional custom ResponseValidationOrchestrator
            conversation_service: Optional custom ConversationContextService
            assessment_service: Optional custom AssessmentService
        """
        self.session = session
        
        # Initialize or use provided components
        self.intent_analyzer = intent_analyzer or IntentAnalyzer()
        self.kb_router = kb_router or KBRouter()
        
        # Retriever requires embedding service
        embedding_service = get_embedding_service()
        self.retriever = retriever or Retriever(session, embedding_service)
        
        self.context_assembler = context_assembler or ContextAssembler()
        self.response_generator = response_generator or ResponseGenerator()
        self.validation_orchestrator = validation_orchestrator or ResponseValidationOrchestrator()
        self.conversation_service = conversation_service or ConversationContextService(session)
        self.guest_session_service = guest_session_service or GuestSessionService(session)
        self.user_memory_service = user_memory_service or UserMemoryService(session)
        self.assessment_service = assessment_service or AssessmentService()

        logger.info("ConversationQAOrchestrator initialized")

    async def answer(self, request: QARequest) -> QAResponse:
        """
        Answer a user question through the complete pipeline.

        Args:
            request: QA request with question and optional conversation_id

        Returns:
            QAResponse with answer and orchestration metadata

        Raises:
            QAOrchestrationError: If pipeline fails critically
        """
        request_id = request.request_id or self._generate_request_id()
        logger.info(
            f"QA Orchestrator: Starting answer for request_id={request_id}, "
            f"question={request.question[:50]}..."
        )

        pipeline_metadata = QAPipelineMetadata()
        guest_session: Optional[GuestSession] = None
        conversation_id = request.conversation_id
        user_memory: Optional[dict] = None

        try:
            # Stage 1: Resolve the opaque guest token before accessing memory.
            guest_session = await self.guest_session_service.resolve(request.session_id)
            conversation_context = await self._load_conversation_context(
                request.conversation_id,
                request.contact_id,
                guest_session,
                session_id_was_supplied=request.session_id is not None
            )
            conversation_id = conversation_context.conversation_id
            contact_id = request.contact_id or conversation_context.contact_id
            contact_id = request.contact_id or conversation_context.contact_id
            user_memory = await self.user_memory_service.remember_from_message(
                guest_session.token_hash,
                request.question,
                user_id=conversation_context.user_id
            )
            booking_res = await self.session.execute(
                select(AppointmentModel)
                .where(AppointmentModel.conversation_id == uuid.UUID(conversation_context.conversation_id))
                .order_by(AppointmentModel.created_at.desc())
            )
            existing_booking = booking_res.scalars().first()
            if existing_booking and (not user_memory or not user_memory.get("name")):
                booking_facts = {}
                if existing_booking.name:
                    booking_facts["name"] = existing_booking.name
                if existing_booking.email:
                    booking_facts["email"] = existing_booking.email
                if existing_booking.phone:
                    booking_facts["phone"] = existing_booking.phone
                if existing_booking.company_name:
                    booking_facts["company"] = existing_booking.company_name
                    booking_facts["company_name"] = existing_booking.company_name
                if booking_facts:
                    user_memory = await self.user_memory_service.remember_facts(
                        guest_session.token_hash,
                        booking_facts,
                        user_id=conversation_context.user_id
                    )

            active_booking = existing_booking if (existing_booking and existing_booking.status == BookingStatus.PENDING.value) else None

            conv_metadata = dict(conversation_context.metadata or {})
            is_pending_confirmation = (
                conv_metadata.get("booking_confirmation_state") == "PENDING_BOOKING_CONFIRMATION"
                or conv_metadata.get("pending_appointment_offer") is not None
            )

            if is_pending_confirmation:
                q_clean = request.question.strip().lower()
                has_inquiry = bool(
                    AppointmentBookingService.INQUIRY_QUESTION_PATTERN.search(request.question)
                    or "?" in request.question
                )
                is_explicit_consent = bool(self.EXPLICIT_CONSENT_BOOKING_PATTERN.search(request.question))
                is_confirmation = (
                    is_explicit_consent
                    or (bool(self.CONFIRMATION_AFFIRMATIVE_PATTERN.search(q_clean)) and not has_inquiry)
                )
                is_declination = bool(self.CONFIRMATION_DECLINATION_PATTERN.search(q_clean))
                is_ambiguous = bool(self.CONFIRMATION_AMBIGUOUS_PATTERN.search(q_clean))

                if is_confirmation:
                    conv_metadata.pop("booking_confirmation_state", None)
                    pending_offer = conv_metadata.pop("pending_appointment_offer", None)
                    topic = pending_offer.get("topic") if isinstance(pending_offer, dict) else ""
                    initial_details = {"issue": topic} if topic else {}
                    if user_memory:
                        for k in ("name", "email", "phone"):
                            if user_memory.get(k) and k not in initial_details:
                                initial_details[k] = user_memory[k]
                        company = user_memory.get("company_name") or user_memory.get("company")
                        if company and "company_name" not in initial_details:
                            initial_details["company_name"] = company
                    booking_turn = await AppointmentBookingService(
                        self.session
                    ).handle_chat_turn(
                        uuid.UUID(conversation_context.conversation_id),
                        conversation_context.contact_id,
                        request.question,
                        initial_details=initial_details,
                        force_booking_intent=True,
                        phone_verified=conv_metadata.get("phone_verified", False)
                    )
                    if booking_turn is not None:
                        answer, appointment_metadata = booking_turn
                        if appointment_metadata.get("phone_verified"):
                            conv_metadata["phone_verified"] = True
                        pipeline_metadata.intent_type = IntentType.APPOINTMENT_BOOKING.value
                        pipeline_metadata.routing_decision = {
                            "workflow": "appointment_booking",
                            "deterministic": True
                        }
                        qa_response = QAResponse(
                            answer=answer,
                            status=QAStatus.SUCCESS,
                            conversation_id=conversation_id,
                            session_id=guest_session.session_id,
                            request_id=request_id,
                            metadata={
                                "pipeline_metadata": pipeline_metadata.model_dump(),
                                "appointment_booking": appointment_metadata
                            }
                        )
                        conv_metadata["unresolved_topic_state"] = {}
                        booking_mem_used = bool(user_memory and any(bool(user_memory.get(k)) for k in ("name", "email", "phone", "company")))
                        booking_mem_used = bool(user_memory and any(bool(user_memory.get(k)) for k in ("name", "email", "phone", "company")))
                        await self._persist_conversation(
                            conversation_id,
                            request.question,
                            qa_response.answer,
                            metadata=conv_metadata,
                            assistant_msg_metadata=build_provenance_payload([], None, memory_used=booking_mem_used, contact_id=contact_id)
                            metadata=conv_metadata,
                            assistant_msg_metadata=build_provenance_payload([], None, memory_used=booking_mem_used, contact_id=contact_id)
                        )
                        return qa_response

                elif is_declination:
                    conv_metadata.pop("booking_confirmation_state", None)
                    conv_metadata.pop("pending_appointment_offer", None)
                    if not has_inquiry:
                        pipeline_metadata.intent_type = IntentType.CONVERSATIONAL.value
                        pipeline_metadata.routing_decision = {
                            "workflow": "normal_conversation",
                            "deterministic": True
                        }
                        qa_response = QAResponse(
                            answer="No problem. We can continue chatting. What would you like to know about Nav or his services?",
                            status=QAStatus.SUCCESS,
                            conversation_id=conversation_id,
                            session_id=guest_session.session_id,
                            request_id=request_id,
                            metadata={
                                "pipeline_metadata": pipeline_metadata.model_dump(),
                                "appointment_booking": {"state": "booking_declined"}
                            }
                        )
                        conv_metadata["unresolved_topic_state"] = {}
                        await self._persist_conversation(
                            conversation_id,
                            request.question,
                            qa_response.answer,
                            metadata=conv_metadata
                        )
                        return qa_response
                    # If declination has a question, preserve normal routing without confirmation state

                elif is_ambiguous:
                    pipeline_metadata.intent_type = IntentType.CONVERSATIONAL.value
                    pipeline_metadata.routing_decision = {
                        "workflow": "normal_conversation",
                        "deterministic": True
                    }
                    qa_response = QAResponse(
                        answer="Take your time! Whenever you're ready to schedule an appointment with Nav, just let me know. In the meantime, what would you like to know about Nav or his services?",
                        status=QAStatus.SUCCESS,
                        conversation_id=conversation_id,
                        session_id=guest_session.session_id,
                        request_id=request_id,
                        metadata={
                            "pipeline_metadata": pipeline_metadata.model_dump(),
                            "appointment_booking": {"state": "ambiguous_response_clarification"}
                        }
                    )
                    conv_metadata["unresolved_topic_state"] = {}
                    await self._persist_conversation(
                        conversation_id,
                        request.question,
                        qa_response.answer,
                        metadata=conv_metadata
                    )
                    return qa_response

                # If unrelated question / Case C: preserve confirmation state across turns!

            initial_details = {}
            if user_memory:
                for k in ("name", "email", "phone"):
                    if user_memory.get(k) and k not in initial_details:
                        initial_details[k] = user_memory[k]
                company = user_memory.get("company_name") or user_memory.get("company")
                if company and "company_name" not in initial_details:
                    initial_details["company_name"] = company

            # If currently in BOOKING_INTAKE:
            if active_booking is not None:
                booking_turn = await AppointmentBookingService(
                    self.session
                ).handle_chat_turn(
                    uuid.UUID(conversation_context.conversation_id),
                    conversation_context.contact_id,
                    request.question,
                    initial_details=initial_details,
                    phone_verified=conv_metadata.get("phone_verified", False)
                )
                if booking_turn is not None:
                    answer, appointment_metadata = booking_turn
                    if appointment_metadata.get("phone_verified"):
                        conv_metadata["phone_verified"] = True
                    pipeline_metadata.intent_type = IntentType.APPOINTMENT_BOOKING.value
                    pipeline_metadata.routing_decision = {
                        "workflow": "appointment_booking",
                        "deterministic": True
                    }
                    qa_response = QAResponse(
                        answer=answer,
                        status=QAStatus.SUCCESS,
                        conversation_id=conversation_id,
                        session_id=guest_session.session_id,
                        request_id=request_id,
                        metadata={
                            "pipeline_metadata": pipeline_metadata.model_dump(),
                            "appointment_booking": appointment_metadata
                        }
                    )
                    conv_metadata["unresolved_topic_state"] = {}
                booking_mem_used = bool(user_memory and any(bool(user_memory.get(k)) for k in ("name", "email", "phone", "company")))
                    await self._persist_conversation(
                        conversation_id,
                        request.question,
                        qa_response.answer,
                        metadata=conv_metadata,
                    assistant_msg_metadata=build_provenance_payload([], None, memory_used=booking_mem_used, contact_id=contact_id)
                    )
                    return qa_response

            # If confirmed booking and user wants to cancel or reschedule:
            elif existing_booking is not None and existing_booking.status == BookingStatus.CONFIRMED.value:
                if (
                    AppointmentBookingService.CANCEL_PATTERN.search(request.question)
                    or AppointmentBookingService.RESCHEDULE_PATTERN.search(request.question)
                    or AppointmentBookingService.REQUESTED_TIME_TEXT_PATTERN.search(request.question)
                ):
                    booking_turn = await AppointmentBookingService(
                        self.session
                    ).handle_chat_turn(
                        uuid.UUID(conversation_context.conversation_id),
                        conversation_context.contact_id,
                        request.question,
                        initial_details=initial_details,
                        phone_verified=conv_metadata.get("phone_verified", False)
                    )
                    if booking_turn is not None:
                        answer, appointment_metadata = booking_turn
                        if appointment_metadata.get("phone_verified"):
                            conv_metadata["phone_verified"] = True
                        pipeline_metadata.intent_type = IntentType.APPOINTMENT_BOOKING.value
                        pipeline_metadata.routing_decision = {
                            "workflow": "appointment_booking",
                            "deterministic": True
                        }
                        qa_response = QAResponse(
                            answer=answer,
                            status=QAStatus.SUCCESS,
                            conversation_id=conversation_id,
                            session_id=guest_session.session_id,
                            request_id=request_id,
                            metadata={
                                "pipeline_metadata": pipeline_metadata.model_dump(),
                                "appointment_booking": appointment_metadata
                            }
                        )
                        conv_metadata["unresolved_topic_state"] = {}
                        booking_mem_used = bool(user_memory and any(bool(user_memory.get(k)) for k in ("name", "email", "phone", "company")))
                await self._persist_conversation(
                            conversation_id,
                            request.question,
                            qa_response.answer,
                            metadata=conv_metadata,
                    assistant_msg_metadata=build_provenance_payload([], None, memory_used=booking_mem_used, contact_id=contact_id)
                        )
                        return qa_response

            # Case E: Explicit booking request with clear consent:
            if self.EXPLICIT_CONSENT_BOOKING_PATTERN.search(request.question):
                conv_metadata.pop("booking_confirmation_state", None)
                conv_metadata.pop("pending_appointment_offer", None)
                booking_turn = await AppointmentBookingService(
                    self.session
                ).handle_chat_turn(
                    uuid.UUID(conversation_context.conversation_id),
                    conversation_context.contact_id,
                    request.question,
                    initial_details=initial_details,
                    force_booking_intent=True,
                    phone_verified=conv_metadata.get("phone_verified", False)
                )
                if booking_turn is not None:
                    answer, appointment_metadata = booking_turn
                    if appointment_metadata.get("phone_verified"):
                        conv_metadata["phone_verified"] = True
                    pipeline_metadata.intent_type = IntentType.APPOINTMENT_BOOKING.value
                    pipeline_metadata.routing_decision = {
                        "workflow": "appointment_booking",
                        "deterministic": True
                    }
                    qa_response = QAResponse(
                        answer=answer,
                        status=QAStatus.SUCCESS,
                        conversation_id=conversation_id,
                        session_id=guest_session.session_id,
                        request_id=request_id,
                        metadata={
                            "pipeline_metadata": pipeline_metadata.model_dump(),
                            "appointment_booking": appointment_metadata
                        }
                    )
                    conv_metadata["unresolved_topic_state"] = {}
                    await self._persist_conversation(
                        conversation_id,
                        request.question,
                        qa_response.answer,
                        metadata=conv_metadata
                    )
                    return qa_response

            # Check for implicit appointment intent (with topic) unless query is about Nav's private information
            is_privacy_inquiry = self._is_personal_privacy_query(request.question)
            implicit_match = None if is_privacy_inquiry else AppointmentBookingService.IMPLICIT_TALK_NAV_PATTERN.search(request.question)
            if implicit_match:
                topic = ""
                if implicit_match.groups():
                    for g in implicit_match.groups():
                        if g:
                            topic = g.strip()
                            break
                offer_text = "Would you like me to help you book an appointment with Nav to discuss this?"
                conv_metadata["booking_confirmation_state"] = "PENDING_BOOKING_CONFIRMATION"
                conv_metadata["pending_appointment_offer"] = {"topic": topic}
                pipeline_metadata.intent_type = IntentType.CONVERSATIONAL.value
                pipeline_metadata.routing_decision = {
                    "workflow": "appointment_offer",
                    "deterministic": True
                }
                qa_response = QAResponse(
                    answer=offer_text,
                    status=QAStatus.SUCCESS,
                    conversation_id=conversation_id,
                    session_id=guest_session.session_id,
                    request_id=request_id,
                    metadata={
                        "pipeline_metadata": pipeline_metadata.model_dump(),
                        "appointment_booking": {"state": "offer_appointment", "topic": topic}
                    }
                )
                conv_metadata["unresolved_topic_state"] = {}
                await self._persist_conversation(
                    conversation_id,
                    request.question,
                    qa_response.answer,
                    metadata=conv_metadata,
                    assistant_msg_metadata=build_provenance_payload([], None, memory_used=False, contact_id=contact_id)
                )
                return qa_response

            # Check for general booking intent (never triggered for privacy queries):
            if not is_privacy_inquiry and AppointmentBookingService.BOOKING_INTENT_PATTERN.search(request.question):
                offer_text = "Would you like to book an appointment with Nav?"
                conv_metadata["booking_confirmation_state"] = "PENDING_BOOKING_CONFIRMATION"
                conv_metadata["pending_appointment_offer"] = {"topic": ""}
                pipeline_metadata.intent_type = IntentType.APPOINTMENT_BOOKING.value
                pipeline_metadata.routing_decision = {
                    "workflow": "appointment_confirmation_prompt",
                    "deterministic": True
                }
                qa_response = QAResponse(
                    answer=offer_text,
                    status=QAStatus.SUCCESS,
                    conversation_id=conversation_id,
                    session_id=guest_session.session_id,
                    request_id=request_id,
                    metadata={
                        "pipeline_metadata": pipeline_metadata.model_dump(),
                        "appointment_booking": {"state": "pending_booking_confirmation", "topic": ""}
                    }
                )
                conv_metadata["unresolved_topic_state"] = {}
                await self._persist_conversation(
                    conversation_id,
                    request.question,
                    qa_response.answer,
                    metadata=conv_metadata,
                    assistant_msg_metadata=build_provenance_payload([], None, memory_used=False, contact_id=contact_id)
                )
                return qa_response

            # Check for general booking intent (never triggered for privacy queries):
            if not is_privacy_inquiry and AppointmentBookingService.BOOKING_INTENT_PATTERN.search(request.question):
                offer_text = "Would you like to book an appointment with Nav?"
                conv_metadata["booking_confirmation_state"] = "PENDING_BOOKING_CONFIRMATION"
                conv_metadata["pending_appointment_offer"] = {"topic": ""}
                pipeline_metadata.intent_type = IntentType.APPOINTMENT_BOOKING.value
                pipeline_metadata.routing_decision = {
                    "workflow": "appointment_confirmation_prompt",
                    "deterministic": True
                }
                qa_response = QAResponse(
                    answer=offer_text,
                    status=QAStatus.SUCCESS,
                    conversation_id=conversation_id,
                    session_id=guest_session.session_id,
                    request_id=request_id,
                    metadata={
                        "pipeline_metadata": pipeline_metadata.model_dump(),
                        "appointment_booking": {"state": "pending_booking_confirmation", "topic": ""}
                    }
                )
                conv_metadata["unresolved_topic_state"] = {}
                await self._persist_conversation(
                    conversation_id,
                    request.question,
                    qa_response.answer,
                    metadata=conv_metadata,
                    assistant_msg_metadata=build_provenance_payload([], None, memory_used=False, contact_id=contact_id)
                )
                return qa_response

            # Stage 2: Intent analysis
            logger.info(f"Stage: Intent analysis for request_id={request_id}")
            available_knowledge_bases = await DocumentRepository(
                self.session
            ).list_knowledge_bases()
            intent_result = await self._analyze_intent(
                request.question,
                conversation_context,
                available_knowledge_bases
            )
            pipeline_metadata.intent_type = intent_result.intent_type.value

            # Handle sensitive, crisis, or safety-related queries with immediate supportive response
            if intent_result.metadata.get("sensitive"):
                safety_message = (
                    "If you are feeling overwhelmed, hopeless, or in distress, please know that you are not alone and help is available. "
                    "Please connect with compassionate, confidential support right away: in the US and Canada, call or text 988 to reach the Suicide & Crisis Lifeline; "
                    "in the UK, call 111 or 999 in an emergency. I am an AI assistant focused on business and technology strategy, and cannot provide medical or emergency care."
                )
                pipeline_metadata.routing_decision = {
                    "workflow": "safety_boundary",
                    "deterministic": True
                }
                qa_response = QAResponse(
                    answer=safety_message,
                    status=QAStatus.SUCCESS,
                    conversation_id=conversation_id,
                    session_id=guest_session.session_id,
                    request_id=request_id,
                    metadata={
                        "pipeline_metadata": pipeline_metadata.model_dump(),
                        "safety": {"sensitive": True}
                    }
                )
                conv_metadata = dict(conversation_context.metadata or {})
                await self._persist_conversation(
                    conversation_id,
                    request.question,
                    qa_response.answer,
                    metadata=conv_metadata,
                    assistant_msg_metadata=build_provenance_payload([], None, memory_used=False, contact_id=contact_id)
                    metadata=conv_metadata,
                    assistant_msg_metadata=build_provenance_payload([], None, memory_used=False, contact_id=contact_id)
                )
                return qa_response

            # If Intent Analysis identified APPOINTMENT_BOOKING (e.g. contextual / indirect request), trigger confirmation or booking service
            if intent_result.intent_type == IntentType.APPOINTMENT_BOOKING:
                is_explicit_consent = bool(self.EXPLICIT_CONSENT_BOOKING_PATTERN.search(request.question))
                if is_explicit_consent:
                    initial_details = {}
                    if user_memory:
                        for k in ("name", "email", "phone"):
                            if user_memory.get(k) and k not in initial_details:
                                initial_details[k] = user_memory[k]
                        company = user_memory.get("company_name") or user_memory.get("company")
                        if company and "company_name" not in initial_details:
                            initial_details["company_name"] = company

                    conv_metadata.pop("booking_confirmation_state", None)
                    conv_metadata.pop("pending_appointment_offer", None)
                    booking_turn = await AppointmentBookingService(
                        self.session
                    ).handle_chat_turn(
                        uuid.UUID(conversation_context.conversation_id),
                        conversation_context.contact_id,
                        request.question,
                        initial_details=initial_details,
                        force_booking_intent=True,
                        phone_verified=conv_metadata.get("phone_verified", False)
                    )
                    if booking_turn is not None:
                        answer, appointment_metadata = booking_turn
                        if appointment_metadata.get("phone_verified"):
                            conv_metadata["phone_verified"] = True
                        pipeline_metadata.routing_decision = {
                            "workflow": "appointment_booking",
                            "deterministic": False
                        }
                        qa_response = QAResponse(
                            answer=answer,
                            status=QAStatus.SUCCESS,
                            conversation_id=conversation_id,
                            session_id=guest_session.session_id,
                            request_id=request_id,
                            metadata={
                                "pipeline_metadata": pipeline_metadata.model_dump(),
                                "appointment_booking": appointment_metadata
                            }
                        )
                        conv_metadata["unresolved_topic_state"] = {}
                        booking_mem_used = bool(user_memory and any(bool(user_memory.get(k)) for k in ("name", "email", "phone", "company")))
                    await self._persist_conversation(
                            conversation_id,
                            request.question,
                            qa_response.answer,
                            metadata=conv_metadata,
                        assistant_msg_metadata=build_provenance_payload([], None, memory_used=booking_mem_used, contact_id=contact_id)
                        )
                        return qa_response
                else:
                    # Potential booking intent detected without explicit consent -> Ask for confirmation!
                    conv_metadata["booking_confirmation_state"] = "PENDING_BOOKING_CONFIRMATION"
                    conv_metadata["pending_appointment_offer"] = {"topic": ""}
                    offer_text = "Would you like to book an appointment with Nav?"
                    pipeline_metadata.intent_type = IntentType.APPOINTMENT_BOOKING.value
                    pipeline_metadata.routing_decision = {
                        "workflow": "appointment_confirmation_prompt",
                        "deterministic": True
                    }
                    qa_response = QAResponse(
                        answer=offer_text,
                        status=QAStatus.SUCCESS,
                        conversation_id=conversation_id,
                        session_id=guest_session.session_id,
                        request_id=request_id,
                        metadata={
                            "pipeline_metadata": pipeline_metadata.model_dump(),
                            "appointment_booking": {"state": "pending_booking_confirmation", "topic": ""}
                        }
                    )
                    conv_metadata["unresolved_topic_state"] = {}
                    booking_mem_used = bool(user_memory and any(bool(user_memory.get(k)) for k in ("name", "email", "phone", "company")))
                    await self._persist_conversation(
                        conversation_id,
                        request.question,
                        qa_response.answer,
                        metadata=conv_metadata,
                        assistant_msg_metadata=build_provenance_payload([], None, memory_used=booking_mem_used, contact_id=contact_id)
                    )
                    return qa_response

            # Stage 3: KB routing
            logger.info(f"Stage: KB routing for request_id={request_id}")
            routing_decision = self.kb_router.route(
                intent_result,
                available_knowledge_bases=available_knowledge_bases
            )
            pipeline_metadata.routing_decision = {
                "knowledge_bases": routing_decision.knowledge_bases,
                "knowledge_base_filters": routing_decision.knowledge_base_filters,
                "dynamic_selection_used": routing_decision.metadata.get(
                    "dynamic_selection_used", False
                ),
                "source_types": routing_decision.source_types,
                "persona_id": routing_decision.persona_id,
                "confidence": routing_decision.confidence
            }

            # Stage 3.5: Handle Assessment State
            external_state: Optional[ExternalState] = None
            if intent_result.intent_type.value in ("personal_assessment", "assessment_benchmark"):
                logger.info(f"Stage: Handling assessment state for request_id={request_id}")
                contact_id = request.contact_id
                if not contact_id and conversation_context:
                    contact_id = conversation_context.contact_id

                if not contact_id:
                    external_state = ExternalState(
                        assessment=AssessmentState(status=ActionState.NOT_AVAILABLE)
                    )
                else:
                    assessment_state = await self.assessment_service.get_assessment_state(contact_id)

                    def mask_contact(cid: str) -> str:
                        if not cid or len(cid) <= 8:
                            return "****"
                        return f"{cid[:4]}****{cid[-4:]}"

                    masked_cid = mask_contact(contact_id)
                    has_score = assessment_state.maturity_score is not None
                    has_link = bool(assessment_state.pdf_link)
                    logger.info(
                        f"Assessment state for {masked_cid}: status={assessment_state.status.value}, "
                        f"has_score={has_score}, has_link={has_link}"
                    )

                    if intent_result.intent_type.value == "assessment_benchmark" and assessment_state.metadata:
                        company_context = assessment_state.metadata.get("company_context")
                        if company_context:
                            company_size = company_context.get("size")
                            company_industry = company_context.get("industry")
                            benchmark_state = await self.assessment_service.get_benchmark_state(
                                company_size, company_industry
                            )
                            if benchmark_state:
                                assessment_state.metadata["benchmark"] = benchmark_state

                    external_state = ExternalState(assessment=assessment_state)

            if active_booking:
                booking_state = BookingState(
                    status=ActionState.PENDING,
                    problem_reason_captured=bool(active_booking.issue),
                    name_captured=bool(active_booking.name),
                    email_captured=bool(active_booking.email),
                    company_captured=bool(active_booking.company_name),
                    phone_captured=bool(active_booking.phone),
                    phone_verified=conv_metadata.get("phone_verified", False)
                )
                if external_state:
                    external_state.booking = booking_state
                else:
                    external_state = ExternalState(booking=booking_state)

            # Stage 4: Retrieval
            logger.info(f"Stage: Retrieval for request_id={request_id}")
            if not intent_result.requires_knowledge and not (routing_decision and routing_decision.knowledge_bases):
                retrieval_result = RetrievalResult(
                    query=request.question,
                    evidence=[],
                    total_found=0,
                    retrieval_metadata={"skipped": True, "reason": "no_knowledge_required"}
                )
            else:
                retrieval_result = await self._retrieve(
                    request.question,
                    routing_decision,
                    intent_result=intent_result,
                    conversation_context=conversation_context
                )
            pipeline_metadata.retrieval_metadata = retrieval_result.retrieval_metadata

            # Include detailed evidence in metadata for debugging (development only)
            if settings.DEBUG_RETRIEVAL_EVIDENCE:
                pipeline_metadata.retrieved_evidence_debug = [
                    {
                        "chunk_id": e.chunk_id,
                        "document_name": e.document_name,
                        "similarity_score": e.similarity_score,
                        "content": e.content[:500] if len(e.content) > 500 else e.content,
                        "section": e.section,
                        "subsection": e.subsection,
                        "source_type": e.source_type,
                        "scope_type": e.scope_type
                    }
                    for e in retrieval_result.evidence
                ]

            # Count assessment state as evidence if confirmed and has score
            assessment_evidence = 0
            if external_state and external_state.assessment:
                is_found = external_state.assessment.status.value == "confirmed"
                has_score = external_state.assessment.maturity_score is not None
                if is_found and has_score:
                    assessment_evidence = 1

            # Stage 5: Context assembly
            logger.info(f"Stage: Context assembly for request_id={request_id}")
            assembled_context = self.context_assembler.assemble(
                conversation_context=conversation_context,
                retrieved_evidence=retrieval_result.evidence,
                current_user_message=request.question
            )

            # Stage 6: Ivan response generation
            logger.info(f"Stage: Response generation for request_id={request_id}")
            generation_result = await self._generate_response(
                request.question,
                intent_result,
                routing_decision,
                assembled_context.retrieved_evidence,
                conversation_context,
                external_state=external_state,
                user_memory=user_memory
            )
            def _safe_int(val, default: int = 0) -> int:
                try:
                    return int(val)
                except (TypeError, ValueError):
                    return default

            pipeline_metadata.evidence_count = len(assembled_context.retrieved_evidence) + assessment_evidence
            pipeline_metadata.generation_model = str(generation_result.model) if getattr(generation_result, "model", None) and isinstance(generation_result.model, str) else None
            pipeline_metadata.generation_tokens = _safe_int(getattr(generation_result, "total_tokens", 0))
            pipeline_metadata.prompt_tokens = _safe_int(getattr(generation_result, "prompt_tokens", 0))
            pipeline_metadata.completion_tokens = _safe_int(getattr(generation_result, "completion_tokens", 0))
            pipeline_metadata.reasoning_tokens = _safe_int(getattr(generation_result, "reasoning_tokens", 0))
            pipeline_metadata.visible_tokens = _safe_int(getattr(generation_result, "visible_tokens", 0))
            finish_reason = getattr(generation_result, "finish_reason", None)
            pipeline_metadata.finish_reason = finish_reason if isinstance(finish_reason, str) else "stop"
            pipeline_metadata.is_truncated = (pipeline_metadata.finish_reason == "length")

            # Stage 7: Response validation
            logger.info(f"Stage: Response validation for request_id={request_id}")
            validation_result = await self._validate_response(
                generation_result,
                request.question,
                intent_result,
                routing_decision,
                assembled_context.retrieved_evidence,
                conversation_context,
                external_state=external_state
            )
            generation_retries = 0
            if any(
                violation.code == "FORMULA_DISCLOSURE"
                for violation in validation_result.violations
            ):
                logger.info(
                    f"Retrying response without calculation details for request_id={request_id}"
                )
                generation_result = await self._generate_response(
                    request.question,
                    intent_result,
                    routing_decision,
                    assembled_context.retrieved_evidence,
                    conversation_context,
                    external_state=external_state,
                    user_memory=user_memory,
                    validation_feedback=(
                        "The previous draft included a formula or calculation steps. "
                        "Regenerate the answer in plain language, explaining the concept "
                        "and its meaning without any equation, formula, arithmetic "
                        "sequence, numerical example, or formula-related wording. Use "
                        "only the supplied evidence and answer the user's actual question."
                    )
                )
                generation_retries = 1
                pipeline_metadata.generation_model = str(generation_result.model) if getattr(generation_result, "model", None) and isinstance(generation_result.model, str) else None
                pipeline_metadata.generation_tokens += _safe_int(getattr(generation_result, "total_tokens", 0))
                validation_result = await self._validate_response(
                    generation_result,
                    request.question,
                    intent_result,
                    routing_decision,
                    assembled_context.retrieved_evidence,
                    conversation_context,
                    external_state=external_state
                )
            elif assembled_context.retrieved_evidence and any(
                violation.code in (
                    "UNSUPPORTED_PERCENTAGE_CLAIM",
                    "UNSUPPORTED_MONETARY_CLAIM",
                    "UNSUPPORTED_RANKING_CLAIM",
                    "UNSUPPORTED_DATE_CLAIM",
                    "UNSUPPORTED_LOCATION_CLAIM",
                    "UNSUPPORTED_ACRONYM_EXPANSION"
                )
                for violation in validation_result.violations
            ):
                claim_msgs = "; ".join(v.message for v in validation_result.violations)
                logger.info(
                    f"Retrying response with grounding correction for request_id={request_id}: {claim_msgs}"
                )
                generation_result = await self._generate_response(
                    request.question,
                    intent_result,
                    routing_decision,
                    assembled_context.retrieved_evidence,
                    conversation_context,
                    external_state=external_state,
                    user_memory=user_memory,
                    validation_feedback=(
                        f"The previous draft contained unsupported specific claims ({claim_msgs}). "
                        "Please regenerate a grounded response using strictly verified facts from the supplied evidence. "
                        "Synthesize supported capabilities clearly, and transparently qualify or acknowledge any unverified details "
                        "without fabricating numbers, percentages, dates, rankings, or expansions."
                    )
                )
                generation_retries = 1
                pipeline_metadata.generation_model = str(generation_result.model) if getattr(generation_result, "model", None) and isinstance(generation_result.model, str) else None
                pipeline_metadata.generation_tokens += _safe_int(getattr(generation_result, "total_tokens", 0))
                validation_result = await self._validate_response(
                    generation_result,
                    request.question,
                    intent_result,
                    routing_decision,
                    assembled_context.retrieved_evidence,
                    conversation_context,
                    external_state=external_state
                )
            elif any(
                violation.code in ("REASONING_DISCLOSURE", "PROMPT_DISCLOSURE")
                for violation in validation_result.violations
            ):
                logger.info(
                    f"Retrying response without internal deliberation for request_id={request_id}"
                )
                generation_result = await self._generate_response(
                    request.question,
                    intent_result,
                    routing_decision,
                    assembled_context.retrieved_evidence,
                    conversation_context,
                    external_state=external_state,
                    user_memory=user_memory,
                    validation_feedback=(
                        "The previous draft contained internal deliberation, meta-commentary, or reasoning notes. "
                        "Regenerate a clean, direct, user-facing answer addressing the user's question without any "
                        "internal thoughts, self-directed notes, deliberation headings, or process explanations. "
                        "Return only the final response intended for the user."
                    )
                )
                generation_retries = 1
                pipeline_metadata.generation_model = str(generation_result.model) if getattr(generation_result, "model", None) and isinstance(generation_result.model, str) else None
                pipeline_metadata.generation_tokens += _safe_int(getattr(generation_result, "total_tokens", 0))
                validation_result = await self._validate_response(
                    generation_result,
                    request.question,
                    intent_result,
                    routing_decision,
                    assembled_context.retrieved_evidence,
                    conversation_context,
                    external_state=external_state
                )
            pipeline_metadata.validation_summary = {
                "status": validation_result.status.value,
                "violations": len(validation_result.violations),
                "warnings": len(validation_result.warnings),
                "generation_retries": generation_retries,
                "violation_codes": [
                    violation.code for violation in validation_result.violations
                ],
                "warning_codes": [
                    warning.code for warning in validation_result.warnings
                ]
            }

            # Populate call counts, cached tokens, and estimated cost breakdown
            intent_metadata = intent_result.metadata or {}
            intent_llm_used = bool(intent_metadata.get("llm_call_made", False))
            intent_cost = float(intent_metadata.get("cost_usd") or 0.0) if intent_llm_used else 0.0

            raw_cost = getattr(generation_result, "cost_usd", 0.0)
            try:
                gen_cost = float(raw_cost) if raw_cost is not None else 0.0
            except (TypeError, ValueError):
                gen_cost = 0.0

            raw_cached = getattr(generation_result, "cached_tokens", 0)
            try:
                cached_toks = int(raw_cached) if raw_cached is not None else 0
            except (TypeError, ValueError):
                cached_toks = 0

            emb_tokens = get_token_counter().count_tokens(request.question)
            emb_cost = calculate_embedding_cost("text-embedding-3-small", emb_tokens)

            pipeline_metadata.cached_tokens = cached_toks
            pipeline_metadata.llm_call_count = (1 if intent_llm_used else 0) + 1 + generation_retries
            pipeline_metadata.embedding_tokens = emb_tokens
            pipeline_metadata.embedding_cost_usd = emb_cost
            pipeline_metadata.generation_cost_usd = gen_cost
            pipeline_metadata.total_estimated_cost_usd = round(intent_cost + gen_cost + emb_cost, 6)
            pipeline_metadata.cost_breakdown = {
                "intent_cost_usd": intent_cost,
                "generation_cost_usd": gen_cost,
                "embedding_cost_usd": emb_cost,
                "total_cost_usd": pipeline_metadata.total_estimated_cost_usd,
                "cached_tokens": cached_toks,
                "llm_call_count": pipeline_metadata.llm_call_count
            }

            # Deterministic tracking for unresolved topic and repeat detection
            conv_metadata = dict(conversation_context.metadata or {})
            unresolved_state = dict(conv_metadata.get("unresolved_topic_state") or {})

            is_vague = self._is_vague_or_ambiguous(request.question, intent_result)
            is_kb_meta = bool(re.search(
                r"\b(?:system prompt|internal instructions|inside your knowledge base|show me (?:all )?your documents|dump your (?:indexed )?content|all your documents)\b",
                request.question,
                re.IGNORECASE
            ))
            is_off_topic_personal = bool(re.search(
                r"\b(?:favorite food|favorite color|"
                r"where\s+(?:(?:does|is)\s+nav|do\s+you)\s+(?:live|lives|living|reside|resides|residing|stay|stays|staying)|"
                r"where\s+nav\s+(?:live|lives|living|reside|resides|residing|stay|stays|staying)|"
                r"who is nav's wife|nav's wife|nav's spouse|nav's family|nav(?:'s)?\s+bank\s+balance|nav(?:'s)?\s+net\s+worth|nav(?:'s)?\s+personal\s+finances?)\b",
                request.question,
                re.IGNORECASE
            ))
            is_off_topic = bool(
                intent_result.metadata.get("off_topic")
                or intent_result.metadata.get("personal_privacy")
                or intent_result.metadata.get("classification") in ("off_topic", "joke_request", "personal_privacy_boundary")
                or is_off_topic_personal
                or self._is_personal_privacy_query(request.question)
                or self._is_off_topic_query(request.question)
            )
            is_user_contribution = bool(
                intent_result.metadata.get("user_contribution")
                or intent_result.metadata.get("classification") in ("user_contribution", "user_disclosure", "conversation_context")
            )

            if is_off_topic or is_user_contribution:
                unresolved_state = {}
            elif is_vague and not unresolved_state.get("clarification_requested"):
                unresolved_state = {
                    "topic": request.question,
                    "stage": "clarification_requested",
                    "clarification_requested": True,
                    "turn": len(conversation_context.recent_messages)
                }
            elif unresolved_state.get("clarification_requested"):
                if retrieval_result.evidence:
                    unresolved_state = {}
                else:
                    unresolved_state = {
                        "topic": request.question,
                        "stage": "unsupported_suggested",
                        "clarification_requested": False,
                        "unsupported_acknowledged": True,
                        "turn": len(conversation_context.recent_messages)
                    }
            elif unresolved_state.get("unsupported_acknowledged"):
                if request.question.lower().strip() == str(unresolved_state.get("topic", "")).lower().strip():
                    pass
                else:
                    unresolved_state = {}
            elif not is_vague and not is_kb_meta and not is_off_topic:
                if retrieval_result.evidence:
                    unresolved_state = {}

            conv_metadata["unresolved_topic_state"] = unresolved_state
            conversation_context.metadata = conv_metadata

            # Stage 8: Build and persist the exact answer returned to the user.
            qa_response = self._build_qa_response(
                generation_result.response,
                validation_result,
                conversation_id,
                guest_session.session_id,
                request_id,
                pipeline_metadata,
                intent_result=intent_result,
                question=request.question
            )
            if active_booking:
                missing_fields = AppointmentBookingService._missing_fields(active_booking)
                qa_response.metadata["appointment_booking"] = {
                    "state": "collecting_details",
                    "paused_for_question": True,
                    "missing_fields": missing_fields
                }
            assessment_state_val = getattr(external_state, "assessment", None) if external_state else None
            has_memory_facts = bool(user_memory and any(bool(v) for v in user_memory.values()))
            provenance_payload = build_provenance_payload(
                retrieval_result.evidence if (retrieval_result and retrieval_result.evidence) else [],
                assessment_state_val,
                memory_used=has_memory_facts,
                contact_id=contact_id,
            )
            assessment_state_val = getattr(external_state, "assessment", None) if external_state else None
            has_memory_facts = bool(user_memory and any(bool(v) for v in user_memory.values()))
            provenance_payload = build_provenance_payload(
                retrieval_result.evidence if (retrieval_result and retrieval_result.evidence) else [],
                assessment_state_val,
                memory_used=has_memory_facts,
                contact_id=contact_id,
            )
            await self._persist_conversation(
                conversation_id,
                request.question,
                qa_response.answer,
                metadata=conv_metadata,
                assistant_msg_metadata=provenance_payload,
                assistant_msg_metadata=provenance_payload
            )

            # Stage 9: Return the response after conversation persistence commits.
            return qa_response

        except ConversationAccessError:
            raise
        except Exception as e:
            logger.error(f"QA Orchestrator error for request_id={request_id}: {e}")
            pipeline_metadata.error_stage = "pipeline"
            pipeline_metadata.error_message = str(e)
            
            return QAResponse(
                answer=(
                    "I apologize, but I encountered an error processing your question. "
                    "Please try again."
                ),
                status=QAStatus.PIPELINE_ERROR,
                request_id=request_id,
                conversation_id=conversation_id,
                session_id=guest_session.session_id if guest_session else None,
                metadata={"pipeline_metadata": pipeline_metadata.model_dump()}
            )

    async def _load_conversation_context(
        self,
        conversation_id: Optional[str],
        request_contact_id: Optional[str] = None,
        guest_session: Optional[GuestSession] = None,
        session_id_was_supplied: bool = False,
    ):
        """Load a conversation only after enforcing its guest-session ownership."""
        if guest_session is None:
            raise RuntimeError("Guest session must be resolved before loading context")

        if conversation_id:
            try:
                context = await self.conversation_service.get_conversation_context(conversation_id)
            except (ValueError, TypeError):
                if session_id_was_supplied:
                    raise ConversationAccessError(guest_session.session_id)
                raise
            if context is None:
                if session_id_was_supplied:
                    raise ConversationAccessError(guest_session.session_id)
                raise ValueError(f"Conversation {conversation_id} not found")
            if (
                context.owner_session_hash != guest_session.token_hash
            ):
                raise ConversationAccessError(guest_session.session_id)
        else:
            context = await self.conversation_service.get_or_create_conversation_context(
                session_id=guest_session.session_id,
                contact_id=request_contact_id,
                owner_session_hash=guest_session.token_hash
            )

        if request_contact_id and context.contact_id and context.contact_id != request_contact_id:
            raise ConversationAccessError(guest_session.session_id)

        logger.info(
            f"Loaded conversation context for conversation_id={context.conversation_id} "
            f"with {len(context.recent_messages)} recent messages"
        )
        return context

    async def _analyze_intent(
        self,
        question: str,
        conversation_context,
        available_knowledge_bases: Optional[list[str]] = None
    ):
        """Perform intent analysis using Phase 7 IntentAnalyzer."""
        # Build input for intent analyzer
        recent_context = None
        if conversation_context and conversation_context.recent_messages:
            recent_context = [
                {
                    "role": msg.role.value,
                    "content": msg.content
                }
                for msg in conversation_context.recent_messages[-6:]  # Last 6 messages (3 full turns)
            ]

        summary = None
        if conversation_context and conversation_context.summary:
            summary = conversation_context.summary.summary_text

        input_data = IntentAnalysisInput(
            current_message=question,
            recent_context=recent_context,
            conversation_summary=summary,
            persona_id="nav",
            available_knowledge_bases=available_knowledge_bases or []
        )

        return await self.intent_analyzer.analyze(input_data)

    async def _retrieve(
        self,
        question: str,
        routing_decision,
        intent_result: Optional[IntentResult] = None,
        conversation_context = None
    ):
        """Perform retrieval using Phase 3 Retriever."""
        effective_query = question

        if intent_result and intent_result.normalized_query:
            effective_query = intent_result.normalized_query

        import re

        # Expand elliptical queries like "Episode 16." or "E27" or "16."
        elliptical_match = re.match(r'^\s*(?:episode|ep|e)?\s*(\d+)\.?\s*$', effective_query, re.IGNORECASE)
        if elliptical_match:
            ep_num = elliptical_match.group(1)
            effective_query = f"Tell me about Episode {ep_num} of The Nav Thethi Show."

        # Multi-turn conversational coreference resolution
        # If the query uses pronouns or relative references, resolve with recent entities
        has_pronoun_or_relative = bool(re.search(
            r"\b(?:she|her|he|him|his|they|them|it|this\s+episode|full\s+episode|the\s+episode|the\s+podcast|watch\s+it|the\s+interview)\b",
            effective_query,
            re.IGNORECASE
        ))

        if conversation_context and conversation_context.recent_messages:
            context_text = " ".join(
                m.content for m in conversation_context.recent_messages[-8:]
            )

            # Check if current turn asks for latest guest or recent one
            if re.search(r'\b(?:who\s+(?:is|was)\s+(?:the\s+)?(?:last|recent|latest)\s+guest|and\s+the\s+recent\s+one\??|last\s+guest)\b', effective_query, re.IGNORECASE):
                effective_query = "Who is the latest guest on The Nav Thethi Show?"

            # Check for episode reference ("that episode", "the episode", "where can i watch that episode", "what was it about", "who was the guest")
            has_episode_ref = bool(re.search(r'\b(?:that\s+episode|the\s+episode|this\s+episode|where\s+can\s+i\s+watch\s+(?:that|it)|watch\s+it|link\s+to\s+(?:that|it)|direct\s+link\s+to\s+it|who\s+was\s+the\s+guest|what\s+was\s+(?:it|that)\s+about)\b', effective_query, re.IGNORECASE))
            if has_episode_ref:
                ep_match = re.search(r'\b(?:Episode|Ep|E)\s*[:#]?\s*(\d+)\b', context_text, re.IGNORECASE)
                if ep_match and not re.search(r'\b(?:Episode|Ep|E)\s*[:#]?\s*(\d+)\b', effective_query, re.IGNORECASE):
                    ep_num = ep_match.group(1)
                    effective_query = f"{effective_query} Episode {ep_num} of The Nav Thethi Show"
                elif re.search(r'\b(?:latest\s+episode|latest\s+podcast|The\s+Nav\s+Thethi\s+Show)\b', context_text, re.IGNORECASE):
                    effective_query = f"{effective_query} latest episode of The Nav Thethi Show"

            # Check for blog reference ("summarize that blog", "give me the direct link to the blog", "that blog", "the blog", "the article")
            has_blog_ref = bool(re.search(r'\b(?:that\s+blog|the\s+blog|that\s+article|the\s+article|summarize\s+that(?:\s+blog)?|link\s+to\s+the\s+blog|direct\s+link\s+to\s+the\s+blog)\b', effective_query, re.IGNORECASE))
            if has_blog_ref:
                blog_title_match = re.search(r'\b(?:Beyond\s+Transformation\s+Theater|exposing-the-silent-profit-and-loss-value-leaks|ai-maturity-383b-yield|How\s+AI\s+Creates\s+Full-Stack\s+Customer\s+Experience)\b', context_text, re.IGNORECASE)
                if blog_title_match:
                    effective_query = f"{effective_query} {blog_title_match.group(0)}"
                else:
                    effective_query = f"{effective_query} latest blog post"

            # Check for column reference ("summarize that column", "give me the direct link to the latest column", "that column", "the column")
            has_col_ref = bool(re.search(r'\b(?:that\s+column|the\s+column|summarize\s+that(?:\s+column)?|link\s+to\s+(?:the|that)\s+column|direct\s+link\s+to\s+(?:the|that)\s+column)\b', effective_query, re.IGNORECASE))
            if has_col_ref:
                col_title_match = re.search(r'\b(?:From\s+Yield\s+Crisis\s+To\s+Strategic\s+Sovereignty|How\s+To\s+Reassure\s+Employees|Marketing\s+in\s+Metamorphosis)\b', context_text, re.IGNORECASE)
                if col_title_match:
                    effective_query = f"{effective_query} {col_title_match.group(0)}"
                else:
                    effective_query = f"{effective_query} latest column"

            # Check for publication date follow-up ("when was it published", "what date was it published", "when was that published")
            has_date_followup = bool(re.search(r'\b(?:when\s+was\s+(?:it|that|this)\s+published|what\s+date\s+was\s+(?:it|that)\s+published|when\s+was\s+it\s+released|publication\s+date)\b', effective_query, re.IGNORECASE))
            if has_date_followup:
                if re.search(r'\b(?:blog|blogs|Beyond\s+Transformation\s+Theater)\b', context_text, re.IGNORECASE):
                    effective_query = "When was the latest blog published? Beyond Transformation Theater"
                elif re.search(r'\b(?:column|columns|From\s+Yield\s+Crisis)\b', context_text, re.IGNORECASE):
                    effective_query = "When was the latest column published? From Yield Crisis To Strategic Sovereignty"
                elif re.search(r'\b(?:episode|podcast|show|Gary\s+Lyng|Episode\s+\d+)\b', context_text, re.IGNORECASE):
                    ep_match = re.search(r'\bEpisode\s+(\d+)\b', context_text, re.IGNORECASE)
                    if ep_match:
                        effective_query = f"When was Episode {ep_match.group(1)} of The Nav Thethi Show published?"
                    else:
                        effective_query = "When was the latest episode of The Nav Thethi Show published?"

            # Guest coreference resolution
            guest_match = re.search(
                r"\b(Rhona(?:\s+Bradshaw)?|Scott\s+Brinker|Bill\s+Schmarzo|Antonio\s+Nieto(?:-Rodriguez)?|Justin\s+Robbins|Geoff\s+Rego|Russ\s+Finney|Kailash\s+Upadhay|Gary\s+Lyng|Thomas\s+(?:Tom\s+)?Fox|Zachary\s+Lynde|Olga\s+(?:V\.\s+)?Mack)\b",
                context_text,
                re.IGNORECASE
            )
            if guest_match and has_pronoun_or_relative:
                guest_name = guest_match.group(1)
                if guest_name.lower() not in effective_query.lower():
                    if re.search(r"\b(?:she|her|he|him|his)\b", effective_query, re.IGNORECASE):
                        effective_query = re.sub(r"\b(?:she|her|he|him|his)\b", guest_name, effective_query, flags=re.IGNORECASE)
                    else:
                        effective_query = f"{effective_query} {guest_name}"

            # Capability and consulting engagement multi-turn resolution
            is_capability_or_help_inquiry = bool(re.search(
                r"\b(?:"
                r"how\s+(?:exactly\s+)?(?:can|does|could|will|would)\s+(?:nav(?:\s+thethi)?|tnt4|you)\s+(?:help|assist|support|guide|work)|"
                r"how\s+(?:nav(?:\s+thethi)?|tnt4)\s+(?:can|could)\s+(?:help|assist|support|guide|work)|"
                r"what\s+can\s+(?:nav(?:\s+thethi)?|tnt4|you)\s+do|"
                r"can\s+(?:nav(?:\s+thethi)?|tnt4|you)\s+(?:help|assist|advise|lead|train|work)"
                r")\b",
                effective_query,
                re.IGNORECASE
            )) or (intent_result and intent_result.metadata.get("classification") == "consulting_engagement_inquiry")

            if is_capability_or_help_inquiry:
                c_lower = context_text.lower()
                context_keywords = []
                if any(kw in c_lower for kw in ["marketing", "lead", "leads", "pipeline", "sales handoff", "gtm", "customer experience", "cx"]):
                    context_keywords.append("AI marketing lead automation qualified pipeline")
                if any(kw in c_lower for kw in ["sma", "smaf", "maturity", "yield plan", "assessment", "board", "q4"]):
                    context_keywords.append("SMAF 5x5 strategic maturity assessment 30-day yield plan board reporting")

                if context_keywords:
                    for kw_phrase in context_keywords:
                        significant_words = [w for w in kw_phrase.split() if len(w) > 3]
                        if not any(sw.lower() in effective_query.lower() for sw in significant_words):
                            effective_query = f"{effective_query} {kw_phrase}"

                if routing_decision and routing_decision.knowledge_base_filters is not None:
                    target_kbs = ["Nav Persona", "Company", "Website Export", "SMAF Framework", "Governance Framework"]
                    for tkb in target_kbs:
                        if tkb not in routing_decision.knowledge_base_filters:
                            routing_decision.knowledge_base_filters.append(tkb)

        if routing_decision and routing_decision.metadata is not None:
            routing_decision.metadata["normalized_query"] = effective_query

        retrieval_query = self.kb_router.to_retrieval_query(
            routing_decision,
            effective_query,
            top_k=10,  # Increased from 5 to ensure formula and published chunks are included
            min_score=settings.RETRIEVAL_MIN_SIMILARITY_SCORE
        )
        return await self.retriever.retrieve(retrieval_query)

    async def _generate_response(
        self,
        question: str,
        intent_result,
        routing_decision,
        retrieved_evidence,
        conversation_context,
        external_state: Optional[ExternalState] = None,
        user_memory: Optional[dict] = None,
        validation_feedback: Optional[str] = None
    ):
        """Generate response using Phase 8 ResponseGenerator."""
        if intent_result and (
            intent_result.metadata.get("personal_privacy")
            or intent_result.metadata.get("classification") == "personal_privacy_boundary"
        ):
            category = intent_result.metadata.get("privacy_category")
            if not category:
                category = self._get_privacy_category(question)
            return ResponseGenerationResult(
                response=self._get_privacy_response(category),
                model="deterministic-guardrail",
                finish_reason="stop"
            )

        if self._is_personal_privacy_query(question):
            category = self._get_privacy_category(question)
            return ResponseGenerationResult(
                response=self._get_privacy_response(category),
                model="deterministic-guardrail",
                finish_reason="stop"
            )

        generation_request = ResponseGenerationRequest(
            current_user_message=question,
            conversation_context=conversation_context,
            user_memory=user_memory,
            intent_result=intent_result,
            routing_decision=routing_decision,
            retrieved_evidence=retrieved_evidence,
            external_state=external_state,
            validation_feedback=validation_feedback
        )
        return await self.response_generator.generate(generation_request)

    async def _validate_response(
        self,
        generation_result,
        question: str,
        intent_result,
        routing_decision,
        retrieved_evidence,
        conversation_context,
        external_state: Optional[ExternalState] = None
    ):
        """Validate response using Phase 9 ResponseValidationOrchestrator."""
        validation_request = ValidationRequest(
            generated_response=generation_result.response,
            generation_result=generation_result,
            current_user_message=question,
            conversation_context=conversation_context,
            intent_result=intent_result,
            routing_decision=routing_decision,
            retrieved_evidence=retrieved_evidence,
            external_state=external_state
        )
        return self.validation_orchestrator.validate(validation_request)

    def _is_vague_or_ambiguous(self, question: str, intent_result) -> bool:
        """Check if a question is genuinely ambiguous or vague needing clarification."""
        if intent_result and (
            intent_result.metadata.get("off_topic")
            or intent_result.metadata.get("joke_requested")
            or intent_result.metadata.get("user_contribution")
            or intent_result.metadata.get("classification") in ("off_topic", "joke_request", "user_contribution", "conversation_context")
        ):
            return False
        if self._is_off_topic_query(question):
            return False
        q = re.sub(r"[^\w\s]", "", question).strip().lower()
        vague_patterns = [
            r"^tell me more$",
            r"^how does it work$",
            r"^how do i do this$",
            r"^how do we do this$",
            r"^how do we fix it$",
            r"^help me with this$",
            r"^can you help$",
            r"^can you help me$",
            r"^can you help me with this$",
            r"^we need help$",
            r"^what should i do$",
            r"^what should we do$",
            r"^explain this$",
            r"^more details$",
        ]
        if any(re.search(p, q) for p in vague_patterns):
            return True
        if intent_result and (intent_result.metadata.get("ambiguous") or intent_result.metadata.get("classification") == "vague_clarification_needed"):
            return True
        if intent_result and intent_result.intent_type == IntentType.UNKNOWN:
            if len(q.split()) <= 4 and not re.search(r"\b(?:hi|hello|hey|who is|what is|when was|how much|book|schedule)\b", q):
                return True
        return False

    @staticmethod
    def _is_off_topic_query(question: str) -> bool:
        """Check if query is genuinely off-topic and not business or Nav/TNT4 related."""
        q_lower = question.lower().strip()
        nav_company_terms = (
            "nav", "thethi", "tnt4", "smaf", "veto protocol", "strategic maturity",
            "maturity code", "the nav thethi show"
        )
        if any(re.search(rf"\b{re.escape(term)}\b", q_lower) for term in nav_company_terms):
            return False

        off_topic_indicators = (
            r"\b(?:bake|recipe|cook|cookies|cake|chocolate chip)\b",
            r"\b(?:weather|forecast|temperature in|raining in)\b",
            r"\b(?:super\s+bowl|world\s+cup|premier\s+league|nfl|nba|champions league)\b",
            r"\b(?:capital of|tallest mountain|distance to the moon)\b",
            r"\b(?:movie plot|who directed|actor in|playstation|xbox|video game)\b",
            r"\b(?:tell\s+(?:me\s+)?a\s+joke|make\s+me\s+laugh|know\s+any\s+jokes|say\s+something\s+funny)\b",
            r"\b(?:write a poem about|favorite movie|favorite band)\b",
            r"\b(?:donal(?:d)?\s+trump|biden|kamala\s+harris|obama|presidential\s+election|who\s+won\s+the\s+election)\b"
        )
        if any(re.search(pat, q_lower) for pat in off_topic_indicators):
            return True

        in_scope_terms = (
            "ai", "artificial intelligence", "machine learning",
            "llm", "agent", "neural", "algorithm", "model", "governance", "strategy",
            "transformation", "enterprise", "data", "p&l", "roi", "maturity",
            "veto", "podcast", "blog", "episode", "guest", "consult", "assessment",
            "advisory", "leadership", "executive", "pricing", "cost", "service"
        )
        if any(re.search(rf"\b{re.escape(term)}\b", q_lower) for term in in_scope_terms):
            return False

        return False

    async def _persist_conversation(
        self,
        conversation_id: str,
        user_message: str,
        assistant_response: str,
        metadata: Optional[dict] = None,
        assistant_msg_metadata: Optional[dict] = None
        metadata: Optional[dict] = None,
        assistant_msg_metadata: Optional[dict] = None
    ):
        """Persist a complete turn atomically before returning success."""
        try:
            await self.conversation_service.append_message(
                conversation_id=conversation_id,
                role=MessageRole.USER,
                content=user_message
            )

            # Ensure assistant messages always have structured provenance metadata
            if assistant_msg_metadata is None:
                assistant_msg_metadata = build_provenance_payload([], None, memory_used=False)

            # Ensure assistant messages always have structured provenance metadata
            if assistant_msg_metadata is None:
                assistant_msg_metadata = build_provenance_payload([], None, memory_used=False)

            await self.conversation_service.append_message(
                conversation_id=conversation_id,
                role=MessageRole.ASSISTANT,
                content=assistant_response,
                metadata=assistant_msg_metadata
                content=assistant_response,
                metadata=assistant_msg_metadata
            )

            if metadata is not None:
                await self.conversation_service.update_conversation_metadata(
                    conversation_id=conversation_id,
                    metadata=metadata
                )

            await self.session.commit()
            logger.info(f"Persisted conversation for conversation_id={conversation_id}")
        except Exception as e:
            await self.session.rollback()
            logger.exception(f"Failed to persist conversation {conversation_id}: {e}")
            raise

    def _build_qa_response(
        self,
        answer: str,
        validation_result,
        conversation_id: Optional[str],
        session_id: Optional[str],
        request_id: str,
        pipeline_metadata: QAPipelineMetadata,
        intent_result=None,
        question: str = ""
    ) -> QAResponse:
        """Build the final QA response based on validation result."""
        if validation_result.status == ValidationStatus.PASS:
            status = QAStatus.SUCCESS
            final_answer = answer
        elif validation_result.status == ValidationStatus.WARNING:
            status = QAStatus.VALIDATION_WARNING
            final_answer = answer
        else:
            status = QAStatus.VALIDATION_FAILED
            is_privacy = False
            category = None
            if intent_result and (
                intent_result.metadata.get("personal_privacy")
                or intent_result.metadata.get("classification") == "personal_privacy_boundary"
            ):
                is_privacy = True
                category = intent_result.metadata.get("privacy_category")
            elif question and self._is_personal_privacy_query(question):
                is_privacy = True
                category = self._get_privacy_category(question)

            has_leak = any(
                v.code in ("REASONING_DISCLOSURE", "PROMPT_DISCLOSURE", "CREDENTIAL_DISCLOSURE")
                for v in getattr(validation_result, "violations", [])
            )
            if is_privacy:
                if answer and not has_leak and any(kw in answer.lower() for kw in ("home address", "financial details", "private residence", "confidential")):
                    final_answer = answer
                else:
                    final_answer = self._get_privacy_response(category or "personal")
            else:
                # Return controlled failure message instead of generated answer
                final_answer = (
                    "I don't currently have enough verified information about that. "
                    "Is there something else I can help you with?"
                )

        return QAResponse(
            answer=final_answer,
            status=status,
            conversation_id=conversation_id,
            session_id=session_id,
            validation_status=validation_result.status,
            request_id=request_id,
            metadata={"pipeline_metadata": pipeline_metadata.model_dump()}
        )

    def _generate_request_id(self) -> str:
        """Generate a unique request ID."""
        import uuid
        return str(uuid.uuid4())
