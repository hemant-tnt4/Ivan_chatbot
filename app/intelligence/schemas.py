from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class IntentType(str, Enum):
    """High-level intent categories."""
    INFORMATIONAL = "informational"
    EXPLANATORY = "explanatory"
    COMPARATIVE = "comparative"
    DIAGNOSTIC = "diagnostic"
    STRATEGIC = "strategic"
    PERSONA = "persona"
    COMPANY = "company"
    FRAMEWORK = "framework"
    CONVERSATIONAL = "conversational"
    APPOINTMENT_BOOKING = "appointment_booking"
    PERSONAL_ASSESSMENT = "personal_assessment"
    ASSESSMENT_BENCHMARK = "assessment_benchmark"
    ASSESSMENT_METHODOLOGY = "assessment_methodology"
    TASK_EXECUTION = "task_execution"
    UNKNOWN = "unknown"


class LeadIntentState(str, Enum):
    """Lead qualification intent categories."""
    EXPLORING = "EXPLORING"
    QUALIFIED_INTEREST = "QUALIFIED_INTEREST"
    HIGH_INTENT = "HIGH_INTENT"
    NOT_INTERESTED = "NOT_INTERESTED"
    UNKNOWN = "UNKNOWN"


class NavConcernCategory(str, Enum):
    CREDIBILITY_CONCERN = "CREDIBILITY_CONCERN"
    REPORTED_DISSATISFACTION = "REPORTED_DISSATISFACTION"
    CLIENT_OUTCOME_CONCERN = "CLIENT_OUTCOME_CONCERN"
    PROFESSIONAL_NEGATIVE_FEEDBACK = "PROFESSIONAL_NEGATIVE_FEEDBACK"


class NavConcernFacet(str, Enum):
    SKEPTICISM = "skepticism"
    THIRD_PARTY_ALLEGATION = "third_party_allegation"
    CREDENTIALS = "credentials"
    METHODOLOGY = "methodology"
    TESTIMONIALS = "testimonials"
    CASE_STUDIES = "case_studies"
    CLIENT_OUTCOMES = "client_outcomes"

class ConversationMode(str, Enum):
    """Conversational mode for tone and humor routing."""
    BUSINESS = "business"
    META_PERSONA = "meta_persona"
    PLAYFUL_CHALLENGE = "playful_challenge"
    DISTRESS = "distress"
    OTHER = "other"


class HumorPolicy(str, Enum):
    """Deterministic humor policy governing the response tone."""
    FORBIDDEN = "forbidden"
    ALLOWED_LIGHT = "allowed_light"
    ENCOURAGED = "encouraged"


class ScopeFit(str, Enum):
    """Assessment of whether a query fits Ivan's advisory role."""
    IN_SCOPE = "in_scope"
    NAV_PERSONAL_IRRELEVANT = "nav_personal_irrelevant"
    PERSONA_META = "persona_meta"
    OUT_OF_SCOPE = "out_of_scope"


class EvidenceCoverage(str, Enum):
    """Degree of factual evidence coverage retrieved for an in-scope question."""
    SUFFICIENT = "sufficient"
    PARTIAL = "partial"
    NONE = "none"


class GapStrategy(str, Enum):
    """Deterministic strategy for handling conversational scope and evidence gaps."""
    SERIOUS_EMPATHETIC = "serious_empathetic"
    SERIOUS_OR_POLITE_NONDISCLOSURE = "serious_or_polite_nondisclosure"
    WITTY_NAV_TRIVIA_DEFLECT = "witty_nav_trivia_deflect"
    WITTY_DEFLECT_AND_PIVOT = "witty_deflect_and_pivot"
    WITTY_PERSONA_ANSWER = "witty_persona_answer"
    HONEST_GAP_WITH_WIT = "honest_gap_with_wit"
    ANSWER_WHAT_I_KNOW = "answer_what_i_know"
    NORMAL_ANSWER = "normal_answer"



class NavConcernClassification(BaseModel):
    category: NavConcernCategory
    confidence: float = Field(ge=0.0, le=1.0)
    facets: List[NavConcernFacet] = Field(default_factory=list)
    subject_relevance: Literal["nav", "other", "uncertain"] = "nav"
    requested_evidence_type: Optional[Literal[
        "credentials", "methodology", "testimonials", "case_studies", "client_outcomes"
    ]] = None
    classification_source: Literal["deterministic", "intent_llm"] = "deterministic"



class IntentResult(BaseModel):
    """Structured result of intent analysis."""
    intent_type: IntentType

    @field_validator('intent_type', mode='before')
    @classmethod
    def normalize_intent_type(cls, v):
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @model_validator(mode='before')
    @classmethod
    def populate_selected_knowledge_bases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "knowledge_bases" in data and not data.get("selected_knowledge_bases"):
                data["selected_knowledge_bases"] = data["knowledge_bases"]
        return data

    query: str
    topics: List[str] = Field(default_factory=list)
    selected_knowledge_bases: List[str] = Field(default_factory=list, max_length=3)
    entities: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    requires_knowledge: bool = True
    requires_conversation_context: bool = False
    assessment_relevance: Literal["strong", "potential", "none"] = "none"
    assessment_relevance_reason: Optional[str] = None
    normalized_query: Optional[str] = None
    privacy_intent: Optional[Literal[
        "private_information_request",
        "public_information_request",
        "no_privacy_request",
    ]] = None
    context_sensitivity: Optional[Literal["ordinary", "sensitive", "uncertain"]] = None
    nav_concern: Optional[NavConcernClassification] = None
    conversation_mode: ConversationMode = ConversationMode.BUSINESS
    humor_policy: Optional[HumorPolicy] = None
    scope_fit: ScopeFit = ScopeFit.IN_SCOPE
    scope_reason: Optional[str] = None
    is_distress_or_sensitive: bool = False
    evidence_coverage: Optional[EvidenceCoverage] = None
    gap_strategy: Optional[GapStrategy] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IntentAnalysisInput(BaseModel):
    """Input for intent analysis."""
    current_message: str
    recent_context: Optional[List[Dict[str, Any]]] = None
    conversation_summary: Optional[str] = None
    persona_id: Optional[str] = "nav"
    available_knowledge_bases: List[str] = Field(default_factory=list)


class RoutingDecision(BaseModel):
    """Routing decision for knowledge base selection."""
    knowledge_bases: List[str] = Field(default_factory=list)
    knowledge_base_filters: Optional[List[str]] = None
    source_types: Optional[List[str]] = Field(default_factory=list)

    @field_validator('knowledge_bases', 'source_types', mode='before')
    @classmethod
    def coerce_none_to_list(cls, v: Optional[List[str]]) -> List[str]:
        if v is None:
            return []
        return v

    persona_id: Optional[str] = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    fallback_used: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)


class KnownTopic(str, Enum):
    """Canonical topics known to the system."""
    SMAF = "smaf"
    MATURITY_CODE = "maturity_code"
    AI_GOVERNANCE = "ai_governance"
    TNT4 = "tnt4"
    DIGITAL_TRANSFORMATION = "digital_transformation"
    NAV_PERSONA = "nav_persona"
    MEDIA_CONTENT = "media_content"
    PODCASTS = "podcasts"
    WEBSITE = "website"
    GLOBAL_RULES = "global_rules"
    ASSESSMENT = "assessment"
