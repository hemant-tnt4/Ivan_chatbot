from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator

from app.conversation.schemas import ConversationContext, ConversationSummary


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
    UNKNOWN = "unknown"


class IntentResult(BaseModel):
    """Structured result of intent analysis."""
    intent_type: IntentType
    query: str
    topics: List[str] = Field(default_factory=list)
    selected_knowledge_bases: List[str] = Field(default_factory=list, max_length=3)
    entities: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    requires_knowledge: bool = True
    requires_conversation_context: bool = False
    normalized_query: Optional[str] = None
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
<<<<<<< Updated upstream
    knowledge_bases: List[str] = Field(default_factory=list)
    source_types: List[str] = Field(default_factory=list)
=======
    knowledge_bases: Optional[List[str]] = Field(default_factory=list)
    knowledge_base_filters: Optional[List[str]] = None
    source_types: Optional[List[str]] = Field(default_factory=list)
    
    @field_validator('knowledge_bases', 'source_types', mode='before')
    @classmethod
    def coerce_none_to_list(cls, v):
        if v is None:
            return []
        return v

>>>>>>> Stashed changes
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
