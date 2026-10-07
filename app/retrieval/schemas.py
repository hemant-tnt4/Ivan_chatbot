from enum import Enum
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field


class ScopeType(str, Enum):
    GLOBAL = "global"
    SHARED = "shared"
    PERSONA = "persona"


class RetrievalScope(BaseModel):
    """Defines which knowledge scopes to search within."""
    include_global: bool = True
    include_shared: bool = True
    include_persona: bool = True
    persona_id: Optional[str] = "nav"  # Current active persona


class RetrievalQuery(BaseModel):
    """Query object for retrieval operations."""
    query_text: str
    top_k: int = Field(default=5, ge=1, le=50)
    scope: RetrievalScope = Field(default_factory=RetrievalScope)
    knowledge_base_filters: Optional[List[str]] = None
    source_type_filters: Optional[List[str]] = None  # Optional source_type constraints
    min_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    rerank: bool = False


class RetrievedEvidence(BaseModel):
    """Single piece of retrieved evidence with metadata."""
    chunk_id: str
    document_id: str
    document_name: str
    content: str
    heading_path: Optional[str] = None
    section: Optional[str] = None
    subsection: Optional[str] = None
    source_type: str
    scope_type: str
    persona_id: Optional[str] = None
    token_count: int
    similarity_score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Complete retrieval result with evidence list."""
    query: str
    evidence: List[RetrievedEvidence]
    total_found: int
    retrieval_metadata: Dict[str, Any] = Field(default_factory=dict)


class RerankerStrategy(str, Enum):
    NONE = "none"
    RECIPROCAL_RANK_FUSION = "rrf"
    SCORE_NORMALIZATION = "normalize"
