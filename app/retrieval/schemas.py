from enum import Enum
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field
from app.intelligence.schemas import NavConcernClassification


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
    nav_concern: Optional[NavConcernClassification] = None
    asks_latest_media: bool = False  # Set by the intent analyzer: user wants Nav's newest video or appearance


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


class EvaluationQuery(BaseModel):
    """Single query in the evaluation dataset."""
    query_text: str
    expected_document: str
    expected_knowledge_base: Optional[str] = None
    expected_section: Optional[str] = None
    expected_subsection: Optional[str] = None
    expected_chunk_id: Optional[str] = None
    query_category: Optional[str] = None  # For grouping queries


class EvaluationResult(BaseModel):
    """Result of evaluating a single query."""
    query: EvaluationQuery
    retrieved_at_k5: List[RetrievedEvidence] = Field(default_factory=list)
    retrieved_at_k10: List[RetrievedEvidence] = Field(default_factory=list)
    found_at_rank_k5: Optional[int] = None  # Rank where expected chunk was found (1-indexed)
    found_at_rank_k10: Optional[int] = None
    failure_category: Optional[str] = None  # Categorized failure reason
    failure_notes: Optional[str] = None


class EvaluationMetrics(BaseModel):
    """Overall evaluation metrics."""
    total_queries: int
    recall_at_5: float
    recall_at_10: float
    mrr: float  # Mean Reciprocal Rank
    avg_similarity_score: float
    failure_categories: Dict[str, int] = Field(default_factory=dict)


class EvaluationReport(BaseModel):
    """Complete evaluation report."""
    metrics: EvaluationMetrics
    results: List[EvaluationResult]
    failures: List[EvaluationResult] = Field(default_factory=list)
    generated_at: str
