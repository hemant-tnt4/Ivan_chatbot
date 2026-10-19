from enum import Enum
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, model_validator


class KnowledgeSourceType(str, Enum):
    GLOBAL_RULES = "GLOBAL_RULES"
    BEHAVIOR = "BEHAVIOR"
    REASONING = "REASONING"
    FACTUAL = "FACTUAL"
    FRAMEWORK = "FRAMEWORK"
    PUBLISHED_CONTENT = "PUBLISHED_CONTENT"
    SPECIAL_CONTEXT = "SPECIAL_CONTEXT"


class ScopeType(str, Enum):
    GLOBAL = "global"
    SHARED = "shared"
    PERSONA = "persona"


class IngestionFileSpec(BaseModel):
    file_path: str
    file_name: str
    knowledge_base: str
    source_type: KnowledgeSourceType
    scope_type: ScopeType
    persona_id: Optional[str] = None
    checksum: str

    @model_validator(mode="after")
    def validate_scope_persona_invariants(self):
        if self.scope_type in (ScopeType.GLOBAL, ScopeType.SHARED) and self.persona_id is not None:
            raise ValueError(f"persona_id must be None when scope_type is '{self.scope_type.value}'")
        if self.scope_type == ScopeType.PERSONA and not self.persona_id:
            raise ValueError("persona_id must be specified when scope_type is 'persona'")
        return self


class ParsedNode(BaseModel):
    node_type: str  # heading, paragraph, table, code_block, list
    level: Optional[int] = None
    heading_text: Optional[str] = None
    content: str
    heading_hierarchy: List[str] = Field(default_factory=list)


class ChunkSpec(BaseModel):
    chunk_index: int
    content: str
    embedded_text: str  # Heading lineage prepended text
    heading_path: Optional[str] = None
    section: Optional[str] = None
    subsection: Optional[str] = None
    content_type: str = "text"
    token_count: int
    source_type: KnowledgeSourceType
    scope_type: ScopeType
    persona_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
