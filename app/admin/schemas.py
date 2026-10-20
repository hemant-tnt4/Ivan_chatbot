"""Pydantic schemas for the admin panel API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, EmailStr, Field, field_validator


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
class AdminLoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)
    password: str = Field(..., min_length=1)


class AdminTokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = 3600  # seconds


class AdminRefreshRequest(BaseModel):
    refresh_token: str


class AdminMeResponse(BaseModel):
    id: uuid.UUID
    username: str
    email: str
    role: str
    is_active: bool
    last_login_at: Optional[datetime]
    created_at: datetime


# ---------------------------------------------------------------------------
# Knowledge Base Documents
# ---------------------------------------------------------------------------
class DocumentListItem(BaseModel):
    id: uuid.UUID
    name: str
    knowledge_base: str
    source_type: str
    scope_type: str
    persona_id: Optional[str]
    version: int
    created_at: datetime
    updated_at: datetime
    chunk_count: int = 0


class DocumentDetail(DocumentListItem):
    doc_metadata: Dict[str, Any]


class DocumentListResponse(BaseModel):
    total: int
    items: List[DocumentListItem]


class ChunkItem(BaseModel):
    id: uuid.UUID
    chunk_index: int
    content: str
    heading_path: Optional[str]
    section: Optional[str]
    subsection: Optional[str]
    content_type: str
    token_count: int
    is_excluded: bool = False
    created_at: datetime


class ChunkListResponse(BaseModel):
    document_id: uuid.UUID
    document_name: str
    total: int
    items: List[ChunkItem]


class ChunkUpdateRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=50_000)


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------
class KBStatsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    knowledge_bases: List[Dict[str, Any]]
    total_conversations: int
    total_messages: int


# ---------------------------------------------------------------------------
# Admin user management
# ---------------------------------------------------------------------------
class AdminCreateUserRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=8)
    role: str = Field(default="admin")

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        if v not in ("admin", "viewer"):
            raise ValueError("role must be 'admin' or 'viewer'")
        return v


class AdminUserResponse(BaseModel):
    id: uuid.UUID
    username: str
    email: str
    role: str
    is_active: bool
    created_at: datetime


class AdminChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1)
    new_password: str = Field(..., min_length=8)


# ---------------------------------------------------------------------------
# Manual Document Creation & Reindex
# ---------------------------------------------------------------------------
class CreateDocumentRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255, description="Document filename, e.g. Services_FAQ.md")
    knowledge_base: str = Field(default="General", min_length=1, max_length=100)
    content: str = Field(..., min_length=10, description="Markdown or text content")
    scope_type: str = Field(default="global")
    persona_id: Optional[str] = None


class ReindexResponse(BaseModel):
    success: bool
    document_id: uuid.UUID
    chunks_reindexed: int
    message: str


# ---------------------------------------------------------------------------
# Audit Logs
# ---------------------------------------------------------------------------
class AdminAuditLogItem(BaseModel):
    id: uuid.UUID
    user_id: Optional[uuid.UUID]
    username: str
    action: str
    target_type: str
    target_id: Optional[str]
    details: Optional[Dict[str, Any]]
    ip_address: Optional[str]
    created_at: datetime


class AdminAuditLogResponse(BaseModel):
    total: int
    items: List[AdminAuditLogItem]


# ---------------------------------------------------------------------------
# Message Evaluations & Active Learning Feedback
# ---------------------------------------------------------------------------
class MessageEvaluationCreateRequest(BaseModel):
    conversation_id: uuid.UUID
    is_helpful: bool
    reason: Optional[str] = Field(default=None, max_length=100)
    notes: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MessageEvaluationResponse(BaseModel):
    id: uuid.UUID
    conversation_id: uuid.UUID
    message_id: uuid.UUID
    admin_user_id: uuid.UUID
    is_helpful: bool
    reason: Optional[str] = None
    notes: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class ChunkQuickCorrectRequest(BaseModel):
    new_content: str = Field(..., min_length=1, max_length=50_000)
    sync_disk_file: bool = Field(default=True)
    reason: Optional[str] = Field(default=None, max_length=255)


class ChunkQuickCorrectResponse(BaseModel):
    success: bool
    chunk_id: uuid.UUID
    document_name: str
    token_count: int
    content_hash: str
    disk_file_synced: bool
    message: str


class ChunkQuickExcludeRequest(BaseModel):
    reason: Optional[str] = Field(default=None, max_length=500)


class MessageDirectCorrectRequest(BaseModel):
    conversation_id: uuid.UUID
    corrected_answer: str = Field(..., min_length=5, max_length=50_000, description="The authoritative verified answer")
    issue_category: Optional[str] = Field(default="incorrect_fact", max_length=100)
    notes: Optional[str] = Field(default=None, max_length=2000)
    sync_disk_file: bool = Field(default=True)


class MessageDirectCorrectResponse(BaseModel):
    success: bool
    message_id: uuid.UUID
    chunk_id: uuid.UUID
    document_name: str
    heading_path: Optional[str] = None
    token_count: int
    content_hash: str
    disk_file_synced: bool
    message: str


# ---------------------------------------------------------------------------
# Conversations & Sessions
# ---------------------------------------------------------------------------
class ConversationListItem(BaseModel):
    id: uuid.UUID
    session_id: str
    contact_id: Optional[str] = None
    user_id: Optional[str] = None
    summary: Optional[str] = None
    current_state: Optional[str] = None
    current_topic: Optional[str] = None
    message_count: int = 0
    latest_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    items: List[ConversationListItem]


class ConversationMessageItem(BaseModel):
    id: uuid.UUID
    role: str
    content: str
    msg_metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    evaluations: List[MessageEvaluationResponse] = Field(default_factory=list)


class ConversationDetailResponse(BaseModel):
    id: uuid.UUID
    session_id: str
    contact_id: Optional[str] = None
    user_id: Optional[str] = None
    summary: Optional[str] = None
    current_state: Optional[str] = None
    current_topic: Optional[str] = None
    conv_metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    messages: List[ConversationMessageItem] = Field(default_factory=list)



# ---------------------------------------------------------------------------
# Chunk Exclusions Lifecycle
# ---------------------------------------------------------------------------
class ChunkExclusionTargetItem(BaseModel):
    id: uuid.UUID
    exclusion_id: uuid.UUID
    chunk_id: Optional[uuid.UUID] = None
    chunk_content_hash: str
    target_role: str  # confirmed, quarantine, released
    created_at: datetime


class ChunkExclusionItem(BaseModel):
    id: uuid.UUID
    document_name: str
    heading_path: Optional[str] = None
    content_hash: str
    confirmed_content_hash: Optional[str] = None
    section_baseline_hash: Optional[str] = None
    current_content_hash: Optional[str] = None
    current_chunk_id: Optional[uuid.UUID] = None
    status: str  # active, stale, orphaned, resolved
    active: bool
    reason: Optional[str] = None
    created_by: Optional[uuid.UUID] = None
    reviewed_by: Optional[uuid.UUID] = None
    last_reviewed_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime
    targets: List[ChunkExclusionTargetItem] = Field(default_factory=list)


class ChunkExclusionListResponse(BaseModel):
    total: int
    items: List[ChunkExclusionItem]


class ExclusionCreateRequest(BaseModel):
    document_name: str
    chunk_id: uuid.UUID
    reason: Optional[str] = None


class ExclusionConfirmRequest(BaseModel):
    confirmed_chunk_ids: Optional[List[uuid.UUID]] = None
    released_chunk_ids: Optional[List[uuid.UUID]] = None


class ExclusionReassignRequest(BaseModel):
    new_chunk_id: uuid.UUID



