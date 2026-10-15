import uuid
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.core.config import settings


class Base(DeclarativeBase):
    pass


class DocumentModel(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    knowledge_base: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    source_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    scope_type: Mapped[str] = mapped_column(String(50), nullable=False, default="shared", index=True)
    persona_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    doc_metadata: Mapped[Dict[str, Any]] = mapped_column("metadata", JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    chunks: Mapped[List["DocumentChunkModel"]] = relationship(
        "DocumentChunkModel", back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint(
            "(scope_type IN ('global', 'shared') AND persona_id IS NULL) OR (scope_type = 'persona' AND persona_id IS NOT NULL)",
            name="chk_documents_scope_persona"
        ),
    )


class DocumentChunkModel(Base):
    __tablename__ = "document_chunks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    heading_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True, index=True)
    section: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    subsection: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    content_type: Mapped[str] = mapped_column(String(50), nullable=False, default="text")
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    source_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    scope_type: Mapped[str] = mapped_column(String(50), nullable=False, default="shared", index=True)
    persona_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True)
    chunk_metadata: Mapped[Dict[str, Any]] = mapped_column("metadata", JSONB, default=dict)
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(settings.EMBEDDING_DIMENSION), nullable=True)
    is_excluded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    document: Mapped["DocumentModel"] = relationship("DocumentModel", back_populates="chunks")
    exclusion_targets: Mapped[List["ChunkExclusionTargetModel"]] = relationship(
        "ChunkExclusionTargetModel", back_populates="chunk", foreign_keys="ChunkExclusionTargetModel.chunk_id"
    )

    __table_args__ = (
        Index("idx_document_chunks_document_id", "document_id"),
        Index("idx_document_chunks_heading_path", "heading_path"),
        Index("idx_document_chunks_is_excluded", "is_excluded"),
        Index("idx_document_chunks_metadata", "metadata", postgresql_using="gin"),
        Index(
            "idx_document_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        CheckConstraint(
            "(scope_type IN ('global', 'shared') AND persona_id IS NULL) OR (scope_type = 'persona' AND persona_id IS NOT NULL)",
            name="chk_document_chunks_scope_persona"
        ),
    )


class ConversationModel(Base):
    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    owner_session_hash: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("guest_sessions.token_hash", ondelete="CASCADE"),
        nullable=True,
        index=True
    )
    user_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    contact_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, index=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    current_state: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, default="IDLE")
    current_topic: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    conv_metadata: Mapped[Dict[str, Any]] = mapped_column("metadata", JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    messages: Mapped[List["MessageModel"]] = relationship(
        "MessageModel", back_populates="conversation", cascade="all, delete-orphan", order_by="MessageModel.created_at"
    )


class GuestSessionModel(Base):
    __tablename__ = "guest_sessions"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)


class UserMemoryModel(Base):
    __tablename__ = "user_memories"

    session_token_hash: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("guest_sessions.token_hash", ondelete="CASCADE"),
        primary_key=True
    )
    user_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    memory_data: Mapped[Dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class MessageModel(Base):
    __tablename__ = "messages"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    role: Mapped[str] = mapped_column(String(50), nullable=False) # 'user', 'assistant', 'system'
    content: Mapped[str] = mapped_column(Text, nullable=False)
    msg_metadata: Mapped[Dict[str, Any]] = mapped_column("metadata", JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    conversation: Mapped["ConversationModel"] = relationship("ConversationModel", back_populates="messages")
    evaluations: Mapped[List["MessageEvaluationModel"]] = relationship(
        "MessageEvaluationModel", back_populates="message", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("idx_messages_conversation_id_created_at", "conversation_id", "created_at"),
    )


class AppointmentModel(Base):
    __tablename__ = "appointments"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False
    )
    contact_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    email: Mapped[Optional[str]] = mapped_column(String(320), nullable=True)
    phone: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    company_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    issue: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    calendar_event_id: Mapped[Optional[str]] = mapped_column(String(128))
    requested_date: Mapped[Optional[date]] = mapped_column(Date)
    requested_start_time: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    requested_time_text: Mapped[Optional[str]] = mapped_column(String(128))
    start_time: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    end_time: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    timezone: Mapped[Optional[str]] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    state: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="BOOKING_REQUESTED"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'confirmed', 'failed', 'cancelled')",
            name="chk_appointments_status"
        ),
        CheckConstraint(
            "state IN ('BOOKING_REQUESTED', 'COLLECTING_DETAILS', "
            "'READY_FOR_AVAILABILITY', 'SLOTS_SHOWN', 'SLOT_SELECTED', "
            "'BOOKING_IN_PROGRESS', 'BOOKED', 'BOOKING_FAILED', 'CANCELLED')",
            name="chk_appointments_state"
        ),
        Index(
            "uq_appointments_pending_conversation",
            "conversation_id",
            unique=True,
            postgresql_where=(status == "pending")
        ),
        Index("idx_appointments_conversation_created", "conversation_id", "created_at"),
        Index("ix_appointments_calendar_event_id", "calendar_event_id", unique=True),
    )


class AdminUserModel(Base):
    """Admin panel users. Passwords stored as bcrypt hashes."""
    __tablename__ = "admin_users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    username: Mapped[str] = mapped_column(String(100), nullable=False, unique=True, index=True)
    email: Mapped[str] = mapped_column(String(320), nullable=False, unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(50), nullable=False, default="admin")
    is_active: Mapped[bool] = mapped_column(nullable=False, default=True)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        CheckConstraint("role IN ('admin', 'viewer')", name="chk_admin_users_role"),
    )


class AdminAuditLogModel(Base):
    """Audit log for tracking administrative actions."""
    __tablename__ = "admin_audit_logs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    username: Mapped[str] = mapped_column(String(100), nullable=False)
    action: Mapped[str] = mapped_column(String(100), nullable=False)
    target_type: Mapped[str] = mapped_column(String(50), nullable=False)
    target_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    details: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index("ix_admin_audit_logs_action", "action"),
        Index("ix_admin_audit_logs_created_at", "created_at"),
        Index("ix_admin_audit_logs_user_id", "user_id"),
    )


class ChunkExclusionModel(Base):
    """Registry of knowledge chunk exclusions to filter them out of retrieval."""
    __tablename__ = "chunk_exclusions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_name: Mapped[str] = mapped_column(String(255), nullable=False)
    heading_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active", server_default=text("'active'"))
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default=text("true"))
    confirmed_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    section_baseline_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    current_content_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    current_chunk_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True
    )
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_by: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("admin_users.id", ondelete="SET NULL"), nullable=True
    )
    last_reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    reviewed_by: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("admin_users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    exclusion_targets: Mapped[List["ChunkExclusionTargetModel"]] = relationship(
        "ChunkExclusionTargetModel", back_populates="exclusion", cascade="all, delete-orphan", foreign_keys="ChunkExclusionTargetModel.exclusion_id"
    )
    current_chunk: Mapped[Optional["DocumentChunkModel"]] = relationship(
        "DocumentChunkModel", foreign_keys=[current_chunk_id]
    )

    __table_args__ = (
        CheckConstraint("status IN ('active', 'stale', 'orphaned', 'resolved')", name="chk_chunk_exclusions_status"),
        CheckConstraint(
            "(active = true AND status IN ('active', 'stale')) OR (active = false AND status IN ('orphaned', 'resolved'))",
            name="chk_chunk_exclusions_active_status",
        ),
        CheckConstraint(
            "status NOT IN ('active', 'resolved') OR current_content_hash IS NOT NULL",
            name="chk_cch_active_not_null",
        ),
        CheckConstraint(
            "status != 'orphaned' OR current_content_hash IS NULL",
            name="chk_cch_orphaned_null",
        ),
        CheckConstraint(
            "status != 'active' OR section_baseline_hash IS NOT NULL",
            name="chk_sbh_active_not_null",
        ),
        Index("ix_chunk_exclusions_doc_heading_hash", "document_name", "heading_path", "content_hash"),
        Index(
            "uq_chunk_exclusions_active_hash",
            "document_name",
            "heading_path",
            "content_hash",
            unique=True,
            postgresql_where=(active == True),
        ),
        Index("ix_chunk_exclusions_active", "active"),
        Index("ix_chunk_exclusions_status", "status"),
        Index("ix_chunk_exclusions_document_name", "document_name"),
        Index("ix_chunk_exclusions_created_at", "created_at"),
        Index("ix_chunk_exclusions_created_by", "created_by"),
    )


class ChunkExclusionTargetModel(Base):
    """Junction table linking exclusions to affected chunks with explicit target roles."""
    __tablename__ = "chunk_exclusion_targets"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    exclusion_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chunk_exclusions.id", ondelete="CASCADE"), nullable=False
    )
    chunk_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True
    )
    chunk_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    target_role: Mapped[str] = mapped_column(
        String(20), nullable=False, default="confirmed", server_default=text("'confirmed'")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    exclusion: Mapped["ChunkExclusionModel"] = relationship("ChunkExclusionModel", back_populates="exclusion_targets", foreign_keys=[exclusion_id])
    chunk: Mapped[Optional["DocumentChunkModel"]] = relationship("DocumentChunkModel", back_populates="exclusion_targets", foreign_keys=[chunk_id])

    __table_args__ = (
        CheckConstraint(
            "target_role IN ('confirmed', 'quarantine', 'released')",
            name="chk_cet_target_role",
        ),
        Index("idx_cet_exclusion_id", "exclusion_id"),
        Index("idx_cet_chunk_id", "chunk_id"),
        Index("idx_cet_hash", "chunk_content_hash"),
        Index(
            "uq_cet_exclusion_chunk",
            "exclusion_id",
            "chunk_id",
            unique=True,
            postgresql_where=(chunk_id.is_not(None)),
        ),
    )



class ChunkCorrectionModel(Base):
    """In-DB override registry for corrected knowledge chunk content."""
    __tablename__ = "chunk_corrections"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_name: Mapped[str] = mapped_column(String(255), nullable=False)
    heading_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    corrected_content: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    created_by: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("admin_users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    __table_args__ = (
        CheckConstraint("status IN ('active', 'stale', 'discarded')", name="chk_chunk_corrections_status"),
        Index("ix_chunk_corrections_doc_heading_hash", "document_name", "heading_path", "content_hash"),
        Index(
            "uq_chunk_corrections_active_hash",
            "document_name",
            "heading_path",
            "content_hash",
            unique=True,
            postgresql_where=(status == "active"),
        ),
        Index("ix_chunk_corrections_status", "status"),
        Index("ix_chunk_corrections_created_at", "created_at"),
        Index("ix_chunk_corrections_created_by", "created_by"),
    )


class MessageEvaluationModel(Base):
    """Administrator feedback and evaluations for assistant messages."""
    __tablename__ = "message_evaluations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("messages.id", ondelete="CASCADE"), nullable=False
    )
    admin_user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("admin_users.id", ondelete="CASCADE"), nullable=False
    )
    is_helpful: Mapped[bool] = mapped_column(Boolean, nullable=False)
    reason: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    eval_metadata: Mapped[Dict[str, Any]] = mapped_column("metadata", JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    conversation: Mapped["ConversationModel"] = relationship("ConversationModel")
    message: Mapped["MessageModel"] = relationship("MessageModel", back_populates="evaluations")
    admin_user: Mapped["AdminUserModel"] = relationship("AdminUserModel")

    __table_args__ = (
        UniqueConstraint("message_id", "admin_user_id", name="uq_message_evaluations_message_admin"),
        Index("ix_message_evaluations_conv_id", "conversation_id"),
        Index("ix_message_evaluations_message_id", "message_id"),
        Index("ix_message_evaluations_admin_user_id", "admin_user_id"),
        Index("ix_message_evaluations_created_at", "created_at"),
    )


