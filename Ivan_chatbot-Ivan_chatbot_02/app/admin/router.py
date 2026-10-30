"""
Admin Panel API Router.

All endpoints under /api/v1/admin/* require a valid JWT access token
(issued at POST /api/v1/admin/auth/login).

Endpoints:
  POST   /api/v1/admin/auth/login
  POST   /api/v1/admin/auth/refresh
  POST   /api/v1/admin/auth/logout
  GET    /api/v1/admin/auth/me

  GET    /api/v1/admin/kb/stats
  GET    /api/v1/admin/kb/categories
  GET    /api/v1/admin/kb/documents
  POST   /api/v1/admin/kb/documents
  POST   /api/v1/admin/kb/upload
  GET    /api/v1/admin/kb/documents/{doc_id}
  DELETE /api/v1/admin/kb/documents/{doc_id}
  POST   /api/v1/admin/kb/documents/{doc_id}/reindex
  GET    /api/v1/admin/kb/documents/{doc_id}/chunks
  PUT    /api/v1/admin/kb/chunks/{chunk_id}
  DELETE /api/v1/admin/kb/chunks/{chunk_id}
  POST   /api/v1/admin/kb/crawl

  GET    /api/v1/admin/audit-logs

  GET    /api/v1/admin/users
  POST   /api/v1/admin/users
  DELETE /api/v1/admin/users/{user_id}
  POST   /api/v1/admin/users/change-password
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import io
import os
import re
import uuid
from typing import Any, Dict, List, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    Security,
    UploadFile,
    status,
)
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError
from sqlalchemy import case, func, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.admin.auth import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.admin.schemas import (
    AdminAuditLogItem,
    AdminAuditLogResponse,
    AdminChangePasswordRequest,
    AdminCreateUserRequest,
    AdminLoginRequest,
    AdminMeResponse,
    AdminRefreshRequest,
    AdminTokenResponse,
    AdminUserResponse,
    ChunkExclusionItem,
    ChunkExclusionListResponse,
    ChunkExclusionTargetItem,
    ChunkItem,
    ChunkListResponse,
    ChunkQuickCorrectRequest,
    ChunkQuickCorrectResponse,
    ChunkQuickExcludeRequest,
    ChunkUpdateRequest,
    ConversationDetailResponse,
    ConversationListItem,
    ConversationListResponse,
    ConversationMessageItem,
    CreateDocumentRequest,
    DocumentDetail,
    DocumentListItem,
    DocumentListResponse,
    ExclusionConfirmRequest,
    ExclusionCreateRequest,
    ExclusionReassignRequest,
    KBStatsResponse,
    MessageDirectCorrectRequest,
    MessageDirectCorrectResponse,
    MessageEvaluationCreateRequest,
    MessageEvaluationResponse,
    ReindexResponse,
)
from app.core.logging import logger
from app.db.models import (
    AdminAuditLogModel,
    AdminUserModel,
    ChunkCorrectionModel,
    ChunkExclusionModel,
    ChunkExclusionTargetModel,
    ConversationModel,
    DocumentChunkModel,
    DocumentModel,
    MessageEvaluationModel,
    MessageModel,
)
from app.exclusion.hashing import calculate_content_hash
from app.exclusion.service import (
    confirm_exclusion,
    create_exclusion,
    reassign_exclusion,
    retire_exclusion,
    verify_and_update_is_excluded,
)
from app.db.session import AsyncSessionLocal, get_db_session
from app.retrieval.embeddings import get_embedding_service


router = APIRouter(prefix="/admin", tags=["Admin Panel"])

_bearer = HTTPBearer(auto_error=False)


# ---------------------------------------------------------------------------
# Audit Logger Helper
# ---------------------------------------------------------------------------
async def _log_audit(
    db: AsyncSession,
    user: AdminUserModel,
    action: str,
    target_type: str,
    target_id: Optional[str] = None,
    details: Optional[dict] = None,
    ip_address: Optional[str] = None,
) -> None:
    """Record an administrative audit log event."""
    try:
        entry = AdminAuditLogModel(
            id=uuid.uuid4(),
            user_id=user.id,
            username=user.username,
            action=action,
            target_type=target_type,
            target_id=str(target_id) if target_id else None,
            details=details,
            ip_address=ip_address,
        )
        db.add(entry)
        await db.commit()
    except Exception as exc:
        logger.error(f"Failed to record audit log: {exc}", exc_info=True)


# ---------------------------------------------------------------------------
# JWT dependencies
# ---------------------------------------------------------------------------
async def _require_admin(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(_bearer),
    db: AsyncSession = Depends(get_db_session),
) -> AdminUserModel:
    """Validate JWT and return the active admin user."""
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    try:
        payload = decode_token(credentials.credentials, expected_type="access")
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")

    user_id_str = payload.get("sub")
    try:
        user_id = uuid.UUID(user_id_str)
    except (TypeError, ValueError):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token subject")

    result = await db.execute(select(AdminUserModel).where(AdminUserModel.id == user_id))
    user: Optional[AdminUserModel] = result.scalar_one_or_none()
    if user is None or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive")
    return user


def _require_admin_role(user: AdminUserModel = Depends(_require_admin)) -> AdminUserModel:
    """Enforce admin (read-write) role. Viewers cannot perform mutations."""
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin role required for write actions")
    return user


# ---------------------------------------------------------------------------
# Auth endpoints
# ---------------------------------------------------------------------------
@router.post("/auth/login", response_model=AdminTokenResponse)
async def admin_login(
    body: AdminLoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
) -> AdminTokenResponse:
    result = await db.execute(
        select(AdminUserModel).where(AdminUserModel.username == body.username)
    )
    user: Optional[AdminUserModel] = result.scalar_one_or_none()

    if user is None or not verify_password(body.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is disabled")

    user.last_login_at = func.now()
    await db.commit()

    client_ip = request.client.host if request.client else None
    await _log_audit(
        db,
        user,
        action="auth.login",
        target_type="auth",
        target_id=str(user.id),
        details={"username": user.username, "role": user.role},
        ip_address=client_ip,
    )

    logger.info(f"Admin login: {user.username}")
    return AdminTokenResponse(
        access_token=create_access_token(str(user.id), {"role": user.role}),
        refresh_token=create_refresh_token(str(user.id)),
    )


@router.post("/auth/refresh", response_model=AdminTokenResponse)
async def admin_refresh(
    body: AdminRefreshRequest,
    db: AsyncSession = Depends(get_db_session),
) -> AdminTokenResponse:
    try:
        payload = decode_token(body.refresh_token, expected_type="refresh")
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired refresh token")

    user_id = uuid.UUID(payload["sub"])
    result = await db.execute(select(AdminUserModel).where(AdminUserModel.id == user_id))
    user: Optional[AdminUserModel] = result.scalar_one_or_none()
    if user is None or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive")

    return AdminTokenResponse(
        access_token=create_access_token(str(user.id), {"role": user.role}),
        refresh_token=create_refresh_token(str(user.id)),
    )


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
async def admin_logout(_: AdminUserModel = Depends(_require_admin)):
    """Stateless logout – client discards local tokens."""
    return None


@router.get("/auth/me", response_model=AdminMeResponse)
async def admin_me(user: AdminUserModel = Depends(_require_admin)) -> AdminMeResponse:
    return AdminMeResponse(
        id=user.id,
        username=user.username,
        email=user.email,
        role=user.role,
        is_active=user.is_active,
        last_login_at=user.last_login_at,
        created_at=user.created_at,
    )


# ---------------------------------------------------------------------------
# Knowledge Base Stats & Categories
# ---------------------------------------------------------------------------
@router.get("/kb/stats", response_model=KBStatsResponse)
async def kb_stats(
    _: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
) -> KBStatsResponse:
    total_docs = (await db.execute(select(func.count()).select_from(DocumentModel))).scalar_one()
    total_chunks = (await db.execute(select(func.count()).select_from(DocumentChunkModel))).scalar_one()
    total_convs = (await db.execute(select(func.count()).select_from(ConversationModel))).scalar_one()
    total_msgs = (await db.execute(select(func.count()).select_from(MessageModel))).scalar_one()

    kb_rows = (await db.execute(
        select(
            DocumentModel.knowledge_base,
            func.count(DocumentModel.id).label("doc_count"),
        ).group_by(DocumentModel.knowledge_base)
    )).all()

    return KBStatsResponse(
        total_documents=total_docs,
        total_chunks=total_chunks,
        knowledge_bases=[{"name": r.knowledge_base, "documents": r.doc_count} for r in kb_rows],
        total_conversations=total_convs,
        total_messages=total_msgs,
    )


@router.get("/kb/categories", response_model=List[str])
async def list_categories(
    _: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
) -> List[str]:
    """Return distinct categories/knowledge bases available."""
    rows = (await db.execute(select(DocumentModel.knowledge_base).distinct())).scalars().all()
    defaults = ["Website Export", "Podcasts", "Company", "Services", "FAQ", "General"]
    all_cats = sorted(list(set(defaults + list(rows))))
    return all_cats


# ---------------------------------------------------------------------------
# Knowledge Base Documents (CRUD + Search + Ingestion)
# ---------------------------------------------------------------------------
@router.get("/kb/documents", response_model=DocumentListResponse)
async def list_documents(
    _: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
    knowledge_base: Optional[str] = Query(default=None),
    source_type: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> DocumentListResponse:
    q = select(DocumentModel)
    if knowledge_base:
        q = q.where(DocumentModel.knowledge_base == knowledge_base)
    if source_type:
        q = q.where(DocumentModel.source_type == source_type)
    if search:
        q = q.where(DocumentModel.name.ilike(f"%{search}%"))

    total = (await db.execute(select(func.count()).select_from(q.subquery()))).scalar_one()

    q = q.order_by(DocumentModel.updated_at.desc()).offset((page - 1) * page_size).limit(page_size)
    docs = (await db.execute(q)).scalars().all()

    items = []
    for doc in docs:
        chunk_count = (
            await db.execute(
                select(func.count()).where(DocumentChunkModel.document_id == doc.id)
            )
        ).scalar_one()
        items.append(
            DocumentListItem(
                id=doc.id,
                name=doc.name,
                knowledge_base=doc.knowledge_base,
                source_type=doc.source_type,
                scope_type=doc.scope_type,
                persona_id=doc.persona_id,
                version=doc.version,
                created_at=doc.created_at,
                updated_at=doc.updated_at,
                chunk_count=chunk_count,
            )
        )
    return DocumentListResponse(total=total, items=items)


@router.post("/kb/documents", response_model=DocumentDetail, status_code=status.HTTP_201_CREATED)
async def create_document(
    body: CreateDocumentRequest,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> DocumentDetail:
    """
    Manually create a knowledge base document in Markdown, save to knowledge_base/,
    and run the ingestion pipeline to chunk and embed into the vector database.
    """
    from ingestion.runner import IngestionPipeline

    safe_name = re.sub(r"[^\w\s\.-]", "", body.name).strip()
    if not safe_name.lower().endswith(".md"):
        safe_name += ".md"

    kb_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "knowledge_base"))
    os.makedirs(kb_dir, exist_ok=True)
    file_path = os.path.join(kb_dir, safe_name)

    # Write file content
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(body.content)

    logger.info(f"Admin '{user.username}' created knowledge file '{safe_name}'")

    # Run ingestion
    pipeline = IngestionPipeline(kb_dir=kb_dir)
    try:
        chunk_count = await pipeline.ingest_file(safe_name, force_reprocess=True)
    except Exception as exc:
        logger.error(f"Failed to ingest newly created file '{safe_name}': {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document saved to disk, but ingestion failed: {str(exc)}",
        )

    # Retrieve created record
    doc = (
        await db.execute(select(DocumentModel).where(DocumentModel.name == safe_name))
    ).scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=500, detail="Document was processed but record not found")

    await _log_audit(
        db,
        user,
        action="document.create",
        target_type="document",
        target_id=str(doc.id),
        details={"name": safe_name, "knowledge_base": body.knowledge_base, "chunks": chunk_count},
    )

    return DocumentDetail(
        id=doc.id,
        name=doc.name,
        knowledge_base=doc.knowledge_base,
        source_type=doc.source_type,
        scope_type=doc.scope_type,
        persona_id=doc.persona_id,
        version=doc.version,
        doc_metadata=doc.doc_metadata,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        chunk_count=chunk_count,
    )


@router.post("/kb/upload", response_model=DocumentDetail, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    knowledge_base: str = Form("General"),
    scope_type: str = Form("global"),
    persona_id: Optional[str] = Form(None),
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> DocumentDetail:
    """
    Secure file upload (.md, .txt, .pdf) for knowledge base ingestion.
    Validates file extension, extracts content, saves to knowledge_base/,
    and triggers automated chunking and vector embedding.
    """
    from ingestion.runner import IngestionPipeline

    orig_name = file.filename or "uploaded_file.txt"
    ext = os.path.splitext(orig_name)[1].lower()
    if ext not in (".md", ".txt", ".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format. Only .md, .txt, and .pdf files are supported.",
        )

    content_bytes = await file.read()
    if len(content_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="File size exceeds maximum 10MB limit")

    base_name = os.path.splitext(orig_name)[0]
    safe_base = re.sub(r"[^\w\s\.-]", "", base_name).strip() or "document"
    target_filename = f"{safe_base}.md"

    # Extract text content
    if ext in (".md", ".txt"):
        try:
            markdown_content = content_bytes.decode("utf-8")
        except UnicodeDecodeError:
            markdown_content = content_bytes.decode("latin-1", errors="replace")
    elif ext == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(content_bytes))
            pages_text = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    pages_text.append(f"## Page {i + 1}\n\n{text}")
            markdown_content = f"# {safe_base}\n\n" + "\n\n".join(pages_text)
        except Exception as pdf_exc:
            logger.error(f"Failed to extract PDF: {pdf_exc}")
            raise HTTPException(status_code=400, detail=f"Failed to parse PDF document: {pdf_exc}")

    kb_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "knowledge_base"))
    os.makedirs(kb_dir, exist_ok=True)
    file_path = os.path.join(kb_dir, target_filename)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(markdown_content)

    # Run ingestion
    pipeline = IngestionPipeline(kb_dir=kb_dir)
    try:
        chunk_count = await pipeline.ingest_file(target_filename, force_reprocess=True)
    except Exception as exc:
        logger.error(f"Upload ingestion failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"File uploaded, but ingestion failed: {exc}")

    doc = (
        await db.execute(select(DocumentModel).where(DocumentModel.name == target_filename))
    ).scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=500, detail="Document processed but record not found")

    await _log_audit(
        db,
        user,
        action="document.upload",
        target_type="document",
        target_id=str(doc.id),
        details={"name": target_filename, "original": orig_name, "chunks": chunk_count},
    )

    return DocumentDetail(
        id=doc.id,
        name=doc.name,
        knowledge_base=doc.knowledge_base,
        source_type=doc.source_type,
        scope_type=doc.scope_type,
        persona_id=doc.persona_id,
        version=doc.version,
        doc_metadata=doc.doc_metadata,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        chunk_count=chunk_count,
    )


@router.get("/kb/documents/{doc_id}", response_model=DocumentDetail)
async def get_document(
    doc_id: uuid.UUID,
    _: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
) -> DocumentDetail:
    doc = await _get_doc_or_404(db, doc_id)
    chunk_count = (
        await db.execute(select(func.count()).where(DocumentChunkModel.document_id == doc.id))
    ).scalar_one()
    return DocumentDetail(
        id=doc.id,
        name=doc.name,
        knowledge_base=doc.knowledge_base,
        source_type=doc.source_type,
        scope_type=doc.scope_type,
        persona_id=doc.persona_id,
        version=doc.version,
        doc_metadata=doc.doc_metadata,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        chunk_count=chunk_count,
    )


@router.post("/kb/documents/{doc_id}/reindex", response_model=ReindexResponse)
async def reindex_document(
    doc_id: uuid.UUID,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> ReindexResponse:
    """Re-chunks and generates fresh embeddings for the document in PostgreSQL."""
    from ingestion.runner import IngestionPipeline

    doc = await _get_doc_or_404(db, doc_id)
    kb_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "knowledge_base"))
    pipeline = IngestionPipeline(kb_dir=kb_dir)

    try:
        chunks_count = await pipeline.ingest_file(doc.name, force_reprocess=True)
    except Exception as exc:
        logger.error(f"Re-index failed for {doc.name}: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Re-index failed: {exc}")

    await _log_audit(
        db,
        user,
        action="document.reindex",
        target_type="document",
        target_id=str(doc.id),
        details={"name": doc.name, "chunks_reindexed": chunks_count},
    )

    return ReindexResponse(
        success=True,
        document_id=doc.id,
        chunks_reindexed=chunks_count,
        message=f"Successfully re-indexed {chunks_count} chunks.",
    )


@router.delete("/kb/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
async def delete_document(
    doc_id: uuid.UUID,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> None:
    doc = await _get_doc_or_404(db, doc_id)
    doc_name = doc.name
    await db.delete(doc)
    await db.commit()

    await _log_audit(
        db,
        user,
        action="document.delete",
        target_type="document",
        target_id=str(doc_id),
        details={"name": doc_name},
    )
    logger.info(f"Admin '{user.username}' deleted document {doc_id} ({doc_name})")


@router.get("/kb/documents/{doc_id}/chunks", response_model=ChunkListResponse)
async def list_chunks(
    doc_id: uuid.UUID,
    _: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
) -> ChunkListResponse:
    doc = await _get_doc_or_404(db, doc_id)

    total = (
        await db.execute(
            select(func.count()).where(DocumentChunkModel.document_id == doc_id)
        )
    ).scalar_one()

    chunks = (
        await db.execute(
            select(DocumentChunkModel)
            .where(DocumentChunkModel.document_id == doc_id)
            .order_by(DocumentChunkModel.chunk_index)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).scalars().all()

    return ChunkListResponse(
        document_id=doc_id,
        document_name=doc.name,
        total=total,
        items=[
            ChunkItem(
                id=c.id,
                chunk_index=c.chunk_index,
                content=c.content,
                heading_path=c.heading_path,
                section=c.section,
                subsection=c.subsection,
                content_type=c.content_type,
                token_count=c.token_count,
                is_excluded=c.is_excluded,
                created_at=c.created_at,
            )
            for c in chunks
        ],
    )


@router.put("/kb/chunks/{chunk_id}", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
async def update_chunk(
    chunk_id: uuid.UUID,
    body: ChunkUpdateRequest,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> None:
    """Update chunk text. Clears the embedding vector to prevent serving stale vectors."""
    chunk = await _get_chunk_or_404(db, chunk_id)
    chunk.content = body.content
    chunk.embedding = None
    await db.commit()

    await _log_audit(
        db,
        user,
        action="chunk.update",
        target_type="chunk",
        target_id=str(chunk_id),
        details={"document_id": str(chunk.document_id), "chunk_index": chunk.chunk_index},
    )
    logger.info(f"Admin '{user.username}' updated chunk {chunk_id}")


@router.delete("/kb/chunks/{chunk_id}", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
async def delete_chunk(
    chunk_id: uuid.UUID,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> None:
    chunk = await _get_chunk_or_404(db, chunk_id)
    doc_id = chunk.document_id
    await db.delete(chunk)
    await db.commit()

    await _log_audit(
        db,
        user,
        action="chunk.delete",
        target_type="chunk",
        target_id=str(chunk_id),
        details={"document_id": str(doc_id)},
    )
    logger.info(f"Admin '{user.username}' deleted chunk {chunk_id}")


@router.post("/kb/chunks/{chunk_id}/quick-correct", response_model=ChunkQuickCorrectResponse)
async def quick_correct_chunk(
    chunk_id: uuid.UUID,
    body: ChunkQuickCorrectRequest,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> ChunkQuickCorrectResponse:
    """
    In-place correction and re-embedding of a knowledge chunk.
    Recalculates tokens, generates fresh vector embedding, updates database,
    registers correction history in chunk_corrections, and optionally syncs the markdown file on disk.
    """
    chunk = await _get_chunk_or_404(db, chunk_id)
    doc = await _get_doc_or_404(db, chunk.document_id)

    old_content = chunk.content
    old_hash = calculate_content_hash(old_content)
    new_hash = calculate_content_hash(body.new_content)

    # 1. Recount tokens
    try:
        from app.core.token_counter import get_token_counter
        token_counter = get_token_counter()
        new_tokens = token_counter.count_tokens(body.new_content)
    except Exception:
        new_tokens = len(body.new_content.split())

    # 2. Generate new vector embedding
    embedding_service = get_embedding_service()
    try:
        new_embedding = await embedding_service.embed_text(body.new_content)
    except Exception as exc:
        logger.error(f"Failed to generate embedding for corrected chunk {chunk_id}: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate vector embedding: {str(exc)}"
        )

    # 3. Update database chunk record
    chunk.content = body.new_content
    chunk.token_count = new_tokens
    chunk.embedding = new_embedding
    chunk.is_excluded = False

    # 4. Record correction history
    existing_corr = (
        await db.execute(
            select(ChunkCorrectionModel).where(
                ChunkCorrectionModel.document_name == doc.name,
                ChunkCorrectionModel.content_hash == old_hash,
                ChunkCorrectionModel.status == "active",
            )
        )
    ).scalar_one_or_none()

    if existing_corr:
        existing_corr.corrected_content = body.new_content
        existing_corr.created_by = user.id
    else:
        correction = ChunkCorrectionModel(
            id=uuid.uuid4(),
            document_name=doc.name,
            heading_path=chunk.heading_path,
            content_hash=old_hash,
            corrected_content=body.new_content,
            status="active",
            created_by=user.id,
        )
        db.add(correction)
    await db.commit()

    # 5. Optional disk synchronization
    disk_file_synced = False
    if body.sync_disk_file:
        try:
            kb_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "knowledge_base"))
            file_path = os.path.join(kb_dir, doc.name)
            if os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8") as f:
                    file_text = f.read()

                if old_content in file_text:
                    file_text = file_text.replace(old_content, body.new_content, 1)
                    with open(file_path, "w", encoding="utf-8") as f:
                        f.write(file_text)
                    disk_file_synced = True
                else:
                    logger.warning(f"Could not locate exact chunk snippet in {file_path} for disk synchronization.")
        except Exception as exc:
            logger.error(f"Disk file synchronization warning for {doc.name}: {exc}")

    # 6. Audit log
    await _log_audit(
        db,
        user,
        action="chunk.quick_correct",
        target_type="chunk",
        target_id=str(chunk_id),
        details={
            "document_name": doc.name,
            "heading_path": chunk.heading_path,
            "old_hash": old_hash,
            "new_hash": new_hash,
            "old_tokens": chunk.token_count,
            "new_tokens": new_tokens,
            "disk_synced": disk_file_synced,
            "reason": body.reason,
        },
    )

    logger.info(f"Admin '{user.username}' quick-corrected and re-embedded chunk {chunk_id} in '{doc.name}'")

    return ChunkQuickCorrectResponse(
        success=True,
        chunk_id=chunk.id,
        document_name=doc.name,
        token_count=new_tokens,
        content_hash=new_hash,
        disk_file_synced=disk_file_synced,
        message="Chunk successfully updated and re-embedded into vector database. Chatbot retrieval updated.",
    )


# ---------------------------------------------------------------------------
# Background Crawl Jobs Registry
# ---------------------------------------------------------------------------
_crawl_jobs: Dict[str, dict] = {}
_latest_job_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Crawl trigger (runs via WebCrawlerService with background progress tracking)
# ---------------------------------------------------------------------------
@router.post("/kb/crawl", status_code=status.HTTP_200_OK)
async def admin_crawl(
    body: dict,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    """Trigger a web crawl via WebCrawlerService in background or synchronously."""
    global _latest_job_id
    from ingestion.crawler import CrawlConfig, WebCrawlerService, DEFAULT_SEED_URLS

    urls = body.get("urls")
    seed_urls = urls if (urls and len(urls) > 0) else list(DEFAULT_SEED_URLS)

    config = CrawlConfig(
        urls=seed_urls,
        max_depth=int(body.get("max_depth", 1)),
        max_pages=int(body.get("max_pages", 20)),
        target_filename=body.get("target_filename", "Website.md"),
        append_mode=bool(body.get("append_mode", True)),
        auto_ingest=bool(body.get("auto_ingest", True)),
        request_delay=float(body.get("request_delay", 0.3)),
    )

    # If a crawl job is currently actively running, return its info instead of overlapping
    if _latest_job_id and _latest_job_id in _crawl_jobs:
        existing = _crawl_jobs[_latest_job_id]
        if existing.get("status") == "running":
            return {
                "success": True,
                "job_id": _latest_job_id,
                "status": "running",
                "message": "A crawl job is already currently running.",
                "target_filename": existing.get("target_filename"),
                "max_pages": existing.get("max_pages"),
                "pages_scraped": existing.get("pages_scraped", 0),
                "pages_left_to_fetch": existing.get("pages_left_to_fetch", 0),
                "total_discovered": existing.get("total_discovered", 0),
            }

    job_id = f"crawl_{uuid.uuid4().hex[:8]}"
    _latest_job_id = job_id

    _crawl_jobs[job_id] = {
        "job_id": job_id,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
        "user": user.username,
        "target_filename": config.target_filename,
        "max_pages": config.max_pages,
        "pages_scraped": 0,
        "pages_failed": 0,
        "pages_left_to_fetch": config.max_pages,
        "queue_remaining": len(seed_urls),
        "total_discovered": len(seed_urls),
        "current_url": seed_urls[0] if seed_urls else None,
        "progress_pct": 0,
        "result": None,
        "error": None,
    }

    logger.info(f"Admin '{user.username}' initiated crawl job {job_id}: {len(seed_urls)} URLs, max_pages={config.max_pages}")

    def on_progress(p: dict):
        if job_id in _crawl_jobs:
            job = _crawl_jobs[job_id]
            job["pages_scraped"] = p.get("pages_scraped", 0)
            job["pages_failed"] = p.get("pages_failed", 0)
            job["pages_left_to_fetch"] = p.get("pages_left_to_fetch", 0)
            job["queue_remaining"] = p.get("queue_remaining", 0)
            job["total_discovered"] = p.get("total_discovered", 0)
            job["current_url"] = p.get("current_url")
            max_p = max(1, job["max_pages"])
            job["progress_pct"] = min(99, int((job["pages_scraped"] / max_p) * 100))

    async def _execute_crawl():
        try:
            report = await WebCrawlerService.run(config, progress_callback=on_progress)
            if job_id in _crawl_jobs:
                job = _crawl_jobs[job_id]
                job["status"] = "completed"
                job["completed_at"] = datetime.now(timezone.utc).isoformat()
                job["progress_pct"] = 100
                job["pages_scraped"] = report.pages_scraped
                job["pages_failed"] = report.pages_failed
                job["pages_left_to_fetch"] = max(0, report.max_pages - report.pages_scraped)
                job["queue_remaining"] = 0
                job["total_discovered"] = report.total_discovered
                job["result"] = {
                    "success": report.success,
                    "target_file": report.target_file,
                    "pages_scraped": report.pages_scraped,
                    "pages_failed": report.pages_failed,
                    "total_characters": report.total_characters,
                    "scraped_urls": report.scraped_urls,
                    "ingested": report.ingested,
                    "chunks_ingested": report.chunks_ingested,
                    "total_discovered": report.total_discovered,
                    "pages_remaining": report.pages_remaining,
                    "max_pages": report.max_pages,
                    "message": report.message,
                }
            try:
                async with AsyncSessionLocal() as audit_db:
                    await _log_audit(
                        audit_db,
                        user,
                        action="crawl.trigger",
                        target_type="crawl",
                        target_id=config.target_filename,
                        details={
                            "job_id": job_id,
                            "pages_scraped": report.pages_scraped,
                            "total_discovered": report.total_discovered,
                            "pages_remaining": report.pages_remaining,
                            "chunks_ingested": report.chunks_ingested,
                            "success": report.success,
                        },
                    )
            except Exception as audit_err:
                logger.warning(f"Failed to record audit log for crawl job {job_id}: {audit_err}")
        except Exception as exc:
            logger.error(f"Admin crawl execution error for job {job_id}: {exc}", exc_info=True)
            if job_id in _crawl_jobs:
                job = _crawl_jobs[job_id]
                job["status"] = "failed"
                job["completed_at"] = datetime.now(timezone.utc).isoformat()
                job["error"] = str(exc)

    if body.get("sync", False):
        await _execute_crawl()
        job = _crawl_jobs[job_id]
        if job["status"] == "failed":
            raise HTTPException(status_code=500, detail=f"Crawl execution failed: {job.get('error')}")
        return job["result"]

    asyncio.create_task(_execute_crawl())

    return {
        "success": True,
        "job_id": job_id,
        "status": "running",
        "message": f"Crawl job started for {len(seed_urls)} URLs (max {config.max_pages} pages).",
        "target_filename": config.target_filename,
        "max_pages": config.max_pages,
        "pages_left_to_fetch": config.max_pages,
        "total_discovered": len(seed_urls),
    }


@router.get("/kb/crawl/status")
async def get_crawl_status(
    job_id: Optional[str] = Query(default=None),
    user: AdminUserModel = Depends(_require_admin_role),
) -> dict:
    """Retrieve the progress or final report of a crawl job."""
    global _latest_job_id
    target_id = job_id or _latest_job_id
    if not target_id or target_id not in _crawl_jobs:
        return {
            "status": "idle",
            "message": "No active or recorded crawl job found.",
        }
    return _crawl_jobs[target_id]


# ---------------------------------------------------------------------------
# Audit Logs Listing
# ---------------------------------------------------------------------------
@router.get("/audit-logs", response_model=AdminAuditLogResponse)
async def list_audit_logs(
    action: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> AdminAuditLogResponse:
    """Retrieve audit events (Admin only)."""
    q = select(AdminAuditLogModel)
    if action:
        q = q.where(AdminAuditLogModel.action == action)

    total = (await db.execute(select(func.count()).select_from(q.subquery()))).scalar_one()

    q = q.order_by(AdminAuditLogModel.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
    logs = (await db.execute(q)).scalars().all()

    return AdminAuditLogResponse(
        total=total,
        items=[
            AdminAuditLogItem(
                id=log.id,
                user_id=log.user_id,
                username=log.username,
                action=log.action,
                target_type=log.target_type,
                target_id=log.target_id,
                details=log.details,
                ip_address=log.ip_address,
                created_at=log.created_at,
            )
            for log in logs
        ],
    )


# ---------------------------------------------------------------------------
# Admin User Management
# ---------------------------------------------------------------------------
@router.get("/users", response_model=List[AdminUserResponse])
async def list_admin_users(
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> List[AdminUserResponse]:
    rows = (await db.execute(select(AdminUserModel).order_by(AdminUserModel.created_at))).scalars().all()
    return [
        AdminUserResponse(
            id=u.id,
            username=u.username,
            email=u.email,
            role=u.role,
            is_active=u.is_active,
            created_at=u.created_at,
        )
        for u in rows
    ]


@router.post("/users", response_model=AdminUserResponse, status_code=status.HTTP_201_CREATED)
async def create_admin_user(
    body: AdminCreateUserRequest,
    acting_user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> AdminUserResponse:
    existing = (
        await db.execute(select(AdminUserModel).where(AdminUserModel.username == body.username))
    ).scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already exists")

    new_user = AdminUserModel(
        id=uuid.uuid4(),
        username=body.username,
        email=body.email,
        hashed_password=hash_password(body.password),
        role=body.role,
    )
    db.add(new_user)
    await db.commit()
    await db.refresh(new_user)

    await _log_audit(
        db,
        acting_user,
        action="user.create",
        target_type="user",
        target_id=str(new_user.id),
        details={"username": new_user.username, "role": new_user.role},
    )

    return AdminUserResponse(
        id=new_user.id,
        username=new_user.username,
        email=new_user.email,
        role=new_user.role,
        is_active=new_user.is_active,
        created_at=new_user.created_at,
    )


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
async def delete_admin_user(
    user_id: uuid.UUID,
    acting_user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> None:
    if user_id == acting_user.id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot delete your own account")
    target = (
        await db.execute(select(AdminUserModel).where(AdminUserModel.id == user_id))
    ).scalar_one_or_none()
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    target_username = target.username
    await db.delete(target)
    await db.commit()

    await _log_audit(
        db,
        acting_user,
        action="user.delete",
        target_type="user",
        target_id=str(user_id),
        details={"username": target_username},
    )


@router.post("/users/change-password", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
async def change_password(
    body: AdminChangePasswordRequest,
    user: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
) -> None:
    if not verify_password(body.current_password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Current password is incorrect")
    user.hashed_password = hash_password(body.new_password)
    await db.commit()

    await _log_audit(
        db,
        user,
        action="user.password_change",
        target_type="user",
        target_id=str(user.id),
    )


# ---------------------------------------------------------------------------
# Conversations & Sessions Management
# ---------------------------------------------------------------------------
@router.get("/conversations", response_model=ConversationListResponse)
async def list_conversations(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    search: Optional[str] = Query(default=None),
    contact_id: Optional[str] = Query(default=None),
    _: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
) -> ConversationListResponse:
    """Retrieve paginated list of chat conversations/sessions."""
    filters = []
    if contact_id:
        filters.append(ConversationModel.contact_id == contact_id.strip())
    if search:
        term = f"%{search.strip()}%"
        filters.append(
            or_(
                ConversationModel.session_id.ilike(term),
                ConversationModel.contact_id.ilike(term),
                ConversationModel.summary.ilike(term),
                ConversationModel.current_topic.ilike(term),
            )
        )

    count_stmt = select(func.count()).select_from(ConversationModel)
    if filters:
        count_stmt = count_stmt.where(*filters)
    total = (await db.execute(count_stmt)).scalar_one()

    stmt = select(ConversationModel)
    if filters:
        stmt = stmt.where(*filters)
    stmt = (
        stmt.order_by(ConversationModel.updated_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    convs = (await db.execute(stmt)).scalars().all()

    items: List[ConversationListItem] = []
    if convs:
        conv_ids = [c.id for c in convs]

        # 1. Aggregated message counts per conversation
        counts_q = (
            select(MessageModel.conversation_id, func.count(MessageModel.id))
            .where(MessageModel.conversation_id.in_(conv_ids))
            .group_by(MessageModel.conversation_id)
        )
        counts_map = dict((await db.execute(counts_q)).all())

        # 2. Latest message snippet per conversation
        subq = (
            select(
                MessageModel.conversation_id,
                MessageModel.content,
                func.row_number()
                .over(
                    partition_by=MessageModel.conversation_id,
                    order_by=(
                        MessageModel.created_at.desc(),
                        case((MessageModel.role == "assistant", 2), (MessageModel.role == "user", 1), else_=0).desc(),
                        MessageModel.id.desc(),
                    ),
                )
                .label("rn"),
            )
            .where(MessageModel.conversation_id.in_(conv_ids))
            .subquery()
        )
        latest_msgs_q = select(subq.c.conversation_id, subq.c.content).where(subq.c.rn == 1)
        latest_msgs_map = dict((await db.execute(latest_msgs_q)).all())

        for c in convs:
            snippet = latest_msgs_map.get(c.id)
            if snippet and len(snippet) > 130:
                snippet = snippet[:127] + "..."
            items.append(
                ConversationListItem(
                    id=c.id,
                    session_id=c.session_id,
                    contact_id=c.contact_id,
                    user_id=c.user_id,
                    summary=c.summary,
                    current_state=c.current_state,
                    current_topic=c.current_topic,
                    message_count=counts_map.get(c.id, 0),
                    latest_message=snippet,
                    created_at=c.created_at,
                    updated_at=c.updated_at,
                )
            )

    total_pages = max(1, (total + page_size - 1) // page_size)
    return ConversationListResponse(
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        items=items,
    )


@router.get("/conversations/{conv_id}", response_model=ConversationDetailResponse)
async def get_conversation(
    conv_id: uuid.UUID,
    _: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
) -> ConversationDetailResponse:
    """Retrieve full transcript and session metadata for a conversation."""
    conv = (
        await db.execute(
            select(ConversationModel)
            .options(
                selectinload(ConversationModel.messages).selectinload(MessageModel.evaluations)
            )
            .where(ConversationModel.id == conv_id)
        )
    ).scalar_one_or_none()

    if not conv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    messages = [
        ConversationMessageItem(
            id=m.id,
            role=m.role,
            content=m.content,
            msg_metadata=m.msg_metadata or {},
            created_at=m.created_at,
            evaluations=[
                MessageEvaluationResponse(
                    id=e.id,
                    conversation_id=e.conversation_id,
                    message_id=e.message_id,
                    admin_user_id=e.admin_user_id,
                    is_helpful=e.is_helpful,
                    reason=e.reason,
                    notes=e.notes,
                    metadata=e.eval_metadata or {},
                    created_at=e.created_at,
                    updated_at=e.updated_at,
                )
                for e in (m.evaluations or [])
            ],
        )
        for m in sorted(conv.messages, key=lambda x: x.created_at)
    ]

    return ConversationDetailResponse(
        id=conv.id,
        session_id=conv.session_id,
        contact_id=conv.contact_id,
        user_id=conv.user_id,
        summary=conv.summary,
        current_state=conv.current_state,
        current_topic=conv.current_topic,
        conv_metadata=conv.conv_metadata or {},
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=messages,
    )


@router.delete("/conversations/{conv_id}", status_code=status.HTTP_200_OK)
async def delete_conversation(
    conv_id: uuid.UUID,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    """Delete a conversation session and all its messages (Admin only)."""
    conv = (
        await db.execute(select(ConversationModel).where(ConversationModel.id == conv_id))
    ).scalar_one_or_none()

    if not conv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    session_id = conv.session_id
    await db.delete(conv)
    await db.commit()

    await _log_audit(
        db,
        user,
        action="conversation.delete",
        target_type="conversation",
        target_id=str(conv_id),
        details={"session_id": session_id},
    )

    return {"success": True, "message": f"Conversation session '{session_id}' deleted successfully."}


# ---------------------------------------------------------------------------
# Message Evaluations & Active Learning Feedback
# ---------------------------------------------------------------------------
@router.post("/messages/{message_id}/evaluation", response_model=MessageEvaluationResponse)
async def evaluate_message(
    message_id: uuid.UUID,
    body: MessageEvaluationCreateRequest,
    user: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
) -> MessageEvaluationResponse:
    """
    Submit administrator feedback (👍 / 👎) for an assistant message response.
    Upserts feedback record into message_evaluations and logs an audit trail.
    """
    msg = (
        await db.execute(select(MessageModel).where(MessageModel.id == message_id))
    ).scalar_one_or_none()
    if not msg:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Message not found")

    existing = (
        await db.execute(
            select(MessageEvaluationModel).where(
                MessageEvaluationModel.message_id == message_id,
                MessageEvaluationModel.admin_user_id == user.id,
            )
        )
    ).scalar_one_or_none()

    if existing:
        existing.is_helpful = body.is_helpful
        existing.reason = body.reason
        existing.notes = body.notes
        existing.eval_metadata = body.metadata or {}
        existing.updated_at = func.now()
        evaluation = existing
    else:
        evaluation = MessageEvaluationModel(
            id=uuid.uuid4(),
            conversation_id=body.conversation_id or msg.conversation_id,
            message_id=message_id,
            admin_user_id=user.id,
            is_helpful=body.is_helpful,
            reason=body.reason,
            notes=body.notes,
            eval_metadata=body.metadata or {},
        )
        db.add(evaluation)

    await db.commit()
    await db.refresh(evaluation)

    await _log_audit(
        db,
        user,
        action="message.evaluate",
        target_type="message",
        target_id=str(message_id),
        details={
            "is_helpful": body.is_helpful,
            "reason": body.reason,
            "conversation_id": str(msg.conversation_id),
        },
    )

    return MessageEvaluationResponse(
        id=evaluation.id,
        conversation_id=evaluation.conversation_id,
        message_id=evaluation.message_id,
        admin_user_id=evaluation.admin_user_id,
        is_helpful=evaluation.is_helpful,
        reason=evaluation.reason,
        notes=evaluation.notes,
        metadata=evaluation.eval_metadata or {},
        created_at=evaluation.created_at,
        updated_at=evaluation.updated_at,
    )


@router.get("/messages/{message_id}/evaluation", response_model=Optional[MessageEvaluationResponse])
async def get_message_evaluation(
    message_id: uuid.UUID,
    user: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
) -> Optional[MessageEvaluationResponse]:
    """Retrieve existing evaluation for a message submitted by the active user."""
    evaluation = (
        await db.execute(
            select(MessageEvaluationModel).where(
                MessageEvaluationModel.message_id == message_id,
                MessageEvaluationModel.admin_user_id == user.id,
            )
        )
    ).scalar_one_or_none()

    if not evaluation:
        return None

    return MessageEvaluationResponse(
        id=evaluation.id,
        conversation_id=evaluation.conversation_id,
        message_id=evaluation.message_id,
        admin_user_id=evaluation.admin_user_id,
        is_helpful=evaluation.is_helpful,
        reason=evaluation.reason,
        notes=evaluation.notes,
        metadata=evaluation.eval_metadata or {},
        created_at=evaluation.created_at,
        updated_at=evaluation.updated_at,
    )


def _resolve_primary_chunk_info(
    bot_content: str,
    corrected_answer: str,
    retrieved_chunks: list[dict],
) -> list[dict]:
    """Rank candidate chunks by hybrid relevance to bot response and corrected answer."""
    def get_terms(text: str) -> set[str]:
        words = re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", text.lower())
        stopwords = {
            "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
            "have", "has", "had", "can", "could", "would", "should", "will", "you", "your",
            "about", "what", "which", "when", "where", "who", "whom", "how", "all", "any",
        }
        return {w for w in words if w not in stopwords}

    target_terms = get_terms(bot_content) | get_terms(corrected_answer)

    def score_chunk(c: dict) -> float:
        chunk_text = c.get("content", "")
        chunk_terms = get_terms(chunk_text)
        overlap = len(target_terms & chunk_terms) / len(target_terms) if target_terms else 0.0
        sim = float(c.get("similarity_score") or 0.5)
        return (0.6 * overlap) + (0.4 * sim)

    return sorted(retrieved_chunks, key=score_chunk, reverse=True)


@router.post("/messages/{message_id}/direct-correct", response_model=MessageDirectCorrectResponse)
async def direct_correct_message(
    message_id: uuid.UUID,
    body: MessageDirectCorrectRequest,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> MessageDirectCorrectResponse:
    """
    Approach 1: One-Box Direct Answer Correction & In-Place Retraining.
    Auto-resolves the primary responsible knowledge chunk from message provenance,
    updates the chunk content in-place, regenerates vector embedding in PostgreSQL HNSW index,
    synchronizes disk markdown file, logs the evaluation, and records the audit trail.
    """
    msg = (
        await db.execute(select(MessageModel).where(MessageModel.id == message_id))
    ).scalar_one_or_none()
    if not msg:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Message not found")

    metadata = msg.msg_metadata or {}
    retrieved_chunks = metadata.get("retrieved_chunks", [])
    if not retrieved_chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This message has no retrieved knowledge chunks recorded in provenance metadata.",
        )

    # 1. Rank candidate chunks using hybrid lexical n-gram and vector similarity scoring
    ranked_chunks = _resolve_primary_chunk_info(
        bot_content=msg.content or "",
        corrected_answer=body.corrected_answer,
        retrieved_chunks=retrieved_chunks,
    )

    # 2. Locate the primary chunk in PostgreSQL document_chunks
    primary_chunk: Optional[DocumentChunkModel] = None
    for cand in ranked_chunks:
        cid_str = cand.get("chunk_id")
        if not cid_str:
            continue
        try:
            cand_uuid = uuid.UUID(str(cid_str))
        except (ValueError, TypeError):
            continue

        c_model = (
            await db.execute(select(DocumentChunkModel).where(DocumentChunkModel.id == cand_uuid))
        ).scalar_one_or_none()
        if c_model:
            primary_chunk = c_model
            break

    if not primary_chunk:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Could not find any of the retrieved chunks in the database (they may have been deleted).",
        )

    doc = await _get_doc_or_404(db, primary_chunk.document_id)
    old_content = primary_chunk.content
    old_hash = calculate_content_hash(old_content)
    new_hash = calculate_content_hash(body.corrected_answer)

    # 3. Recount tokens
    try:
        from app.core.token_counter import get_token_counter
        token_counter = get_token_counter()
        new_tokens = token_counter.count_tokens(body.corrected_answer)
    except Exception:
        new_tokens = len(body.corrected_answer.split())

    # 4. Generate fresh 1536-dimensional vector embedding
    embedding_service = get_embedding_service()
    try:
        new_embedding = await embedding_service.embed_text(body.corrected_answer)
    except Exception as exc:
        logger.error(f"Failed to generate embedding for corrected answer: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate vector embedding: {str(exc)}",
        )

    # 5. In-Place Update in document_chunks (Zero-Conflict Guarantee: exact same row ID)
    primary_chunk.content = body.corrected_answer
    primary_chunk.token_count = new_tokens
    primary_chunk.embedding = new_embedding
    primary_chunk.is_excluded = False

    # 6. Upsert ChunkCorrectionModel
    existing_corr = (
        await db.execute(
            select(ChunkCorrectionModel).where(
                ChunkCorrectionModel.document_name == doc.name,
                ChunkCorrectionModel.content_hash == old_hash,
                ChunkCorrectionModel.status == "active",
            )
        )
    ).scalar_one_or_none()

    if existing_corr:
        existing_corr.corrected_content = body.corrected_answer
        existing_corr.created_by = user.id
    else:
        correction = ChunkCorrectionModel(
            id=uuid.uuid4(),
            document_name=doc.name,
            heading_path=primary_chunk.heading_path,
            content_hash=old_hash,
            corrected_content=body.corrected_answer,
            status="active",
            created_by=user.id,
        )
        db.add(correction)

    # 7. Upsert MessageEvaluationModel (negative feedback recording the correction)
    eval_record = (
        await db.execute(
            select(MessageEvaluationModel).where(
                MessageEvaluationModel.message_id == message_id,
                MessageEvaluationModel.admin_user_id == user.id,
            )
        )
    ).scalar_one_or_none()

    eval_metadata = {
        "direct_corrected": True,
        "primary_chunk_id": str(primary_chunk.id),
        "document_name": doc.name,
        "heading_path": primary_chunk.heading_path,
    }

    if eval_record:
        eval_record.is_helpful = False
        eval_record.reason = body.issue_category or "direct_correction"
        eval_record.notes = body.notes or f"Corrected primary chunk in {doc.name}"
        eval_record.eval_metadata = eval_metadata
        eval_record.updated_at = func.now()
    else:
        eval_record = MessageEvaluationModel(
            id=uuid.uuid4(),
            conversation_id=body.conversation_id or msg.conversation_id,
            message_id=message_id,
            admin_user_id=user.id,
            is_helpful=False,
            reason=body.issue_category or "direct_correction",
            notes=body.notes or f"Corrected primary chunk in {doc.name}",
            eval_metadata=eval_metadata,
        )
        db.add(eval_record)

    await db.commit()

    # 8. Synchronize source Markdown file on disk
    disk_file_synced = False
    if body.sync_disk_file:
        try:
            kb_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "knowledge_base"))
            file_path = os.path.join(kb_dir, doc.name)
            if os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8") as f:
                    file_text = f.read()

                if old_content in file_text:
                    file_text = file_text.replace(old_content, body.corrected_answer, 1)
                    with open(file_path, "w", encoding="utf-8") as f:
                        f.write(file_text)
                    disk_file_synced = True
                else:
                    logger.warning(f"Could not locate exact chunk snippet in {file_path} for disk synchronization.")
        except Exception as exc:
            logger.error(f"Disk file synchronization warning for {doc.name}: {exc}")

    # 9. Audit Logging
    await _log_audit(
        db,
        user,
        action="message.direct_correct",
        target_type="message",
        target_id=str(message_id),
        details={
            "chunk_id": str(primary_chunk.id),
            "document_name": doc.name,
            "heading_path": primary_chunk.heading_path,
            "token_count": new_tokens,
            "disk_file_synced": disk_file_synced,
        },
    )

    return MessageDirectCorrectResponse(
        success=True,
        message_id=message_id,
        chunk_id=primary_chunk.id,
        document_name=doc.name,
        heading_path=primary_chunk.heading_path,
        token_count=new_tokens,
        content_hash=new_hash,
        disk_file_synced=disk_file_synced,
        message=f"Primary chunk in '{doc.name}' updated and retrained in-place. Vector index refreshed.",
    )



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
async def _get_doc_or_404(db: AsyncSession, doc_id: uuid.UUID) -> DocumentModel:
    doc = (
        await db.execute(select(DocumentModel).where(DocumentModel.id == doc_id))
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return doc


async def _get_chunk_or_404(db: AsyncSession, chunk_id: uuid.UUID) -> DocumentChunkModel:
    chunk = (
        await db.execute(select(DocumentChunkModel).where(DocumentChunkModel.id == chunk_id))
    ).scalar_one_or_none()
    if chunk is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chunk not found")
    return chunk


async def _get_exclusion_or_404(db: AsyncSession, exclusion_id: uuid.UUID) -> ChunkExclusionModel:
    stmt = (
        select(ChunkExclusionModel)
        .where(ChunkExclusionModel.id == exclusion_id)
        .options(selectinload(ChunkExclusionModel.exclusion_targets))
    )
    res = await db.execute(stmt)
    exclusion = res.scalar_one_or_none()
    if exclusion is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Exclusion not found")
    return exclusion


def _exclusion_to_item(e: ChunkExclusionModel) -> ChunkExclusionItem:
    targets = [
        ChunkExclusionTargetItem(
            id=t.id,
            exclusion_id=t.exclusion_id,
            chunk_id=t.chunk_id,
            chunk_content_hash=t.chunk_content_hash,
            target_role=t.target_role,
            created_at=t.created_at,
        )
        for t in (e.exclusion_targets or [])
    ]
    return ChunkExclusionItem(
        id=e.id,
        document_name=e.document_name,
        heading_path=e.heading_path,
        content_hash=e.content_hash,
        confirmed_content_hash=e.confirmed_content_hash,
        section_baseline_hash=e.section_baseline_hash,
        current_content_hash=e.current_content_hash,
        current_chunk_id=e.current_chunk_id,
        status=e.status,
        active=e.active,
        reason=e.reason,
        created_by=e.created_by,
        reviewed_by=e.reviewed_by,
        last_reviewed_at=e.last_reviewed_at,
        created_at=e.created_at,
        updated_at=e.updated_at,
        targets=targets,
    )


# ---------------------------------------------------------------------------
# Knowledge Base Chunk Exclusion Lifecycle Endpoints
# ---------------------------------------------------------------------------
@router.post("/kb/exclusions", response_model=ChunkExclusionItem, status_code=status.HTTP_201_CREATED)
async def admin_create_exclusion(
    body: ExclusionCreateRequest,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> ChunkExclusionItem:
    """Create an owner exclusion for a specific chunk, establishing targets and setting baseline."""
    exclusion = await create_exclusion(
        session=db,
        document_name=body.document_name,
        chunk_id=body.chunk_id,
        reason=body.reason,
        created_by=user.id,
    )
    await db.commit()

    await _log_audit(
        db,
        user,
        action="exclusion.create",
        target_type="exclusion",
        target_id=str(exclusion.id),
        details={"document_name": body.document_name, "chunk_id": str(body.chunk_id), "reason": body.reason},
    )

    exclusion = await _get_exclusion_or_404(db, exclusion.id)
    return _exclusion_to_item(exclusion)


@router.get("/kb/exclusions", response_model=ChunkExclusionListResponse)
async def admin_list_exclusions(
    status: Optional[str] = Query(default=None),
    document_name: Optional[str] = Query(default=None),
    active: Optional[bool] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
    _: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
) -> ChunkExclusionListResponse:
    """List exclusions with optional status, document, or active filters."""
    query = select(ChunkExclusionModel).options(selectinload(ChunkExclusionModel.exclusion_targets))
    count_query = select(func.count(ChunkExclusionModel.id))

    if status:
        query = query.where(ChunkExclusionModel.status == status)
        count_query = count_query.where(ChunkExclusionModel.status == status)
    if document_name:
        query = query.where(ChunkExclusionModel.document_name == document_name)
        count_query = count_query.where(ChunkExclusionModel.document_name == document_name)
    if active is not None:
        query = query.where(ChunkExclusionModel.active == active)
        count_query = count_query.where(ChunkExclusionModel.active == active)

    total = (await db.execute(count_query)).scalar_one()
    exclusions = (
        await db.execute(
            query.order_by(ChunkExclusionModel.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).scalars().all()

    return ChunkExclusionListResponse(
        total=total,
        items=[_exclusion_to_item(e) for e in exclusions],
    )


@router.get("/kb/exclusions/{exclusion_id}", response_model=ChunkExclusionItem)
async def admin_get_exclusion(
    exclusion_id: uuid.UUID,
    _: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
) -> ChunkExclusionItem:
    """Get full details of an exclusion and its target links."""
    exclusion = await _get_exclusion_or_404(db, exclusion_id)
    return _exclusion_to_item(exclusion)


@router.post("/kb/exclusions/{exclusion_id}/confirm", response_model=ChunkExclusionItem)
async def admin_confirm_exclusion(
    exclusion_id: uuid.UUID,
    body: Optional[ExclusionConfirmRequest] = None,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> ChunkExclusionItem:
    """Confirm an exclusion after owner review (full or partial confirmation)."""
    confirmed_ids = body.confirmed_chunk_ids if body else None
    released_ids = body.released_chunk_ids if body else None

    exclusion = await confirm_exclusion(
        session=db,
        exclusion_id=exclusion_id,
        confirmed_chunk_ids=confirmed_ids,
        released_chunk_ids=released_ids,
        reviewed_by=user.id,
    )
    await db.commit()

    await _log_audit(
        db,
        user,
        action="exclusion.confirm",
        target_type="exclusion",
        target_id=str(exclusion.id),
        details={
            "confirmed_count": len(confirmed_ids) if confirmed_ids else "all",
            "released_count": len(released_ids) if released_ids else 0,
        },
    )

    exclusion = await _get_exclusion_or_404(db, exclusion.id)
    return _exclusion_to_item(exclusion)


@router.post("/kb/exclusions/{exclusion_id}/retire", response_model=ChunkExclusionItem)
async def admin_retire_exclusion(
    exclusion_id: uuid.UUID,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> ChunkExclusionItem:
    """Retire/resolve an exclusion, deactivating it and clearing chunk exclusion if not shared."""
    exclusion = await retire_exclusion(
        session=db,
        exclusion_id=exclusion_id,
        reviewed_by=user.id,
    )
    await db.commit()

    await _log_audit(
        db,
        user,
        action="exclusion.retire",
        target_type="exclusion",
        target_id=str(exclusion.id),
        details={"status": "resolved"},
    )

    exclusion = await _get_exclusion_or_404(db, exclusion.id)
    return _exclusion_to_item(exclusion)


@router.post("/kb/exclusions/{exclusion_id}/reassign", response_model=ChunkExclusionItem)
async def admin_reassign_exclusion(
    exclusion_id: uuid.UUID,
    body: ExclusionReassignRequest,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> ChunkExclusionItem:
    """Reassign an exclusion to a new chunk target."""
    exclusion = await reassign_exclusion(
        session=db,
        exclusion_id=exclusion_id,
        new_chunk_id=body.new_chunk_id,
        reviewed_by=user.id,
    )
    await db.commit()

    await _log_audit(
        db,
        user,
        action="exclusion.reassign",
        target_type="exclusion",
        target_id=str(exclusion.id),
        details={"new_chunk_id": str(body.new_chunk_id)},
    )

    exclusion = await _get_exclusion_or_404(db, exclusion.id)
    return _exclusion_to_item(exclusion)


@router.get("/kb/chunks/orphaned-exclusions", response_model=ChunkExclusionListResponse)
async def admin_list_orphaned_exclusions(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
    _: AdminUserModel = Depends(_require_admin),
    db: AsyncSession = Depends(get_db_session),
) -> ChunkExclusionListResponse:
    """List all orphaned exclusions requiring owner review."""
    count_query = select(func.count(ChunkExclusionModel.id)).where(ChunkExclusionModel.status == "orphaned")
    total = (await db.execute(count_query)).scalar_one()

    query = (
        select(ChunkExclusionModel)
        .options(selectinload(ChunkExclusionModel.exclusion_targets))
        .where(ChunkExclusionModel.status == "orphaned")
        .order_by(ChunkExclusionModel.updated_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    exclusions = (await db.execute(query)).scalars().all()

    return ChunkExclusionListResponse(
        total=total,
        items=[_exclusion_to_item(e) for e in exclusions],
    )


@router.post("/kb/chunks/{exclusion_id}/clear-orphaned-exclusion", response_model=ChunkExclusionItem)
async def admin_clear_orphaned_exclusion(
    exclusion_id: uuid.UUID,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> ChunkExclusionItem:
    """Acknowledge and resolve an orphaned exclusion record."""
    exclusion = await retire_exclusion(
        session=db,
        exclusion_id=exclusion_id,
        reviewed_by=user.id,
    )
    await db.commit()

    await _log_audit(
        db,
        user,
        action="exclusion.clear_orphan",
        target_type="exclusion",
        target_id=str(exclusion.id),
        details={"status": "resolved"},
    )

    exclusion = await _get_exclusion_or_404(db, exclusion.id)
    return _exclusion_to_item(exclusion)


@router.post("/kb/chunks/{chunk_id}/quick-exclude", response_model=ChunkExclusionItem)
async def quick_exclude_chunk(
    chunk_id: uuid.UUID,
    body: ChunkQuickExcludeRequest,
    user: AdminUserModel = Depends(_require_admin_role),
    db: AsyncSession = Depends(get_db_session),
) -> ChunkExclusionItem:
    """Quickly exclude a chunk from all future prompt retrieval."""
    chunk = await _get_chunk_or_404(db, chunk_id)
    doc = await _get_doc_or_404(db, chunk.document_id)

    # Check if active exclusion already exists for this chunk/content
    chunk_hash = calculate_content_hash(chunk.content)
    existing = (
        await db.execute(
            select(ChunkExclusionModel)
            .options(selectinload(ChunkExclusionModel.exclusion_targets))
            .where(
                ChunkExclusionModel.document_name == doc.name,
                ChunkExclusionModel.active.is_(True),
                ChunkExclusionModel.content_hash == chunk_hash,
            )
        )
    ).scalar_one_or_none()

    if existing:
        chunk.is_excluded = True
        if body.reason:
            existing.reason = body.reason
        await db.commit()
        return _exclusion_to_item(existing)

    exclusion = await create_exclusion(
        session=db,
        document_name=doc.name,
        chunk_id=chunk.id,
        reason=body.reason or "Quick excluded via transcript feedback",
        created_by=user.id,
    )
    await db.commit()

    await _log_audit(
        db,
        user,
        action="chunk.quick_exclude",
        target_type="chunk",
        target_id=str(chunk.id),
        details={"document_name": doc.name, "reason": body.reason},
    )

    exclusion = await _get_exclusion_or_404(db, exclusion.id)
    return _exclusion_to_item(exclusion)


