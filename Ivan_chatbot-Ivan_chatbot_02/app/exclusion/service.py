"""Service layer for chunk exclusion lifecycle operations.

Handles creation, confirmation, partial release, retirement, reassignment,
and authoritative shared-exclusion protection.
"""

import uuid
from typing import List, Optional, Sequence, Set
from datetime import datetime, timezone
from sqlalchemy import select, func, text, update, delete
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import HTTPException, status

from app.core.logging import logger
from app.db.models import (
    ChunkExclusionModel,
    ChunkExclusionTargetModel,
    DocumentChunkModel,
    DocumentModel,
)
from app.exclusion.hashing import (
    calculate_content_hash,
    compute_composite_hash,
    compute_composite_hash_from_hashes,
)


async def verify_and_update_is_excluded(session: AsyncSession, chunk_id: uuid.UUID) -> bool:
    """Enforces Invariant I-SHARED-EXCLUSION-AUTHORITATIVE.

    Checks if any active or stale exclusion targets chunk_id with role in ('confirmed', 'quarantine').
    If count > 0, ensures is_excluded = True.
    If count == 0, sets is_excluded = False.
    Must be called while holding a Level 3 FOR UPDATE lock on document_chunks.
    Returns the final is_excluded state.
    """
    stmt = (
        select(func.count())
        .select_from(ChunkExclusionTargetModel)
        .join(ChunkExclusionModel, ChunkExclusionModel.id == ChunkExclusionTargetModel.exclusion_id)
        .where(
            ChunkExclusionTargetModel.chunk_id == chunk_id,
            ChunkExclusionModel.active == True,
            ChunkExclusionTargetModel.target_role.in_(["confirmed", "quarantine"]),
        )
    )
    count = await session.scalar(stmt)
    should_exclude = (count or 0) > 0

    chunk_stmt = (
        select(DocumentChunkModel)
        .where(DocumentChunkModel.id == chunk_id)
        .with_for_update()
    )
    res = await session.execute(chunk_stmt)
    chunk = res.scalar_one_or_none()
    if chunk:
        chunk.is_excluded = should_exclude
        await session.flush()
    return should_exclude


async def create_exclusion(
    session: AsyncSession,
    document_name: str,
    chunk_id: uuid.UUID,
    reason: Optional[str] = None,
    created_by: Optional[uuid.UUID] = None,
) -> ChunkExclusionModel:
    """Creates an exclusion for a chunk, sets baseline, and marks chunk excluded."""
    # 1. Lock document (Level 1)
    doc_res = await session.execute(
        select(DocumentModel).where(DocumentModel.name == document_name).with_for_update()
    )
    doc = doc_res.scalar_one_or_none()
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_name}' not found",
        )

    # 2. Lock chunk (Level 3)
    chunk_res = await session.execute(
        select(DocumentChunkModel).where(DocumentChunkModel.id == chunk_id).with_for_update()
    )
    chunk = chunk_res.scalar_one_or_none()
    if not chunk or chunk.document_id != doc.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chunk '{chunk_id}' not found in document '{document_name}'",
        )

    content_hash = calculate_content_hash(chunk.content)

    # 3. Find all chunks in the same heading to compute section_baseline_hash
    heading_chunks_res = await session.execute(
        select(DocumentChunkModel)
        .where(
            DocumentChunkModel.document_id == doc.id,
            DocumentChunkModel.heading_path.is_not_distinct_from(chunk.heading_path),
        )
        .order_by(DocumentChunkModel.chunk_index.asc())
    )
    heading_chunks = heading_chunks_res.scalars().all()
    section_baseline_hash = (
        compute_composite_hash(heading_chunks) if heading_chunks else content_hash
    )

    # 4. Create ChunkExclusionModel (Level 2)
    exclusion = ChunkExclusionModel(
        document_name=document_name,
        heading_path=chunk.heading_path,
        content_hash=content_hash,
        status="active",
        active=True,
        confirmed_content_hash=content_hash,
        section_baseline_hash=section_baseline_hash,
        current_content_hash=section_baseline_hash,
        current_chunk_id=chunk.id,
        reason=reason,
        created_by=created_by,
        reviewed_by=created_by,
        last_reviewed_at=func.now(),
    )
    session.add(exclusion)
    await session.flush()

    # 5. Create target junction row (Level 4)
    target = ChunkExclusionTargetModel(
        exclusion_id=exclusion.id,
        chunk_id=chunk.id,
        chunk_content_hash=content_hash,
        target_role="confirmed",
    )
    session.add(target)

    # 6. Mark chunk is_excluded = True
    chunk.is_excluded = True
    await session.flush()

    return exclusion


async def confirm_exclusion(
    session: AsyncSession,
    exclusion_id: uuid.UUID,
    confirmed_chunk_ids: Optional[List[uuid.UUID]] = None,
    released_chunk_ids: Optional[List[uuid.UUID]] = None,
    reviewed_by: Optional[uuid.UUID] = None,
) -> ChunkExclusionModel:
    """Confirms an exclusion, applying full or partial confirmation rules."""
    # Lock exclusion (Level 2)
    ex_res = await session.execute(
        select(ChunkExclusionModel)
        .where(ChunkExclusionModel.id == exclusion_id)
        .options(selectinload(ChunkExclusionModel.exclusion_targets))
        .with_for_update()
    )
    exclusion = ex_res.scalar_one_or_none()
    if not exclusion:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Exclusion '{exclusion_id}' not found",
        )

    # Lock parent document (Level 1)
    doc_res = await session.execute(
        select(DocumentModel).where(DocumentModel.name == exclusion.document_name).with_for_update()
    )
    doc = doc_res.scalar_one_or_none()

    # Get all linked chunk IDs to lock them (Level 3)
    linked_chunk_ids = [t.chunk_id for t in exclusion.exclusion_targets if t.chunk_id is not None]
    if linked_chunk_ids:
        await session.execute(
            select(DocumentChunkModel)
            .where(DocumentChunkModel.id.in_(linked_chunk_ids))
            .with_for_update()
        )

    if confirmed_chunk_ids is None and released_chunk_ids is None:
        # Full confirmation: All targets become confirmed
        for t in exclusion.exclusion_targets:
            t.target_role = "confirmed"
            if t.chunk_id:
                chunk_obj = await session.get(DocumentChunkModel, t.chunk_id)
                if chunk_obj:
                    chunk_obj.is_excluded = True

        confirmed_targets = [t for t in exclusion.exclusion_targets if t.target_role == "confirmed"]
        ordered_hashes = [t.chunk_content_hash for t in confirmed_targets]
        exclusion.confirmed_content_hash = (
            compute_composite_hash_from_hashes(ordered_hashes) if ordered_hashes else exclusion.content_hash
        )
    else:
        # Partial confirmation: Update target roles
        conf_set = set(confirmed_chunk_ids or [])
        rel_set = set(released_chunk_ids or [])

        confirmed_hashes: List[str] = []
        for t in exclusion.exclusion_targets:
            if t.chunk_id in conf_set:
                t.target_role = "confirmed"
                confirmed_hashes.append(t.chunk_content_hash)
                chunk_obj = await session.get(DocumentChunkModel, t.chunk_id)
                if chunk_obj:
                    chunk_obj.is_excluded = True
            elif t.chunk_id in rel_set:
                t.target_role = "released"
                # Check shared exclusion before setting False!
                await verify_and_update_is_excluded(session, t.chunk_id)

        exclusion.confirmed_content_hash = (
            compute_composite_hash_from_hashes(confirmed_hashes) if confirmed_hashes else exclusion.content_hash
        )

    # Re-calculate section baseline hash over current section if doc exists
    if doc and exclusion.heading_path:
        sec_res = await session.execute(
            select(DocumentChunkModel)
            .where(
                DocumentChunkModel.document_id == doc.id,
                DocumentChunkModel.heading_path.is_not_distinct_from(exclusion.heading_path),
            )
            .order_by(DocumentChunkModel.chunk_index.asc())
        )
        sec_chunks = sec_res.scalars().all()
        if sec_chunks:
            new_baseline = compute_composite_hash(sec_chunks)
            exclusion.section_baseline_hash = new_baseline
            exclusion.current_content_hash = new_baseline

    exclusion.status = "active"
    exclusion.active = True
    exclusion.last_reviewed_at = func.now()
    exclusion.reviewed_by = reviewed_by
    exclusion.reason = f"Confirmed by owner review on {datetime.now(timezone.utc).isoformat()}"
    await session.flush()

    return exclusion


async def retire_exclusion(
    session: AsyncSession,
    exclusion_id: uuid.UUID,
    reviewed_by: Optional[uuid.UUID] = None,
) -> ChunkExclusionModel:
    """Retires an exclusion and clears chunk is_excluded only if I-SHARED-EXCLUSION allows."""
    ex_res = await session.execute(
        select(ChunkExclusionModel)
        .where(ChunkExclusionModel.id == exclusion_id)
        .options(selectinload(ChunkExclusionModel.exclusion_targets))
        .with_for_update()
    )
    exclusion = ex_res.scalar_one_or_none()
    if not exclusion:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Exclusion '{exclusion_id}' not found",
        )

    # 1. Update exclusion to resolved / active = False first
    exclusion.status = "resolved"
    exclusion.active = False
    exclusion.last_reviewed_at = func.now()
    exclusion.reviewed_by = reviewed_by
    exclusion.reason = f"Retired by owner on {datetime.now(timezone.utc).isoformat()}"
    await session.flush()

    # 2. For each previously targeted chunk, evaluate I-SHARED-EXCLUSION-AUTHORITATIVE
    chunk_ids = [t.chunk_id for t in exclusion.exclusion_targets if t.chunk_id is not None]
    for cid in chunk_ids:
        await verify_and_update_is_excluded(session, cid)

    await session.flush()
    return exclusion


async def reassign_exclusion(
    session: AsyncSession,
    exclusion_id: uuid.UUID,
    new_chunk_id: uuid.UUID,
    reviewed_by: Optional[uuid.UUID] = None,
) -> ChunkExclusionModel:
    """Reassigns an exclusion to a new target chunk, locking documents in canonical UUID order."""
    # Find new chunk and doc
    new_chunk_res = await session.execute(
        select(DocumentChunkModel).where(DocumentChunkModel.id == new_chunk_id).with_for_update()
    )
    new_chunk = new_chunk_res.scalar_one_or_none()
    if not new_chunk:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Target chunk '{new_chunk_id}' not found",
        )

    new_doc_res = await session.execute(
        select(DocumentModel).where(DocumentModel.id == new_chunk.document_id)
    )
    new_doc = new_doc_res.scalar_one()

    # Load exclusion
    ex_res = await session.execute(
        select(ChunkExclusionModel)
        .where(ChunkExclusionModel.id == exclusion_id)
        .options(selectinload(ChunkExclusionModel.exclusion_targets))
        .with_for_update()
    )
    exclusion = ex_res.scalar_one_or_none()
    if not exclusion:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Exclusion '{exclusion_id}' not found",
        )

    # Lock documents in canonical UUID order
    doc_res = await session.execute(
        select(DocumentModel).where(DocumentModel.name == exclusion.document_name)
    )
    old_doc = doc_res.scalar_one_or_none()
    doc_ids = sorted({d.id for d in [old_doc, new_doc] if d is not None})
    if doc_ids:
        await session.execute(
            select(DocumentModel).where(DocumentModel.id.in_(doc_ids)).order_by(DocumentModel.id.asc()).with_for_update()
        )

    # 1. Unlink and check old targets
    old_cids = [t.chunk_id for t in exclusion.exclusion_targets if t.chunk_id is not None and t.chunk_id != new_chunk_id]
    await session.execute(
        delete(ChunkExclusionTargetModel).where(ChunkExclusionTargetModel.exclusion_id == exclusion.id)
    )
    await session.flush()

    for old_cid in old_cids:
        await verify_and_update_is_excluded(session, old_cid)

    # 2. Add new target link
    new_hash = calculate_content_hash(new_chunk.content)
    target = ChunkExclusionTargetModel(
        exclusion_id=exclusion.id,
        chunk_id=new_chunk.id,
        chunk_content_hash=new_hash,
        target_role="confirmed",
    )
    session.add(target)
    new_chunk.is_excluded = True

    # 3. Compute new section baseline
    sec_res = await session.execute(
        select(DocumentChunkModel)
        .where(
            DocumentChunkModel.document_id == new_doc.id,
            DocumentChunkModel.heading_path.is_not_distinct_from(new_chunk.heading_path),
        )
        .order_by(DocumentChunkModel.chunk_index.asc())
    )
    sec_chunks = sec_res.scalars().all()
    new_baseline = compute_composite_hash(sec_chunks) if sec_chunks else new_hash

    exclusion.document_name = new_doc.name
    exclusion.heading_path = new_chunk.heading_path
    exclusion.confirmed_content_hash = new_hash
    exclusion.section_baseline_hash = new_baseline
    exclusion.current_content_hash = new_baseline
    exclusion.current_chunk_id = new_chunk.id
    exclusion.status = "active"
    exclusion.active = True
    exclusion.last_reviewed_at = func.now()
    exclusion.reviewed_by = reviewed_by
    exclusion.reason = f"Reassigned by owner to chunk {new_chunk_id} on {datetime.now(timezone.utc).isoformat()}"

    await session.flush()
    return exclusion
