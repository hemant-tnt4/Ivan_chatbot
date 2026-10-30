"""Deterministic reconciliation engine for chunk exclusions during re-indexing.

Implements the Decision Table (S-1 through S-11) preserving owner exclusion scopes,
handling unknown baselines, maintaining released targets, and quarantining ambiguous content.
"""

import uuid
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set
from datetime import datetime
from sqlalchemy import select, delete
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import logger
from app.db.models import (
    ChunkExclusionModel,
    ChunkExclusionTargetModel,
    DocumentChunkModel,
)
from app.exclusion.hashing import (
    calculate_content_hash,
    compute_composite_hash,
)
from app.exclusion.service import verify_and_update_is_excluded


async def reconcile_document_exclusions(
    session: AsyncSession,
    document_id: uuid.UUID,
    document_name: str,
    new_chunks: Sequence[DocumentChunkModel],
    cached_targets: Optional[Dict[uuid.UUID, List[dict]]] = None,
) -> None:
    """Executes deterministic reconciliation for all active exclusions of document_name."""
    # 1. Build pre-computation lookups over new_chunks
    new_hash_to_chunks: Dict[str, List[DocumentChunkModel]] = defaultdict(list)
    new_heading_to_chunks: Dict[Optional[str], List[DocumentChunkModel]] = defaultdict(list)

    for c in sorted(new_chunks, key=lambda x: x.chunk_index):
        h = calculate_content_hash(c.content)
        new_hash_to_chunks[h].append(c)
        new_heading_to_chunks[c.heading_path].append(c)

    new_heading_to_composite: Dict[Optional[str], str] = {
        hp: compute_composite_hash(group)
        for hp, group in new_heading_to_chunks.items()
        if group
    }

    # 2. Fetch active and stale exclusions for this document
    stmt = (
        select(ChunkExclusionModel)
        .where(
            ChunkExclusionModel.document_name == document_name,
            ChunkExclusionModel.active == True,
        )
        .options(selectinload(ChunkExclusionModel.exclusion_targets))
        .order_by(ChunkExclusionModel.id.asc())
        .with_for_update()
    )
    exclusions = (await session.execute(stmt)).scalars().all()

    for E in exclusions:
        # Determine cached target hashes or existing target hashes
        if cached_targets and E.id in cached_targets:
            target_info_list = cached_targets[E.id]
        else:
            target_info_list = [
                {"chunk_content_hash": t.chunk_content_hash, "target_role": t.target_role}
                for t in E.exclusion_targets
            ]

        confirmed_hashes = [t["chunk_content_hash"] for t in target_info_list if t["target_role"] == "confirmed"]
        released_hashes = [t["chunk_content_hash"] for t in target_info_list if t["target_role"] == "released"]

        # Clear existing target junction links before re-linking
        await session.execute(
            delete(ChunkExclusionTargetModel).where(ChunkExclusionTargetModel.exclusion_id == E.id)
        )
        await session.flush()

        section_present = E.heading_path in new_heading_to_chunks
        current_section_hash = new_heading_to_composite.get(E.heading_path) if section_present else None

        is_section_unchanged = (
            section_present
            and E.section_baseline_hash is not None
            and current_section_hash == E.section_baseline_hash
        )

        if is_section_unchanged:
            # S-1 & S-2: Apples-to-apples section match!
            E.status = "active"
            E.active = True
            E.current_content_hash = current_section_hash
            section_chunks = new_heading_to_chunks[E.heading_path]

            primary_chunk_id = None
            for c in section_chunks:
                c_hash = calculate_content_hash(c.content)
                if c_hash in confirmed_hashes:
                    target = ChunkExclusionTargetModel(
                        exclusion_id=E.id,
                        chunk_id=c.id,
                        chunk_content_hash=c_hash,
                        target_role="confirmed",
                    )
                    session.add(target)
                    c.is_excluded = True
                    if primary_chunk_id is None:
                        primary_chunk_id = c.id
                elif c_hash in released_hashes:
                    target = ChunkExclusionTargetModel(
                        exclusion_id=E.id,
                        chunk_id=c.id,
                        chunk_content_hash=c_hash,
                        target_role="released",
                    )
                    session.add(target)
                    await verify_and_update_is_excluded(session, c.id)

            E.current_chunk_id = primary_chunk_id
            await session.flush()
            continue

        # Section changed or unknown baseline: Check individual hash presence
        matched_in_heading: List[DocumentChunkModel] = []
        if section_present:
            for c in new_heading_to_chunks[E.heading_path]:
                if calculate_content_hash(c.content) in confirmed_hashes:
                    matched_in_heading.append(c)

        if matched_in_heading and len(matched_in_heading) == len(confirmed_hashes):
            # S-3: Confirmed targets all survive in same heading, but section has new/modified siblings
            E.status = "stale"
            E.active = True
            E.current_content_hash = current_section_hash
            E.current_chunk_id = matched_in_heading[0].id
            E.reason = f"Section modified on re-index. Confirmed targets preserved; siblings quarantined pending review."

            for c in new_heading_to_chunks[E.heading_path]:
                c_hash = calculate_content_hash(c.content)
                if c_hash in confirmed_hashes:
                    target = ChunkExclusionTargetModel(
                        exclusion_id=E.id,
                        chunk_id=c.id,
                        chunk_content_hash=c_hash,
                        target_role="confirmed",
                    )
                    c.is_excluded = True
                elif c_hash in released_hashes:
                    target = ChunkExclusionTargetModel(
                        exclusion_id=E.id,
                        chunk_id=c.id,
                        chunk_content_hash=c_hash,
                        target_role="released",
                    )
                    await verify_and_update_is_excluded(session, c.id)
                else:
                    target = ChunkExclusionTargetModel(
                        exclusion_id=E.id,
                        chunk_id=c.id,
                        chunk_content_hash=c_hash,
                        target_role="quarantine",
                    )
                    c.is_excluded = True
                session.add(target)

            await session.flush()
            continue

        # Check relocation across headings
        relocated_candidates: List[DocumentChunkModel] = []
        for ch_h in confirmed_hashes:
            relocated_candidates.extend(new_hash_to_chunks.get(ch_h, []))

        relocated_headings = {c.heading_path for c in relocated_candidates}

        if len(relocated_candidates) == len(confirmed_hashes) and len(relocated_headings) == 1 and not section_present:
            # S-5: Clean relocation to new heading; old heading absent
            new_hp = relocated_candidates[0].heading_path
            E.status = "stale"
            E.active = True
            E.current_content_hash = new_heading_to_composite.get(new_hp)
            E.current_chunk_id = relocated_candidates[0].id
            E.reason = f"Content relocated from '{E.heading_path}' to '{new_hp}'. Kept excluded pending review."

            for c in new_heading_to_chunks.get(new_hp, []):
                c_hash = calculate_content_hash(c.content)
                role = "confirmed" if c in relocated_candidates else "quarantine"
                target = ChunkExclusionTargetModel(
                    exclusion_id=E.id,
                    chunk_id=c.id,
                    chunk_content_hash=c_hash,
                    target_role=role,
                )
                session.add(target)
                c.is_excluded = True

            await session.flush()
            continue

        if len(relocated_candidates) > 0 and (section_present or len(relocated_headings) > 1):
            # S-6 / S-7: Split or ambiguous duplicate content across headings -> quarantine all copies
            E.status = "stale"
            E.active = True
            E.current_content_hash = None  # Ambiguous
            E.current_chunk_id = None
            E.reason = "Content found in multiple headings or split across sections. All candidates quarantined."

            for c in relocated_candidates:
                target = ChunkExclusionTargetModel(
                    exclusion_id=E.id,
                    chunk_id=c.id,
                    chunk_content_hash=calculate_content_hash(c.content),
                    target_role="quarantine",
                )
                session.add(target)
                c.is_excluded = True

            if section_present:
                for c in new_heading_to_chunks[E.heading_path]:
                    target = ChunkExclusionTargetModel(
                        exclusion_id=E.id,
                        chunk_id=c.id,
                        chunk_content_hash=calculate_content_hash(c.content),
                        target_role="quarantine",
                    )
                    session.add(target)
                    c.is_excluded = True

            await session.flush()
            continue

        # Check fallback to original content_hash
        original_matches = new_hash_to_chunks.get(E.content_hash, [])
        if original_matches:
            # S-9: Original creation hash found
            E.status = "stale"
            E.active = True
            matched_c = original_matches[0]
            E.current_chunk_id = matched_c.id
            E.current_content_hash = new_heading_to_composite.get(matched_c.heading_path)
            E.reason = "Original content hash found on re-index. Preserved as confirmed; section quarantined."

            target = ChunkExclusionTargetModel(
                exclusion_id=E.id,
                chunk_id=matched_c.id,
                chunk_content_hash=E.content_hash,
                target_role="confirmed",
            )
            session.add(target)
            matched_c.is_excluded = True

            if matched_c.heading_path in new_heading_to_chunks:
                for c in new_heading_to_chunks[matched_c.heading_path]:
                    if c.id != matched_c.id:
                        sib_target = ChunkExclusionTargetModel(
                            exclusion_id=E.id,
                            chunk_id=c.id,
                            chunk_content_hash=calculate_content_hash(c.content),
                            target_role="quarantine",
                        )
                        session.add(sib_target)
                        c.is_excluded = True

            await session.flush()
            continue

        if section_present:
            # S-4: Heading still exists, but all content changed -> quarantine entire section
            E.status = "stale"
            E.active = True
            E.current_content_hash = current_section_hash
            E.current_chunk_id = None
            E.reason = f"Section content completely changed. Entire heading '{E.heading_path}' quarantined."

            for c in new_heading_to_chunks[E.heading_path]:
                target = ChunkExclusionTargetModel(
                    exclusion_id=E.id,
                    chunk_id=c.id,
                    chunk_content_hash=calculate_content_hash(c.content),
                    target_role="quarantine",
                )
                session.add(target)
                c.is_excluded = True

            await session.flush()
            continue

        # S-10: Orphan (no hash match anywhere, heading removed)
        E.status = "orphaned"
        E.active = False
        E.current_content_hash = None
        E.current_chunk_id = None
        E.reason = f"Target content and heading '{E.heading_path}' no longer exist in document on re-index."
        await session.flush()
