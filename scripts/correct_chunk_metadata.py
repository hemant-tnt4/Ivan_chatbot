"""
Targeted, safe metadata correction utility for document chunks.

Phase 6 implementation:
- Audits existing document chunks for missing or incomplete guest metadata.
- Generates a read-only preview of corrected metadata comparing old vs new.
- Updates ONLY records whose metadata is demonstrably incorrect or incomplete.
- Preserves existing chunk IDs, source content, embeddings, and unrelated metadata.
- Fully idempotent: running repeatedly produces no changes once applied.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from typing import Dict, Any, List, Tuple

# Ensure root directory is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.db.models import DocumentChunkModel, DocumentModel
from app.db.session import AsyncSessionLocal, engine
from ingestion.chunker import StructureAwareChunker
from ingestion.schemas import IngestionFileSpec, KnowledgeSourceType, ScopeType

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("correct_chunk_metadata")


async def scan_and_audit_chunks(apply_changes: bool = False) -> Tuple[int, int, List[Dict[str, Any]]]:
    """
    Scans document chunks in the database, re-evaluates structured metadata using
    StructureAwareChunker, and optionally applies in-place metadata updates.
    """
    changed_chunks = []
    total_scanned = 0

    async with AsyncSessionLocal() as session:
        # Fetch all document chunks joined with their document
        stmt = (
            select(DocumentChunkModel, DocumentModel.name, DocumentModel.doc_metadata)
            .join(DocumentModel, DocumentChunkModel.document_id == DocumentModel.id)
            .order_by(DocumentChunkModel.document_id, DocumentChunkModel.chunk_index)
        )
        result = await session.execute(stmt)
        rows = result.all()
        total_scanned = len(rows)

        logger.info(f"Scanned {total_scanned} chunks across all knowledge base documents.")

        for chunk, doc_name, doc_meta in rows:
            old_meta = dict(chunk.chunk_metadata or {})
            hierarchy = old_meta.get("heading_hierarchy")
            if not hierarchy and chunk.heading_path:
                hierarchy = [h.strip() for h in chunk.heading_path.split(" > ")]

            doc_path = (doc_meta or {}).get("file_path") or old_meta.get("source_file_path") or f"knowledge_base/{doc_name}"

            file_spec = IngestionFileSpec(
                file_path=doc_path or "knowledge_base/Podcasts.md",
                file_name=doc_name or "Podcasts.md",
                knowledge_base="Podcasts" if "podcast" in (doc_path or "").lower() else "General",
                source_type=KnowledgeSourceType.PUBLISHED_CONTENT,
                scope_type=ScopeType.SHARED,
                checksum="audit"
            )

            # Extract structured metadata using the updated hierarchy-aware chunker
            new_meta_extracted = StructureAwareChunker._extract_structured_metadata(
                nodes=[],
                raw_content=chunk.content,
                hierarchy=hierarchy or [],
                file_spec=file_spec,
                inherited_meta=old_meta
            )

            # Check if relevant entity fields need updating
            diffs = {}
            fields_to_check = [
                "guest_name", "guest_role", "content_kind",
                "webinar_number", "episode_number", "is_webinar"
            ]

            for field in fields_to_check:
                old_val = old_meta.get(field)
                new_val = new_meta_extracted.get(field)

                # If new parser found a guest name where old had None or empty
                if field == "guest_name" and new_val and not old_val:
                    diffs[field] = (old_val, new_val)
                elif field == "guest_role" and new_val and not old_val:
                    diffs[field] = (old_val, new_val)
                elif field == "content_kind" and new_val == "webinar" and old_val != "webinar":
                    diffs[field] = (old_val, new_val)
                elif field == "is_webinar" and new_val is True and not old_val:
                    diffs[field] = (old_val, new_val)
                elif field == "webinar_number" and new_val is not None and old_val is None:
                    diffs[field] = (old_val, new_val)

            if diffs:
                # Merge into updated metadata while preserving all existing keys and embeddings
                updated_meta = dict(old_meta)
                for f, (old_v, new_v) in diffs.items():
                    updated_meta[f] = new_v

                changed_chunks.append({
                    "id": str(chunk.id),
                    "document": doc_name or doc_path,
                    "heading_path": chunk.heading_path,
                    "diffs": diffs,
                    "old_metadata": old_meta,
                    "updated_metadata": updated_meta,
                    "chunk_obj": chunk
                })

        logger.info(f"Found {len(changed_chunks)} chunks with demonstrable metadata updates.")

        if apply_changes and changed_chunks:
            logger.info("Applying in-place metadata updates to affected records...")
            for item in changed_chunks:
                chunk = item["chunk_obj"]
                chunk.chunk_metadata = item["updated_metadata"]
                session.add(chunk)
            await session.commit()
            logger.info(f"Successfully committed updates for {len(changed_chunks)} chunks.")

    await engine.dispose()
    return total_scanned, len(changed_chunks), changed_chunks


def main():
    parser = argparse.ArgumentParser(description="Targeted chunk metadata auditor & corrector.")
    parser.add_argument("--preview", action="store_true", default=True, help="Preview metadata diffs (read-only).")
    parser.add_argument("--apply", action="store_true", help="Apply updates in-place preserving IDs and embeddings.")

    args = parser.parse_args()
    apply_mode = args.apply

    logger.info("=" * 70)
    logger.info(f"TARGETED CHUNK METADATA AUDITOR (Mode: {'APPLY' if apply_mode else 'READ-ONLY PREVIEW'})")
    logger.info("=" * 70)

    total_scanned, num_changed, changed = asyncio.run(scan_and_audit_chunks(apply_changes=apply_mode))

    print("\n" + "=" * 70)
    print(f"AUDIT SUMMARY: {total_scanned} total chunks scanned, {num_changed} affected chunks identified.")
    print("=" * 70)

    for idx, item in enumerate(changed, 1):
        print(f"\n[{idx}/{num_changed}] Chunk ID: {item['id']}")
        print(f"  Document: {item['document']}")
        print(f"  Heading:  {item['heading_path']}")
        for f, (old_v, new_v) in item['diffs'].items():
            print(f"  - {f}: {repr(old_v)} -> {repr(new_v)}")

    if not apply_mode and num_changed > 0:
        print("\nTo apply these updates in-place without touching embeddings, run with --apply")
    elif num_changed == 0:
        print("\nAll chunk metadata is already up to date and consistent.")


if __name__ == "__main__":
    main()
