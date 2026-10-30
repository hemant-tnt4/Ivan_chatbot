"""
Phase 6: Safe, Targeted Metadata Correction and Re-ingestion for Affected Chunks

This script updates only demonstrably incorrect or incomplete metadata records in PostgreSQL:
1. Preserves existing chunk IDs, source content, token count, and all unrelated metadata.
2. Preserves existing vector embeddings completely (no embeddings are recalculated).
3. Corrects guest_name, guest_role, and content_kind ('webinar' / 'podcast_episode').
4. Fully idempotent: running multiple times produces zero changes once applied.
"""

import asyncio
import json
import re
import sys
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from app.db.session import AsyncSessionLocal
from app.db.models import DocumentChunkModel, DocumentModel


NON_GUEST_TERMS = {
    "url", "url :", "host", "nav thethi", "summary", "notes", "takeaways",
    "limitations", "conclusion", "uncertainty", "main ideas", "main ideas discussed in this episode",
    "professional role and organization", "career background", "notable achievements",
    "areas of expertise", "relevance to the episode", "fact vs. inference", "participants",
    "participants identified", "episode themes and key takeaways", "not established from episode material",
    "explicitly supported facts", "reasonable inferences"
}


def calculate_chunk_corrections(chunk: DocumentChunkModel, doc_name: str) -> dict:
    """Calculates targeted metadata corrections for a chunk without altering any content."""
    meta = dict(chunk.chunk_metadata or {})
    heading = chunk.heading_path or ""
    content = chunk.content or ""
    hierarchy = meta.get("heading_hierarchy") or [h.strip() for h in heading.split(">")]

    corrections = {}

    # Only process Podcasts.md where the hierarchy defect occurred
    if "podcasts" not in doc_name.lower():
        return corrections

    h_text = " ".join(hierarchy).lower()
    c_lower = content.lower()

    # Determine webinar vs podcast
    is_w1 = "the biggest crack in the ai business case" in h_text or "the biggest crack in the ai business case" in c_lower or "state of strategic maturity" in h_text or "state of strategic maturity" in c_lower
    is_w2 = "why ceos are losing trust in marketing" in h_text or "why ceos are losing trust in marketing" in c_lower or "the integration mandate" in h_text or "the integration mandate" in c_lower
    is_w3 = "who owns the customer" in h_text or "who owns the customer" in c_lower or "future of the c-suite" in h_text or "future of the c-suite" in c_lower
    is_w_audit = "stop funding transformation theater" in h_text or "stop funding transformation theater" in c_lower

    if is_w1:
        if meta.get("content_kind") != "webinar":
            corrections["content_kind"] = "webinar"
            corrections["is_webinar"] = True
            corrections["webinar_number"] = 1
            corrections["show_name"] = "Cracking the Maturity Code with Nav Thethi"
    elif is_w2:
        if meta.get("content_kind") != "webinar":
            corrections["content_kind"] = "webinar"
            corrections["is_webinar"] = True
            corrections["webinar_number"] = 2
            corrections["show_name"] = "Cracking the Maturity Code with Nav Thethi"
    elif is_w3:
        if meta.get("content_kind") != "webinar":
            corrections["content_kind"] = "webinar"
            corrections["is_webinar"] = True
            corrections["webinar_number"] = 3
            corrections["show_name"] = "Cracking the Maturity Code with Nav Thethi"
    elif is_w_audit:
        if meta.get("content_kind") != "webinar":
            corrections["content_kind"] = "webinar"
            corrections["is_webinar"] = True
            corrections["show_name"] = "Cracking the Maturity Code with Nav Thethi"
    elif "podcast episode report" in h_text:
        if meta.get("content_kind") == "general":
            corrections["content_kind"] = "podcast_episode"
            corrections["show_name"] = "Cracking the Maturity Code with Nav Thethi"

    # Guest Name and Role Extraction
    curr_guest = meta.get("guest_name") or ""
    # Only extract guest if not already populated
    if not curr_guest.strip():
        extracted_guest = None
        extracted_role = ""

        # Pattern 1: Heading hierarchy (Guests > Name)
        if hierarchy and len(hierarchy) >= 2:
            for idx in range(len(hierarchy) - 1):
                parent = hierarchy[idx].strip().lower()
                if any(kw in parent for kw in ["guest", "panelist", "speaker"]):
                    child = hierarchy[idx + 1].strip()
                    cleaned = re.sub(r'^(?:[0-9]+[.)]\s*)', '', child).strip()
                    cleaned = re.sub(r'\s*\([^)]*\)$', '', cleaned).strip()
                    cleaned = re.sub(r'[*_#]', '', cleaned).strip()
                    if cleaned.lower() not in NON_GUEST_TERMS and len(cleaned.split()) >= 2:
                        extracted_guest = cleaned
                        break

        # Pattern 2: Content patterns
        if not extracted_guest:
            g_match = re.search(r'(?:-\s*\*\*Guest:\*\*|Guest:)\s*([^\n]+)', content, re.IGNORECASE)
            if not g_match:
                g_match = re.search(r'###\s*Guest\s*\n+\*{0,2}([^\n\*]+)\*{0,2}', content, re.IGNORECASE)
            if not g_match:
                g_match = re.search(r'(?:^|\n)Guest\s*\n+\*{2}([^\n\*]+)\*{2}', content, re.IGNORECASE)
            if g_match:
                raw_g = g_match.group(1).strip().strip('*').strip()
                raw_g = re.sub(r'\(.*?\)', '', raw_g).strip().strip('*').strip()
                if "," in raw_g:
                    extracted_guest, extracted_role = [x.strip() for x in raw_g.split(",", 1)]
                else:
                    extracted_guest = raw_g

        # Extract role from content if guest found
        if extracted_guest and extracted_guest.lower() not in NON_GUEST_TERMS and len(extracted_guest.split()) >= 2:
            role_m = re.search(
                r'(?:-\s*\*\*(?:Professional Role/Organization|Professional Role|Current Role|Current/Best-Supported Role|Role|Areas of Expertise):\*\*)\s*([^\n]+)',
                content,
                re.IGNORECASE
            )
            if role_m and not extracted_role:
                extracted_role = role_m.group(1).strip().strip('*').strip()

            corrections["guest_name"] = extracted_guest
            if extracted_role:
                corrections["guest_role"] = extracted_role

    return corrections


async def run_correction(dry_run: bool = True):
    mode = "DRY-RUN (READ-ONLY PREVIEW)" if dry_run else "LIVE UPDATE"
    print(f"=== Running Metadata Correction: {mode} ===")

    async with AsyncSessionLocal() as session:
        stmt = (
            select(DocumentChunkModel, DocumentModel.name)
            .join(DocumentModel, DocumentChunkModel.document_id == DocumentModel.id)
            .order_by(DocumentChunkModel.chunk_index)
        )
        res = await session.execute(stmt)
        chunks_with_doc = res.all()

        total_scanned = len(chunks_with_doc)
        affected = []

        for chunk, doc_name in chunks_with_doc:
            diff = calculate_chunk_corrections(chunk, doc_name)
            if diff:
                affected.append((chunk, doc_name, diff))

        print(f"Total chunks scanned: {total_scanned}")
        print(f"Total affected chunks: {len(affected)}\n")

        for chunk, doc_name, diff in affected:
            curr_meta = chunk.chunk_metadata or {}
            print(f"Chunk [{chunk.chunk_index}] ID={chunk.id} | Doc={doc_name}")
            print(f"   Heading: {chunk.heading_path}")
            print(f"   Current Meta: guest='{curr_meta.get('guest_name')}', kind='{curr_meta.get('content_kind')}'")
            print(f"   Applying Diff: {diff}")
            print("-" * 60)

            if not dry_run:
                new_meta = dict(curr_meta)
                new_meta.update(diff)
                chunk.chunk_metadata = new_meta
                flag_modified(chunk, "chunk_metadata")

        if not dry_run:
            await session.commit()
            print(f"\nSUCCESS: Successfully committed targeted updates for {len(affected)} chunks.")
            print("Embeddings, chunk IDs, and content were 100% preserved.")
        else:
            print(f"\nDRY-RUN COMPLETE: {len(affected)} chunks would be updated. No changes written.")


if __name__ == "__main__":
    is_dry = "--apply" not in sys.argv
    asyncio.run(run_correction(dry_run=is_dry))
