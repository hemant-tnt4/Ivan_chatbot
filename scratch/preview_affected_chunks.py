"""
Preview script to identify all chunks in PostgreSQL affected by the guest/webinar metadata defect.
Read-only: Does NOT modify any data.
"""

import asyncio
import json
import re
from sqlalchemy import select
from app.db.session import AsyncSessionLocal
from app.db.models import DocumentChunkModel, DocumentModel
from app.retrieval.entity_matching import normalize_entity_name


def extract_corrected_metadata(chunk_heading: str, raw_content: str, existing_meta: dict) -> dict:
    """Simulates the corrected metadata extraction on a chunk."""
    meta = dict(existing_meta or {})
    hierarchy = meta.get("heading_hierarchy") or []
    if not hierarchy and chunk_heading:
        hierarchy = [h.strip() for h in chunk_heading.split(">")]

    # 1. Check parent heading for Guests / Panelists / Speakers
    extracted_guest = None
    extracted_role = ""

    # Check hierarchy
    if hierarchy and len(hierarchy) >= 2:
        for idx in range(len(hierarchy) - 1):
            parent = hierarchy[idx].strip().lower()
            if any(kw in parent for kw in ["guest", "panelist", "speaker"]):
                child = hierarchy[idx + 1].strip()
                cleaned = re.sub(r'^(?:[0-9]+[.)]\s*)', '', child).strip()
                cleaned = re.sub(r'\s*\([^)]*\)$', '', cleaned).strip()
                cleaned = re.sub(r'[*_#]', '', cleaned).strip()
                non_names = {"url", "url :", "host", "nav thethi", "summary", "notes", "takeaways", "limitations", "conclusion", "uncertainty"}
                if cleaned.lower() not in non_names and len(cleaned.split()) >= 2:
                    extracted_guest = cleaned
                break

    # Check content if not found in hierarchy
    if not extracted_guest:
        g_match = re.search(r'(?:-\s*\*\*Guest:\*\*|Guest:)\s*([^\n]+)', raw_content, re.IGNORECASE)
        if not g_match:
            g_match = re.search(r'###\s*Guest\s*\n+\*{0,2}([^\n\*]+)\*{0,2}', raw_content, re.IGNORECASE)
        if g_match:
            g_raw = g_match.group(1).strip().strip('*').strip()
            if "," in g_raw:
                extracted_guest, extracted_role = [x.strip() for x in g_raw.split(",", 1)]
            else:
                extracted_guest = g_raw

    # Extract role from content if available
    if extracted_guest:
        role_m = re.search(r'(?:-\s*\*\*(?:Professional Role/Organization|Role|Areas of Expertise):\*\*)\s*([^\n]+)', raw_content, re.IGNORECASE)
        if role_m and not extracted_role:
            extracted_role = role_m.group(1).strip().strip('*').strip()

    # Determine content_kind
    content_kind = meta.get("content_kind", "general")
    is_webinar = False
    is_podcast = False

    h_text = " ".join(hierarchy).lower()
    c_lower = raw_content.lower()

    if any(kw in h_text or kw in c_lower for kw in ["podcast episode report", "the nav thethi show", "cracking the maturity code", "state of strategic maturity", "the integration mandate", "future of the c-suite", "| w1", "| w2", "| w3"]):
        if any(w_kw in h_text or w_kw in c_lower for w_kw in ["webinar", "| w1", "| w2", "| w3", "state of strategic maturity", "the integration mandate"]):
            content_kind = "webinar"
            is_webinar = True
        else:
            content_kind = "podcast_episode"
            is_podcast = True

    corrections = {}
    if extracted_guest and meta.get("guest_name") != extracted_guest:
        corrections["guest_name"] = extracted_guest
    if extracted_role and meta.get("guest_role") != extracted_role:
        corrections["guest_role"] = extracted_role
    if content_kind != meta.get("content_kind"):
        corrections["content_kind"] = content_kind
    if is_webinar and not meta.get("is_webinar"):
        corrections["is_webinar"] = True

    return corrections


async def main():
    async with AsyncSessionLocal() as session:
        stmt = (
            select(DocumentChunkModel, DocumentModel.name)
            .join(DocumentModel, DocumentChunkModel.document_id == DocumentModel.id)
            .order_by(DocumentChunkModel.chunk_index)
        )
        res = await session.execute(stmt)
        all_chunks = res.all()

        affected_chunks = []
        for chunk, doc_name in all_chunks:
            meta = chunk.chunk_metadata or {}
            heading = chunk.heading_path or ""
            content = chunk.content or ""
            corrections = extract_corrected_metadata(heading, content, meta)
            if corrections:
                affected_chunks.append({
                    "id": str(chunk.id),
                    "chunk_index": chunk.chunk_index,
                    "doc_name": doc_name,
                    "heading": heading,
                    "current_meta": {
                        "guest_name": meta.get("guest_name"),
                        "content_kind": meta.get("content_kind"),
                        "is_webinar": meta.get("is_webinar")
                    },
                    "corrections": corrections
                })

        print(f"Total chunks scanned: {len(all_chunks)}")
        print(f"Total affected chunks: {len(affected_chunks)}\n")

        for ac in affected_chunks:
            print(f"Chunk Index {ac['chunk_index']} | ID: {ac['id']} | Doc: {ac['doc_name']}")
            print(f"  Heading: {ac['heading']}")
            print(f"  Current: {ac['current_meta']}")
            print(f"  Corrected Diff: {ac['corrections']}")
            print("-" * 60)

if __name__ == "__main__":
    asyncio.run(main())
