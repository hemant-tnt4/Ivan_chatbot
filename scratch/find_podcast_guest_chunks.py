import asyncio
import re
from sqlalchemy import select
from app.db.session import AsyncSessionLocal
from app.db.models import DocumentChunkModel, DocumentModel

async def run():
    async with AsyncSessionLocal() as session:
        stmt = (
            select(DocumentChunkModel, DocumentModel.name)
            .join(DocumentModel, DocumentChunkModel.document_id == DocumentModel.id)
            .where(DocumentModel.name.ilike('%podcasts%'))
            .order_by(DocumentChunkModel.chunk_index)
        )
        res = await session.execute(stmt)
        chunks = res.all()
        print(f"Total chunks in Podcasts.md: {len(chunks)}")
        guest_chunks = []
        for chunk, doc_name in chunks:
            meta = chunk.chunk_metadata or {}
            hierarchy = meta.get("heading_hierarchy") or []
            if not hierarchy and chunk.heading_path:
                hierarchy = [h.strip() for h in chunk.heading_path.split(">")]
            
            for idx in range(len(hierarchy) - 1):
                parent = hierarchy[idx].strip().lower()
                if any(kw in parent for kw in ["guest", "panelist", "speaker"]):
                    child = hierarchy[idx + 1].strip()
                    cleaned = re.sub(r'^(?:[0-9]+[.)]\s*)', '', child).strip()
                    cleaned = re.sub(r'\s*\([^)]*\)$', '', cleaned).strip()
                    cleaned = re.sub(r'[*_#]', '', cleaned).strip()
                    non_names = {"url", "url :", "host", "nav thethi", "summary", "notes", "takeaways", "limitations", "conclusion", "uncertainty"}
                    if cleaned.lower() not in non_names and len(cleaned.split()) >= 2:
                        guest_chunks.append({
                            "id": str(chunk.id),
                            "chunk_index": chunk.chunk_index,
                            "parent": parent,
                            "child": child,
                            "extracted_guest": cleaned,
                            "current_guest": meta.get("guest_name"),
                            "current_kind": meta.get("content_kind"),
                            "current_role": meta.get("guest_role")
                        })
                    break

        print(f"Found {len(guest_chunks)} guest chunks under heading hierarchy:")
        for g in guest_chunks:
            print(f"Index {g['chunk_index']} | ID: {g['id']}")
            print(f"  Parent: '{g['parent']}' | Child: '{g['child']}'")
            print(f"  Extracted: '{g['extracted_guest']}' | Current in DB: '{g['current_guest']}' | Current kind: '{g['current_kind']}'")
            print("-" * 50)

if __name__ == "__main__":
    asyncio.run(run())
