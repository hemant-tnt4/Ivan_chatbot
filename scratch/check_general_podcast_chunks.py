import asyncio
from sqlalchemy import select
from app.db.session import AsyncSessionLocal
from app.db.models import DocumentChunkModel, DocumentModel

async def run():
    async with AsyncSessionLocal() as session:
        stmt = (
            select(DocumentChunkModel.chunk_index, DocumentChunkModel.heading_path, DocumentChunkModel.chunk_metadata)
            .join(DocumentModel, DocumentChunkModel.document_id == DocumentModel.id)
            .where(
                DocumentModel.name.ilike('%podcasts%'),
                DocumentChunkModel.chunk_metadata["content_kind"].astext == "general"
            )
            .order_by(DocumentChunkModel.chunk_index)
        )
        res = await session.execute(stmt)
        rows = res.all()
        print(f"Total general chunks in Podcasts.md: {len(rows)}")
        for r in rows:
            print(f"[{r[0]}] Heading: {r[1]}")

if __name__ == '__main__':
    asyncio.run(run())
