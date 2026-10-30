import asyncio
from sqlalchemy import select
from app.db.session import AsyncSessionLocal
from app.db.models import DocumentChunkModel, DocumentModel

async def run():
    async with AsyncSessionLocal() as session:
        stmt = (
            select(DocumentChunkModel.chunk_index, DocumentChunkModel.heading_path, DocumentChunkModel.chunk_metadata)
            .join(DocumentModel, DocumentChunkModel.document_id == DocumentModel.id)
            .where(DocumentChunkModel.heading_path.ilike('%guest%'))
            .order_by(DocumentChunkModel.chunk_index)
        )
        res = await session.execute(stmt)
        for r in res.all():
            meta = r[2] or {}
            print(f"[{r[0]}] guest='{meta.get('guest_name')}' | kind='{meta.get('content_kind')}' | heading={r[1]}")

if __name__ == '__main__':
    asyncio.run(run())
