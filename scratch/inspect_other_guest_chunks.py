import asyncio
from sqlalchemy import select
from app.db.session import AsyncSessionLocal
from app.db.models import DocumentChunkModel, DocumentModel

async def run():
    async with AsyncSessionLocal() as session:
        for idx in [125, 135, 145, 164, 173, 194, 204, 214, 223, 230]:
            stmt = (
                select(DocumentChunkModel)
                .join(DocumentModel, DocumentChunkModel.document_id == DocumentModel.id)
                .where(DocumentModel.name.ilike('%podcasts%'), DocumentChunkModel.chunk_index == idx)
            )
            res = await session.execute(stmt)
            chunk = res.scalar_one_or_none()
            if chunk:
                print(f"[{idx}] Heading: {chunk.heading_path}")
                print(f"Content:\n{chunk.content[:300]}\n{'-'*40}")

if __name__ == '__main__':
    asyncio.run(run())
