import pytest
from sqlalchemy import select, delete
from app.db.session import AsyncSessionLocal
from app.db.models import DocumentModel, DocumentChunkModel
from ingestion.runner import IngestionPipeline


@pytest.mark.asyncio
async def test_full_ingestion_pipeline_run():
    """Verify full ingestion pipeline processes canonical KB files into PostgreSQL + pgvector."""
    # Clean up any existing documents first
    async with AsyncSessionLocal() as session:
        async with session.begin():
            await session.execute(delete(DocumentChunkModel))
            await session.execute(delete(DocumentModel))

    pipeline = IngestionPipeline(kb_dir="knowledge_base")
    res = await pipeline.run()

    assert res["processed"] == 12, f"Expected 12 processed, got {res['processed']}"
    assert res["total_chunks"] > 0
    assert res["failed"] == 0

    # Verify records in database
    async with AsyncSessionLocal() as session:
        docs_res = await session.execute(select(DocumentModel))
        docs = docs_res.scalars().all()
        assert len(docs) == 12

        # Verify chunks exist with vector embeddings
        chunks_res = await session.execute(select(DocumentChunkModel).limit(5))
        chunks = chunks_res.scalars().all()
        assert len(chunks) == 5
        for c in chunks:
            assert c.embedding is not None
            assert len(c.embedding) == 1536

    # Verify idempotency - second run should skip all unchanged files
    second_res = await pipeline.run()
    assert second_res["processed"] == 0, f"Expected 0 processed on second run, got {second_res['processed']}"
    assert second_res["skipped"] == 12, f"Expected 12 skipped on second run, got {second_res['skipped']}"
    assert second_res["failed"] == 0



