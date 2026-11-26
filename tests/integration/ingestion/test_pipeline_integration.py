import shutil
import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from sqlalchemy.pool import NullPool
from app.core.config import settings
from app.db.models import DocumentModel, DocumentChunkModel
from ingestion.runner import IngestionPipeline
from ingestion.loader import KBLoader


class DeterministicEmbeddingService:
    """Avoid external API calls while testing PostgreSQL vector persistence."""

    async def embed_documents(self, texts):
        return [[0.05] * 1536 for _ in texts]

    async def embed_text(self, text):
        return [0.05] * 1536


@pytest.mark.asyncio
async def test_full_ingestion_pipeline_run(tmp_path, monkeypatch):
    """Exercise fresh ingestion and idempotency without touching shared KB rows."""
    source_loader = KBLoader(kb_dir="knowledge_base")
    source_specs = source_loader.scan_files()
    assert source_specs, "No supported Markdown knowledge-base files were discovered"

    # Give each test run unique document names, then roll its DB transaction back.
    # This keeps the test isolated from persistent ingestion state without deleting it.
    run_prefix = f"test_{uuid.uuid4().hex}_"
    isolated_kb = tmp_path / "knowledge_base"
    isolated_kb.mkdir()
    for spec in source_specs:
        test_copy = isolated_kb / f"{run_prefix}{spec.file_name}"
        shutil.copy2(spec.file_path, test_copy)
        # PostgreSQL enforces checksum uniqueness across documents; make this
        # test copy's checksum unique while preserving the Markdown content.
        test_copy.write_bytes(test_copy.read_bytes() + b"\n")

    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    async with engine.connect() as connection:
        transaction = await connection.begin()
        isolated_sessions = async_sessionmaker(
            bind=connection,
            expire_on_commit=False,
            join_transaction_mode="create_savepoint",
        )
        monkeypatch.setattr("ingestion.runner.AsyncSessionLocal", isolated_sessions)
        pipeline = IngestionPipeline(
            kb_dir=str(isolated_kb),
            embedding_service=DeterministicEmbeddingService(),
        )

        try:
            res = await pipeline.run()
            expected_count = len(source_specs)
            assert res["processed"] == expected_count
            assert res["skipped"] == 0
            assert res["failed"] == 0

            async with isolated_sessions() as session:
                docs_res = await session.execute(
                    select(DocumentModel).where(DocumentModel.name.startswith(run_prefix))
                )
                docs = docs_res.scalars().all()
                assert len(docs) == expected_count

                chunks_res = await session.execute(
                    select(DocumentChunkModel)
                    .join(DocumentModel, DocumentChunkModel.document_id == DocumentModel.id)
                    .where(DocumentModel.name.startswith(run_prefix))
                )
                chunks = chunks_res.scalars().all()
                assert chunks
                for chunk in chunks:
                    assert chunk.embedding is not None
                    assert len(chunk.embedding) == 1536

            second_res = await pipeline.run()
            assert second_res["processed"] == 0
            assert second_res["skipped"] == expected_count
            assert second_res["failed"] == 0
        finally:
            await transaction.rollback()
            await engine.dispose()



