import asyncio
import argparse
import sys
import os
import time
from typing import List

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.config import settings
from app.core.logging import setup_logging, logger
from app.db.session import AsyncSessionLocal
from app.db.models import DocumentChunkModel
from app.db.repositories.documents import DocumentRepository
from app.retrieval.embeddings import get_embedding_service, BaseEmbeddingService

from ingestion.loader import KBLoader
from ingestion.parser import MarkdownASTParser
from ingestion.chunker import StructureAwareChunker
from ingestion.schemas import IngestionFileSpec, ChunkSpec


class IngestionPipeline:
    """Orchestrates ingestion load -> parse -> chunk -> embed -> async DB store."""

    def __init__(
        self,
        kb_dir: str = "knowledge_base",
        embedding_service: BaseEmbeddingService | None = None
    ):
        self.loader = KBLoader(kb_dir=kb_dir)
        self.parser = MarkdownASTParser()
        self.chunker = StructureAwareChunker()
        self.embedding_service = embedding_service or get_embedding_service()

    async def run(self, force_reprocess: bool = False) -> dict:
        """Executes full pipeline across all canonical files."""
        start_time = time.time()
        specs = self.loader.scan_files()

        results = {
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "total_chunks": 0
        }

        for spec in specs:
            try:
                processed_chunks = await self._process_file(
                    spec,
                    force_reprocess=force_reprocess
                )
                if processed_chunks > 0:
                    results["processed"] += 1
                    results["total_chunks"] += processed_chunks
                else:
                    results["skipped"] += 1
            except Exception as e:
                logger.error(f"Failed to ingest file '{spec.file_name}': {str(e)}", exc_info=True)
                results["failed"] += 1

        duration = round(time.time() - start_time, 2)
        logger.info(
            f"Ingestion Run Complete | Duration: {duration}s | Processed: {results['processed']} | "
            f"Skipped: {results['skipped']} | Failed: {results['failed']} | Chunks: {results['total_chunks']}"
        )
        return results

    async def ingest_file(self, file_name: str, force_reprocess: bool = False) -> int:
        """Ingests a single file from the knowledge base directory."""
        specs = self.loader.scan_files()
        target_name = os.path.basename(file_name)
        spec = next((s for s in specs if s.file_name == target_name), None)
        if not spec:
            raise AIEngineException(f"File '{target_name}' not found in knowledge base directory '{self.loader.kb_dir}'.")
        return await self._process_file(spec, force_reprocess=force_reprocess)

    async def _process_file(
        self,
        spec: IngestionFileSpec,
        force_reprocess: bool = False
    ) -> int:
        """Processes a single file with safe transaction boundaries."""
        async with AsyncSessionLocal() as session:
            repo = DocumentRepository(session)
            existing_doc = await repo.get_by_name(spec.file_name)

            # Idempotency Check: Skip if SHA-256 matches existing DB record
            if (
                existing_doc
                and existing_doc.checksum == spec.checksum
                and not force_reprocess
            ):
                logger.info(f"Unchanged file '{spec.file_name}' (checksum match: {spec.checksum[:8]}...). Skipping.")
                return 0

            is_update = existing_doc is not None
            logger.info(f"Ingesting {'update for' if is_update else 'new file'} '{spec.file_name}'...")

        # 1. Read & Parse Markdown AST
        raw_text = self.loader.read_file_content(spec.file_path)
        nodes = self.parser.parse(raw_text)

        # 2. Chunk AST Nodes
        chunk_specs: List[ChunkSpec] = self.chunker.chunk_document(spec, nodes)
        if not chunk_specs:
            logger.warning(f"File '{spec.file_name}' produced 0 chunks.")
            return 0

        # 3. Generate Vector Embeddings OUTSIDE DB Transaction (Batch size 32)
        embedded_texts = [c.embedded_text for c in chunk_specs]
        embeddings: List[List[float]] = []

        batch_size = 32
        for i in range(0, len(embedded_texts), batch_size):
            batch = embedded_texts[i:i + batch_size]
            batch_embeddings = await self.embedding_service.embed_documents(batch)
            embeddings.extend(batch_embeddings)

        # 4. Open Async DB Transaction and Bulk Store Document & Chunks
        async with AsyncSessionLocal() as session:
            async with session.begin():
                repo = DocumentRepository(session)
                doc = await repo.get_by_name(spec.file_name)

                cached_targets = {}
                if doc:
                    # Snapshot active and stale exclusion targets before chunk deletion
                    from sqlalchemy import select
                    from sqlalchemy.orm import selectinload
                    from app.db.models import ChunkExclusionModel
                    stmt = (
                        select(ChunkExclusionModel)
                        .where(
                            ChunkExclusionModel.document_name == spec.file_name,
                            ChunkExclusionModel.active == True,
                        )
                        .options(selectinload(ChunkExclusionModel.exclusion_targets))
                    )
                    existing_excl = (await session.execute(stmt)).scalars().all()
                    for E in existing_excl:
                        cached_targets[E.id] = [
                            {"chunk_content_hash": t.chunk_content_hash, "target_role": t.target_role}
                            for t in E.exclusion_targets
                        ]

                    doc = await repo.update_document_version(
                        doc=doc,
                        new_checksum=spec.checksum,
                        new_source_type=spec.source_type.value,
                        new_scope_type=spec.scope_type.value,
                        new_persona_id=spec.persona_id
                    )
                else:
                    doc = await repo.create_document(
                        name=spec.file_name,
                        knowledge_base=spec.knowledge_base,
                        source_type=spec.source_type.value,
                        scope_type=spec.scope_type.value,
                        checksum=spec.checksum,
                        persona_id=spec.persona_id
                    )

                # Prepare DocumentChunkModel instances
                chunk_models = []
                for idx, (cs, emb) in enumerate(zip(chunk_specs, embeddings)):
                    chunk_models.append(DocumentChunkModel(
                        document_id=doc.id,
                        chunk_index=idx,
                        content=cs.content,
                        heading_path=cs.heading_path,
                        section=cs.section,
                        subsection=cs.subsection,
                        content_type=cs.content_type,
                        token_count=cs.token_count,
                        source_type=cs.source_type.value,
                        scope_type=cs.scope_type.value,
                        persona_id=cs.persona_id,
                        chunk_metadata=cs.metadata,
                        embedding=emb
                    ))

                await repo.add_chunks(chunk_models)

                # Reconcile exclusions across re-indexing
                from app.exclusion.reconciliation import reconcile_document_exclusions
                await reconcile_document_exclusions(
                    session=session,
                    document_id=doc.id,
                    document_name=spec.file_name,
                    new_chunks=chunk_models,
                    cached_targets=cached_targets,
                )

        logger.info(
            f"Successfully stored '{spec.file_name}' (v{doc.version}) with {len(chunk_specs)} chunks into DB."
        )
        return len(chunk_specs)


async def main():
    argument_parser = argparse.ArgumentParser(description="Ingest the canonical knowledge base.")
    argument_parser.add_argument(
        "--force-reprocess",
        action="store_true",
        help="Re-parse and replace chunks even when source checksums are unchanged."
    )
    args = argument_parser.parse_args()

    setup_logging()
    pipeline = IngestionPipeline()
    await pipeline.run(force_reprocess=args.force_reprocess)


if __name__ == "__main__":
    asyncio.run(main())
