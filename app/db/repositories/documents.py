import uuid
from typing import List, Optional, Sequence
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import DocumentModel, DocumentChunkModel


class DocumentRepository:
    """Async database repository for Document & Chunk management."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_knowledge_bases(self) -> List[str]:
        """List knowledge bases with stored documents, using the catalog index."""
        stmt = (
            select(DocumentModel.knowledge_base)
            .distinct()
            .order_by(DocumentModel.knowledge_base)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_name(self, name: str) -> Optional[DocumentModel]:
        """Fetch document record by canonical name/relative path."""
        stmt = select(DocumentModel).where(DocumentModel.name == name)
        res = await self.session.execute(stmt)
        return res.scalar_one_or_none()

    async def get_by_checksum(self, checksum: str) -> Optional[DocumentModel]:
        """Fetch document record by SHA-256 checksum."""
        stmt = select(DocumentModel).where(DocumentModel.checksum == checksum)
        res = await self.session.execute(stmt)
        return res.scalar_one_or_none()

    async def create_document(
        self,
        name: str,
        knowledge_base: str,
        source_type: str,
        scope_type: str,
        checksum: str,
        persona_id: Optional[str] = None,
        doc_metadata: Optional[dict] = None
    ) -> DocumentModel:
        """Creates a new document record."""
        doc = DocumentModel(
            name=name,
            knowledge_base=knowledge_base,
            source_type=source_type,
            scope_type=scope_type,
            persona_id=persona_id,
            checksum=checksum,
            version=1,
            doc_metadata=doc_metadata or {}
        )
        self.session.add(doc)
        await self.session.flush()
        return doc

    async def update_document_version(
        self,
        doc: DocumentModel,
        new_checksum: str,
        new_source_type: str,
        new_scope_type: str,
        new_persona_id: Optional[str] = None,
        new_metadata: Optional[dict] = None
    ) -> DocumentModel:
        """Increments version, updates checksum, and clears old chunks for update."""
        doc.version += 1
        doc.checksum = new_checksum
        doc.source_type = new_source_type
        doc.scope_type = new_scope_type
        doc.persona_id = new_persona_id
        if new_metadata:
            doc.doc_metadata = new_metadata
        
        # Delete old active chunks transactionally
        await self.session.execute(
            delete(DocumentChunkModel).where(DocumentChunkModel.document_id == doc.id)
        )
        await self.session.flush()
        return doc

    async def add_chunks(self, chunks: List[DocumentChunkModel]) -> None:
        """Bulk adds chunk records."""
        self.session.add_all(chunks)
        await self.session.flush()

    async def search_similar_chunks(
        self,
        query_vector: List[float],
        top_k: int = 5,
        source_type: Optional[str] = None,
        scope_type: Optional[str] = None,
        persona_id: Optional[str] = None
    ) -> Sequence[DocumentChunkModel]:
        """Executes pgvector cosine similarity search with relational filter constraints."""
        stmt = select(DocumentChunkModel).where(DocumentChunkModel.is_excluded.is_(False))

        if source_type:
            stmt = stmt.where(DocumentChunkModel.source_type == source_type)

        if scope_type:
            if scope_type in ("global", "shared"):
                stmt = stmt.where(DocumentChunkModel.scope_type == scope_type)
            elif scope_type == "persona" and persona_id:
                stmt = stmt.where(
                    (DocumentChunkModel.scope_type == "persona") & 
                    (DocumentChunkModel.persona_id == persona_id)
                )

        stmt = stmt.order_by(
            DocumentChunkModel.embedding.cosine_distance(query_vector)
        ).limit(top_k)

        res = await self.session.execute(stmt)
        return res.scalars().all()
