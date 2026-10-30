import uuid
import pytest
from sqlalchemy import select, delete
from app.db.models import DocumentModel, DocumentChunkModel
from app.core.config import settings


@pytest.mark.asyncio
async def test_pgvector_embedding_insertion_and_search(db_session):
    """Verify vector insertion and cosine distance query using pgvector."""
    # Clean up any existing test documents first
    await db_session.execute(delete(DocumentChunkModel).where(DocumentChunkModel.content == "Vector search test chunk content"))
    await db_session.execute(delete(DocumentModel).where(DocumentModel.name == "Vector Test Doc"))
    await db_session.commit()

    checksum = f"vector_test_{uuid.uuid4().hex[:8]}"
    doc = DocumentModel(
        name="Vector Test Doc",
        knowledge_base="Test KB",
        source_type="FACTUAL",
        scope_type="shared",
        checksum=checksum
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    # Create dummy vector matching configured dimension
    dummy_vector = [0.1] * settings.EMBEDDING_DIMENSION

    chunk = DocumentChunkModel(
        document_id=doc.id,
        chunk_index=0,
        content="Vector search test chunk content",
        source_type="FACTUAL",
        scope_type="shared",
        token_count=10,
        content_type="text",
        embedding=dummy_vector
    )
    db_session.add(chunk)
    await db_session.commit()
    await db_session.refresh(chunk)

    # Execute vector cosine distance query
    query_vector = [0.1] * settings.EMBEDDING_DIMENSION
    stmt = select(DocumentChunkModel).where(
        DocumentChunkModel.content == "Vector search test chunk content"
    ).order_by(
        DocumentChunkModel.embedding.cosine_distance(query_vector)
    ).limit(1)

    result = await db_session.execute(stmt)
    nearest_chunk = result.scalar_one_or_none()
    assert nearest_chunk is not None
    assert nearest_chunk.id == chunk.id

    # Cleanup
    await db_session.delete(doc)
    await db_session.commit()
