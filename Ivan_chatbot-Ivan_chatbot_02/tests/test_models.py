import uuid
import pytest
from sqlalchemy import select
from sqlalchemy.orm import selectinload
from app.db.models import DocumentModel, DocumentChunkModel, ConversationModel, MessageModel


@pytest.mark.asyncio
async def test_document_and_chunk_crud(db_session):
    """Test CRUD operations on DocumentModel and DocumentChunkModel with explicit relationship loading."""
    checksum = f"test_hash_{uuid.uuid4().hex[:8]}"
    doc = DocumentModel(
        name="Test Document",
        knowledge_base="SMAF 5x5",
        source_type="REASONING",
        scope_type="shared",
        checksum=checksum,
        doc_metadata={"author": "Test Author"}
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    chunk = DocumentChunkModel(
        document_id=doc.id,
        chunk_index=0,
        content="SMAF framework test content",
        section="Section 1",
        source_type="REASONING",
        scope_type="shared",
        token_count=10,
        content_type="text",
        chunk_metadata={"priority": "high"}
    )
    db_session.add(chunk)
    await db_session.commit()

    # Query back with selectinload for async safe relationship access
    res = await db_session.execute(
        select(DocumentModel).options(selectinload(DocumentModel.chunks)).where(DocumentModel.id == doc.id)
    )
    fetched_doc = res.scalar_one()
    assert fetched_doc.name == "Test Document"
    assert len(fetched_doc.chunks) == 1
    assert fetched_doc.chunks[0].content == "SMAF framework test content"

    # Cleanup
    await db_session.delete(doc)
    await db_session.commit()


@pytest.mark.asyncio
async def test_conversation_and_message_crud(db_session):
    """Test CRUD operations on ConversationModel and MessageModel with explicit relationship loading."""
    session_id = f"test_session_{uuid.uuid4().hex[:8]}"
    conv = ConversationModel(
        session_id=session_id,
        user_id="user_123",
        summary="Initial summary",
        current_topic="SMAF"
    )
    db_session.add(conv)
    await db_session.commit()
    await db_session.refresh(conv)

    msg = MessageModel(
        conversation_id=conv.id,
        role="user",
        content="What is SMAF 5x5?"
    )
    db_session.add(msg)
    await db_session.commit()

    # Query back with selectinload for async safe relationship access
    res = await db_session.execute(
        select(ConversationModel).options(selectinload(ConversationModel.messages)).where(ConversationModel.id == conv.id)
    )
    fetched_conv = res.scalar_one()
    assert fetched_conv.session_id == session_id
    assert len(fetched_conv.messages) == 1
    assert fetched_conv.messages[0].role == "user"

    # Cleanup
    await db_session.delete(conv)
    await db_session.commit()
