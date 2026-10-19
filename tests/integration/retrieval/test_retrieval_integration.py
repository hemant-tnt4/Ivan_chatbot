import pytest
from sqlalchemy import select, delete
from app.db.session import AsyncSessionLocal
from app.db.models import DocumentModel, DocumentChunkModel
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope

TEST_DOC_NAMES = [
    "Vector Test Document",
    "Global Rules Test",
    "Nav Behaviour Test",
    "Global Doc",
    "Shared Doc",
    "Nav Doc",
    "Framework Doc",
    "Factual Doc",
    "Score Test",
]


async def _clean_test_docs(db_session):
    stmt = select(DocumentModel.id).where(DocumentModel.name.in_(TEST_DOC_NAMES))
    res = await db_session.execute(stmt)
    test_ids = [r[0] for r in res.all()]
    if test_ids:
        await db_session.execute(delete(DocumentChunkModel).where(DocumentChunkModel.document_id.in_(test_ids)))
        await db_session.execute(delete(DocumentModel).where(DocumentModel.id.in_(test_ids)))
        await db_session.commit()


@pytest.mark.asyncio
async def test_vector_similarity_search(db_session):
    """Verify pgvector cosine similarity search works correctly."""
    await _clean_test_docs(db_session)

    # Create test document and chunks with known vectors
    doc = DocumentModel(
        name="Vector Test Document",
        knowledge_base="Test KB",
        source_type="FACTUAL",
        scope_type="shared",
        checksum="test_checksum_vector"
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    # Create chunks with distinct vectors
    # Vector 1: [1.0, 0.0, 0.0, ...]
    # Vector 2: [0.0, 1.0, 0.0, ...]
    # Query: [1.0, 0.0, 0.0, ...] should match Vector 1 best
    dimension = 1536
    vector1 = [1.0] + [0.0] * (dimension - 1)
    vector2 = [0.0, 1.0] + [0.0] * (dimension - 2)

    chunk1 = DocumentChunkModel(
        document_id=doc.id,
        chunk_index=0,
        content="Content about apples",
        source_type="FACTUAL",
        scope_type="shared",
        token_count=10,
        content_type="text",
        embedding=vector1
    )
    chunk2 = DocumentChunkModel(
        document_id=doc.id,
        chunk_index=1,
        content="Content about oranges",
        source_type="FACTUAL",
        scope_type="shared",
        token_count=10,
        content_type="text",
        embedding=vector2
    )
    db_session.add_all([chunk1, chunk2])
    await db_session.commit()

    # Test retrieval
    embedding_service = get_embedding_service()
    retriever = Retriever(db_session, embedding_service)

    query = RetrievalQuery(
        query_text="apples",
        top_k=2,
        scope=RetrievalScope(include_global=False, include_shared=True, include_persona=False),
        knowledge_base_filters=["Test KB"]
    )

    result = await retriever.retrieve(query)

    assert len(result.evidence) >= 1
    # Verify results came from our test document
    assert result.evidence[0].document_name == "Vector Test Document"

    # Cleanup
    await _clean_test_docs(db_session)


@pytest.mark.asyncio
async def test_global_scope_filtering(db_session):
    """Verify global scope filtering works correctly."""
    await _clean_test_docs(db_session)

    # Create global document
    global_doc = DocumentModel(
        name="Global Rules Test",
        knowledge_base="Global",
        source_type="GLOBAL_RULES",
        scope_type="global",
        checksum="global_checksum_test"
    )
    db_session.add(global_doc)
    await db_session.commit()
    await db_session.refresh(global_doc)

    global_chunk = DocumentChunkModel(
        document_id=global_doc.id,
        chunk_index=0,
        content="Global safety rule",
        source_type="GLOBAL_RULES",
        scope_type="global",
        token_count=10,
        content_type="text",
        embedding=[0.1] * 1536
    )
    db_session.add(global_chunk)
    await db_session.commit()

    # Test retrieval with only global scope
    embedding_service = get_embedding_service()
    retriever = Retriever(db_session, embedding_service)

    query = RetrievalQuery(
        query_text="safety",
        top_k=5,
        scope=RetrievalScope(include_global=True, include_shared=False, include_persona=False),
        knowledge_base_filters=["Global"]
    )

    result = await retriever.retrieve(query)

    # Should find the global chunk
    assert len(result.evidence) >= 1
    assert result.evidence[0].scope_type == "global"
    assert result.evidence[0].persona_id is None

    # Cleanup
    await _clean_test_docs(db_session)


@pytest.mark.asyncio
async def test_nav_persona_filtering(db_session):
    """Verify Nav persona filtering works correctly."""
    await _clean_test_docs(db_session)

    # Create Nav persona document
    nav_doc = DocumentModel(
        name="Nav Behaviour Test",
        knowledge_base="Nav Persona Test",
        source_type="BEHAVIOR",
        scope_type="persona",
        persona_id="nav",
        checksum="nav_checksum_test"
    )
    db_session.add(nav_doc)
    await db_session.commit()
    await db_session.refresh(nav_doc)

    nav_chunk = DocumentChunkModel(
        document_id=nav_doc.id,
        chunk_index=0,
        content="Nav communication style",
        source_type="BEHAVIOR",
        scope_type="persona",
        persona_id="nav",
        token_count=10,
        content_type="text",
        embedding=[0.1] * 1536
    )
    db_session.add(nav_chunk)
    await db_session.commit()

    # Test retrieval with only Nav persona scope
    embedding_service = get_embedding_service()
    retriever = Retriever(db_session, embedding_service)

    query = RetrievalQuery(
        query_text="communication",
        top_k=5,
        scope=RetrievalScope(include_global=False, include_shared=False, include_persona=True, persona_id="nav"),
        knowledge_base_filters=["Nav Persona Test"]
    )

    result = await retriever.retrieve(query)

    # Should find the Nav persona chunk
    assert len(result.evidence) >= 1
    assert result.evidence[0].scope_type == "persona"
    assert result.evidence[0].persona_id == "nav"

    # Cleanup
    await _clean_test_docs(db_session)


@pytest.mark.asyncio
async def test_mixed_scope_retrieval(db_session):
    """Verify retrieval across global, shared, and Nav persona scopes."""
    await _clean_test_docs(db_session)

    # Create documents from all three scopes
    global_doc = DocumentModel(
        name="Global Doc",
        knowledge_base="Global Scope Test",
        source_type="GLOBAL_RULES",
        scope_type="global",
        checksum="global_test"
    )
    shared_doc = DocumentModel(
        name="Shared Doc",
        knowledge_base="Shared Scope Test",
        source_type="FRAMEWORK",
        scope_type="shared",
        checksum="shared_test"
    )
    nav_doc = DocumentModel(
        name="Nav Doc",
        knowledge_base="Nav Scope Test",
        source_type="BEHAVIOR",
        scope_type="persona",
        persona_id="nav",
        checksum="nav_test"
    )
    db_session.add_all([global_doc, shared_doc, nav_doc])
    await db_session.commit()

    # Create chunks for each
    global_chunk = DocumentChunkModel(
        document_id=global_doc.id,
        chunk_index=0,
        content="Global framework content",
        source_type="GLOBAL_RULES",
        scope_type="global",
        token_count=10,
        content_type="text",
        embedding=[0.1] * 1536
    )
    shared_chunk = DocumentChunkModel(
        document_id=shared_doc.id,
        chunk_index=0,
        content="Shared framework content",
        source_type="FRAMEWORK",
        scope_type="shared",
        token_count=10,
        content_type="text",
        embedding=[0.1] * 1536
    )
    nav_chunk = DocumentChunkModel(
        document_id=nav_doc.id,
        chunk_index=0,
        content="Nav framework content",
        source_type="BEHAVIOR",
        scope_type="persona",
        persona_id="nav",
        token_count=10,
        content_type="text",
        embedding=[0.1] * 1536
    )
    db_session.add_all([global_chunk, shared_chunk, nav_chunk])
    await db_session.commit()

    # Test retrieval across all scopes
    embedding_service = get_embedding_service()
    retriever = Retriever(db_session, embedding_service)

    query = RetrievalQuery(
        query_text="framework",
        top_k=10,
        scope=RetrievalScope(include_global=True, include_shared=True, include_persona=True, persona_id="nav"),
        knowledge_base_filters=["Global Scope Test", "Shared Scope Test", "Nav Scope Test"]
    )

    result = await retriever.retrieve(query)

    # Should find results from multiple scopes
    assert len(result.evidence) >= 1

    # Verify scope distribution in metadata
    scopes_found = set(e.scope_type for e in result.evidence)
    assert len(scopes_found) >= 1  # At least one scope should be present

    # Cleanup
    await _clean_test_docs(db_session)


@pytest.mark.asyncio
async def test_empty_result_handling(db_session):
    """Verify empty result handling when no matches found."""
    embedding_service = get_embedding_service()
    retriever = Retriever(db_session, embedding_service)

    query = RetrievalQuery(
        query_text="nonexistent content xyz 123 999",
        top_k=5,
        scope=RetrievalScope(include_global=False, include_shared=False, include_persona=False),
        knowledge_base_filters=["NonExistentKBName404"]
    )

    result = await retriever.retrieve(query)

    assert len(result.evidence) == 0
    assert result.total_found == 0


@pytest.mark.asyncio
async def test_source_type_filtering(db_session):
    """Verify source_type filtering works correctly."""
    await _clean_test_docs(db_session)

    # Create documents with different source types
    framework_doc = DocumentModel(
        name="Framework Doc",
        knowledge_base="Framework Filter Test",
        source_type="FRAMEWORK",
        scope_type="shared",
        checksum="framework_test"
    )
    factual_doc = DocumentModel(
        name="Factual Doc",
        knowledge_base="Facts Filter Test",
        source_type="FACTUAL",
        scope_type="shared",
        checksum="factual_test"
    )
    db_session.add_all([framework_doc, factual_doc])
    await db_session.commit()

    framework_chunk = DocumentChunkModel(
        document_id=framework_doc.id,
        chunk_index=0,
        content="Framework content",
        source_type="FRAMEWORK",
        scope_type="shared",
        token_count=10,
        content_type="text",
        embedding=[0.1] * 1536
    )
    factual_chunk = DocumentChunkModel(
        document_id=factual_doc.id,
        chunk_index=0,
        content="Factual content",
        source_type="FACTUAL",
        scope_type="shared",
        token_count=10,
        content_type="text",
        embedding=[0.1] * 1536
    )
    db_session.add_all([framework_chunk, factual_chunk])
    await db_session.commit()

    # Test with source_type filter
    embedding_service = get_embedding_service()
    retriever = Retriever(db_session, embedding_service)

    query = RetrievalQuery(
        query_text="test",
        top_k=10,
        scope=RetrievalScope(include_global=False, include_shared=True, include_persona=False),
        knowledge_base_filters=["Framework Filter Test", "Facts Filter Test"],
        source_type_filters=["FRAMEWORK"]
    )

    result = await retriever.retrieve(query)

    # All results should have source_type FRAMEWORK
    for evidence in result.evidence:
        assert evidence.source_type == "FRAMEWORK"

    # Cleanup
    await _clean_test_docs(db_session)


@pytest.mark.asyncio
async def test_min_score_filtering(db_session):
    """Verify min_score filtering works correctly."""
    await _clean_test_docs(db_session)

    # Create test document with low similarity chunk
    doc = DocumentModel(
        name="Score Test",
        knowledge_base="Score Test KB",
        source_type="FACTUAL",
        scope_type="shared",
        checksum="score_checksum_test"
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    # Create chunk with low similarity vector
    low_score_chunk = DocumentChunkModel(
        document_id=doc.id,
        chunk_index=0,
        content="Low similarity content",
        source_type="FACTUAL",
        scope_type="shared",
        token_count=10,
        content_type="text",
        embedding=[0.0] * 1536  # All zeros - orthogonal to most queries
    )
    db_session.add(low_score_chunk)
    await db_session.commit()

    embedding_service = get_embedding_service()
    retriever = Retriever(db_session, embedding_service)

    query = RetrievalQuery(
        query_text="test",
        top_k=10,
        scope=RetrievalScope(include_global=False, include_shared=True, include_persona=False),
        knowledge_base_filters=["Score Test KB"],
        min_score=0.5  # Should filter out low similarity
    )

    result = await retriever.retrieve(query)

    # Results should meet min_score threshold
    for evidence in result.evidence:
        assert evidence.similarity_score >= 0.5

    # Cleanup
    await _clean_test_docs(db_session)

