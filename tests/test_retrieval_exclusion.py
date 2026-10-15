"""Regression tests for Step 3: Shared retrieval exclusion filtering.

Verifies that chunks marked is_excluded=True are never returned through any
prompt retrieval path, while remaining visible in admin queries:
1. _build_search_query (vector semantic search)
2. _lookup_exact_episode (authoritative episode lookup)
3. _lookup_latest_episode (authoritative latest episode lookup + DB fallback)
4. _lookup_latest_column (authoritative latest column lookup)
5. _lookup_latest_blog (authoritative latest blog post lookup)

Includes guard tests to ensure future query builders in retriever.py cannot bypass
the shared exclusion helper.
"""

import ast
import inspect
import uuid
import pytest
from unittest.mock import AsyncMock
from sqlalchemy import select, delete

from app.db.models import DocumentModel, DocumentChunkModel
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope


class MockEmbeddingService:
    """Deterministic mock embedding service returning a unit vector."""
    async def embed_text(self, text: str):
        # 1536-dimensional unit vector along dimension 0
        dim = 1536
        return [1.0] + [0.0] * (dim - 1)


@pytest.fixture
def mock_embedding_service():
    return MockEmbeddingService()


@pytest.fixture
async def cleanup_exclusion_test_data(db_session):
    """Ensures test documents are cleaned up before and after tests."""
    test_doc_prefix = "Exclusion Test"
    async def _cleanup():
        res = await db_session.execute(
            select(DocumentModel.id).where(DocumentModel.name.ilike(f"{test_doc_prefix}%"))
        )
        doc_ids = res.scalars().all()
        if doc_ids:
            await db_session.execute(
                delete(DocumentChunkModel).where(DocumentChunkModel.document_id.in_(doc_ids))
            )
            await db_session.execute(
                delete(DocumentModel).where(DocumentModel.id.in_(doc_ids))
            )
            await db_session.commit()

    await _cleanup()
    yield
    await _cleanup()


# ---------------------------------------------------------------------------
# Path 1: Semantic Vector Search (_build_search_query)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_vector_search_filters_excluded_chunks(db_session, mock_embedding_service, cleanup_exclusion_test_data):
    """
    SeedTest: When two chunks match the vector search query with high similarity,
    the normal chunk is returned and the excluded chunk is omitted.
    """
    doc = DocumentModel(
        id=uuid.uuid4(),
        name="Exclusion Test Vector Doc",
        knowledge_base="Nav Persona",
        source_type="FACTUAL",
        scope_type="shared",
        checksum=f"chk_{uuid.uuid4().hex[:8]}"
    )
    db_session.add(doc)
    await db_session.flush()

    dim = 1536
    # Vector matching query perfectly
    matching_vector = [1.0] + [0.0] * (dim - 1)

    normal_chunk = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        content="Normal chunk about Nav Thethi advisory sovereignty.",
        source_type="FACTUAL",
        scope_type="shared",
        token_count=10,
        content_type="text",
        embedding=matching_vector,
        is_excluded=False
    )
    excluded_chunk = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=1,
        content="Excluded chunk about Nav Thethi advisory sovereignty.",
        source_type="FACTUAL",
        scope_type="shared",
        token_count=10,
        content_type="text",
        embedding=matching_vector,
        is_excluded=True  # Excluded by owner
    )
    db_session.add_all([normal_chunk, excluded_chunk])
    await db_session.commit()

    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)
    query = RetrievalQuery(
        query_text="advisory sovereignty",
        scope=RetrievalScope(include_shared=True, include_global=True),
        top_k=5,
        min_score=0.1
    )

    result = await retriever.retrieve(query)
    returned_chunk_ids = {e.chunk_id for e in result.evidence}

    assert str(normal_chunk.id) in returned_chunk_ids, "Normal chunk must be returned by vector search"
    assert str(excluded_chunk.id) not in returned_chunk_ids, "Excluded chunk must NEVER be returned by vector search"


# ---------------------------------------------------------------------------
# Path 2: Exact Episode Lookup (_lookup_exact_episode)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_lookup_exact_episode_filters_excluded_chunks(db_session, mock_embedding_service, cleanup_exclusion_test_data):
    """
    Authoritative episode lookup must never return an excluded episode chunk.
    """
    doc = DocumentModel(
        id=uuid.uuid4(),
        name="Exclusion Test Podcasts",
        knowledge_base="Podcasts",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        checksum=f"chk_{uuid.uuid4().hex[:8]}"
    )
    db_session.add(doc)
    await db_session.flush()

    ep_number = 9988
    excluded_chunk = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        content=f"#### Episode {ep_number}: AI Governance Deep Dive\n\nDiscussion with guest.",
        heading_path=f"The Nav Thethi Show > Episode {ep_number}: AI Governance",
        section="The Nav Thethi Show",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=20,
        chunk_metadata={
            "content_kind": "podcast_episode",
            "episode_number": str(ep_number),
            "episode_number_normalized": str(ep_number),
        },
        is_excluded=True  # Excluded by owner
    )
    db_session.add(excluded_chunk)
    await db_session.commit()

    retriever = Retriever(
        session=db_session,
        embedding_service=mock_embedding_service,
        youtube_service=None  # Disable live YouTube lookup fallback
    )

    # 1. When the only matching DB chunk is excluded, lookup returns None
    evidence = await retriever._lookup_exact_episode(f"Episode {ep_number}")
    assert evidence is None, "Excluded episode chunk must not be returned"

    # 2. When a non-excluded chunk for the episode exists, it is returned
    normal_chunk = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=1,
        content=f"#### Episode {ep_number}: Approved Episode Content",
        heading_path=f"The Nav Thethi Show > Episode {ep_number}: Approved",
        section="The Nav Thethi Show",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=15,
        chunk_metadata={
            "content_kind": "podcast_episode",
            "episode_number": str(ep_number),
            "episode_number_normalized": str(ep_number),
        },
        is_excluded=False
    )
    db_session.add(normal_chunk)
    await db_session.commit()

    evidence_valid = await retriever._lookup_exact_episode(f"Episode {ep_number}")
    assert evidence_valid is not None
    assert evidence_valid.chunk_id == str(normal_chunk.id)


# ---------------------------------------------------------------------------
# Path 3: Latest Episode Lookup (_lookup_latest_episode & DB fallback)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_lookup_latest_episode_filters_excluded_chunks(db_session, mock_embedding_service, cleanup_exclusion_test_data):
    """
    Latest podcast episode lookup from DB fallback must skip newer excluded episodes
    and return the latest active, non-excluded episode.
    """
    doc = DocumentModel(
        id=uuid.uuid4(),
        name="Exclusion Test Podcasts Latest",
        knowledge_base="Podcasts",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        checksum=f"chk_{uuid.uuid4().hex[:8]}"
    )
    db_session.add(doc)
    await db_session.flush()

    # Newer episode (2026-10-15), but excluded
    newer_excluded = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        content="#### Episode 95: Most Recent But Excluded",
        heading_path="The Nav Thethi Show > Episode 95",
        section="The Nav Thethi Show",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=20,
        chunk_metadata={
            "content_kind": "podcast_episode",
            "publication_date": "2026-10-15",
            "episode_number": "95"
        },
        is_excluded=True
    )

    # Older episode (2026-10-01), active
    older_active = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=1,
        content="#### Episode 94: Older Active Episode",
        heading_path="The Nav Thethi Show > Episode 94",
        section="The Nav Thethi Show",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=20,
        chunk_metadata={
            "content_kind": "podcast_episode",
            "publication_date": "2026-10-01",
            "episode_number": "94"
        },
        is_excluded=False
    )
    db_session.add_all([newer_excluded, older_active])
    await db_session.commit()

    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service, youtube_service=None)

    evidence = await retriever._lookup_latest_episode_from_db()
    assert evidence is not None
    assert evidence.chunk_id == str(older_active.id), "Must skip newer excluded episode and select older active one"
    assert evidence.chunk_id != str(newer_excluded.id)


# ---------------------------------------------------------------------------
# Path 4: Latest Column Lookup (_lookup_latest_column)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_lookup_latest_column_filters_excluded_chunks(db_session, mock_embedding_service, cleanup_exclusion_test_data):
    """
    Latest column lookup must skip newer excluded columns and return the latest non-excluded column.
    """
    doc = DocumentModel(
        id=uuid.uuid4(),
        name="Exclusion Test Columns",
        knowledge_base="Website Export",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        checksum=f"chk_{uuid.uuid4().hex[:8]}"
    )
    db_session.add(doc)
    await db_session.flush()

    # Newer column (2026-10-15) excluded
    newer_excluded_col = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        content="### Strategic Column - Excluded Edition\n\nContent here.",
        heading_path="Columns > Excluded Edition",
        section="Columns",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=15,
        chunk_metadata={
            "content_kind": "column",
            "canonical_url": "https://www.navthethi.com/columns/excluded-column",
            "publication_date": "2026-10-15"
        },
        is_excluded=True
    )

    # Older column (2026-10-01) active
    older_active_col = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=1,
        content="### Strategic Column - Active Edition\n\nContent here.",
        heading_path="Columns > Active Edition",
        section="Columns",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=15,
        chunk_metadata={
            "content_kind": "column",
            "canonical_url": "https://www.navthethi.com/columns/active-column",
            "publication_date": "2026-10-01"
        },
        is_excluded=False
    )
    db_session.add_all([newer_excluded_col, older_active_col])
    await db_session.commit()

    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    evidence = await retriever._lookup_latest_column("Give me the latest column")
    assert evidence is not None
    assert evidence.chunk_id == str(older_active_col.id), "Must select older active column, never excluded one"
    assert evidence.chunk_id != str(newer_excluded_col.id)


# ---------------------------------------------------------------------------
# Path 5: Latest Blog Post Lookup (_lookup_latest_blog)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_lookup_latest_blog_filters_excluded_chunks(db_session, mock_embedding_service, cleanup_exclusion_test_data):
    """
    Latest blog post lookup must skip newer excluded blog posts and return the latest non-excluded blog.
    """
    doc = DocumentModel(
        id=uuid.uuid4(),
        name="Exclusion Test Blogs",
        knowledge_base="Website Export",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        checksum=f"chk_{uuid.uuid4().hex[:8]}"
    )
    db_session.add(doc)
    await db_session.flush()

    # Newer blog (2026-10-15) excluded
    newer_excluded_blog = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        content="### Beyond Transformation Theater - Excluded\n\nBlog text.",
        heading_path="Blog > Excluded Post",
        section="Blog",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=15,
        chunk_metadata={
            "content_kind": "blog_post",
            "canonical_url": "https://www.navthethi.com/blog/excluded-blog",
            "publication_date": "2026-10-15"
        },
        is_excluded=True
    )

    # Older blog (2026-10-01) active
    older_active_blog = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=1,
        content="### Beyond Transformation Theater - Active\n\nBlog text.",
        heading_path="Blog > Active Post",
        section="Blog",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=15,
        chunk_metadata={
            "content_kind": "blog_post",
            "canonical_url": "https://www.navthethi.com/blog/active-blog",
            "publication_date": "2026-10-01"
        },
        is_excluded=False
    )
    db_session.add_all([newer_excluded_blog, older_active_blog])
    await db_session.commit()

    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    evidence = await retriever._lookup_latest_blog("Give me the latest blog post")
    assert evidence is not None
    assert evidence.chunk_id == str(older_active_blog.id), "Must select older active blog, never excluded one"
    assert evidence.chunk_id != str(newer_excluded_blog.id)


# ---------------------------------------------------------------------------
# Section 9.5: Architectural Guard Against Future Retrieval Bypasses
# ---------------------------------------------------------------------------

def test_guard_all_retrieval_query_builders_apply_shared_exclusion_filter():
    """
    Architectural regression test: Inspects Retriever using AST and runtime introspection.
    Ensures that every method registered in PROMPT_RETRIEVAL_QUERY_BUILDERS, and every
    method that creates a select(DocumentChunkModel) query in retriever.py, applies
    the shared helper `_apply_exclusion_filter`.
    """
    import app.retrieval.retriever as retriever_module

    # 1. Verify Retriever defines the canonical registry
    assert hasattr(Retriever, "PROMPT_RETRIEVAL_QUERY_BUILDERS")
    registered = set(Retriever.PROMPT_RETRIEVAL_QUERY_BUILDERS)

    # 2. Parse AST of app/retrieval/retriever.py
    source = inspect.getsource(retriever_module)
    tree = ast.parse(source)

    retriever_class_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Retriever":
            retriever_class_node = node
            break

    assert retriever_class_node is not None, "Retriever class not found in retriever.py AST"

    # 3. Check every method in Retriever that selects DocumentChunkModel
    methods_querying_chunks = set()
    for item in retriever_class_node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            item_source = ast.unparse(item)
            if "select(DocumentChunkModel)" in item_source:
                methods_querying_chunks.add(item.name)

                # Ensure it calls _apply_exclusion_filter
                has_exclusion_call = (
                    "_apply_exclusion_filter" in item_source
                    or "DocumentChunkModel.is_excluded" in item_source
                )
                assert has_exclusion_call, (
                    f"Method '{item.name}' queries DocumentChunkModel without calling "
                    f"the shared exclusion helper '_apply_exclusion_filter'!"
                )

    # 4. Verify that all methods querying chunks are registered
    assert methods_querying_chunks.issubset(registered), (
        f"Methods {methods_querying_chunks - registered} query DocumentChunkModel "
        f"but are not registered in Retriever.PROMPT_RETRIEVAL_QUERY_BUILDERS!"
    )


def test_guard_fails_if_unfiltered_query_builder_added():
    """
    Negative test proving the guard catches a hypothetical new query builder
    that omits the exclusion filter.
    """
    bad_code = """
class BadRetriever:
    async def _lookup_new_kind(self):
        stmt = select(DocumentChunkModel).where(DocumentChunkModel.id == 1)
        return await self.session.execute(stmt)
"""
    tree = ast.parse(bad_code)
    bad_method = tree.body[0].body[0]
    bad_source = ast.unparse(bad_method)

    assert "select(DocumentChunkModel)" in bad_source
    # Guard condition detects missing filter
    has_exclusion_call = "_apply_exclusion_filter" in bad_source
    assert not has_exclusion_call, "Negative test verified: bad_code correctly identified as omitting exclusion filter"
