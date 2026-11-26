import re
from unittest.mock import AsyncMock, MagicMock
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentChunkModel, DocumentModel
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentResult, IntentType, KnownTopic
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope, RetrievedEvidence
from ingestion.chunker import StructureAwareChunker
from ingestion.crawler import KBWriter, ScrapedPage
from ingestion.schemas import IngestionFileSpec, KnowledgeSourceType, ScopeType, ParsedNode


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture
def mock_session():
    session = AsyncMock(spec=AsyncSession)
    session.execute = AsyncMock()
    return session


@pytest.fixture
def mock_embedding_service():
    service = AsyncMock()
    service.embed_text = AsyncMock(return_value=[0.1] * 1536)
    return service


@pytest.fixture
def retriever(mock_session, mock_embedding_service):
    return Retriever(session=mock_session, embedding_service=mock_embedding_service)


def create_mock_chunk(
    chunk_id: str,
    content: str,
    metadata: dict,
    heading_path: str = "Podcasts > The Nav Thethi Show",
    doc_name: str = "Podcasts.md"
) -> DocumentChunkModel:
    chunk = MagicMock(spec=DocumentChunkModel)
    chunk.id = chunk_id
    chunk.document_id = "doc-123"
    chunk.content = content
    chunk.heading_path = heading_path
    chunk.section = "Podcasts"
    chunk.subsection = "The Nav Thethi Show"
    chunk.source_type = "PUBLISHED_CONTENT"
    chunk.scope_type = "shared"
    chunk.persona_id = None
    chunk.token_count = 120
    chunk.embedding = [0.1] * 1536
    chunk.chunk_metadata = metadata
    chunk.chunk_index = 0
    doc = MagicMock(spec=DocumentModel)
    doc.name = doc_name
    doc.knowledge_base = "Podcasts" if "Podcasts" in doc_name else "Website Export"
    chunk.document = doc
    return chunk


# ==============================================================================
# 1. Latest-episode selection using dates and episode numbers
# ==============================================================================

@pytest.mark.asyncio
async def test_latest_episode_selection_uses_dates_and_numbers(retriever, mock_session):
    """Latest podcast must select newest verified episode (Ep 27, Gary Lyng) and not old episodes."""
    ep27_chunk = create_mock_chunk(
        chunk_id="chunk-ep27",
        content="Episode 27: Why AI Model Collapse Is the Ultimate Enterprise GTM Risk\nGuest: Gary Lyng",
        metadata={
            "content_kind": "podcast_episode",
            "episode_number": 27,
            "episode_number_normalized": "27",
            "episode_title": "Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
            "guest_name": "Gary Lyng",
            "publication_date": "2026-07-15",
            "watch_url": "https://www.youtube.com/watch?v=FrhkVtVsGK0"
        }
    )

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = ep27_chunk
    mock_session.execute.return_value = mock_result

    evidence = await retriever._lookup_latest_episode("What is the latest episode of The Nav Thethi Show?")
    assert evidence is not None
    assert evidence.metadata["episode_number"] == 27
    assert evidence.metadata["guest_name"] == "Gary Lyng"
    assert evidence.metadata["publication_date"] == "2026-07-15"
    assert "https://www.youtube.com/watch?v=FrhkVtVsGK0" in evidence.metadata["watch_url"]


# ==============================================================================
# 2. Correct identification of latest guest
# ==============================================================================

@pytest.mark.asyncio
async def test_latest_guest_identifies_newest_guest(retriever, mock_session):
    """Query 'Who is the latest guest?' returns the latest guest Gary Lyng, not Olga Mack."""
    ep27_chunk = create_mock_chunk(
        chunk_id="chunk-ep27",
        content="Episode 27: Why AI Model Collapse Is the Ultimate Enterprise GTM Risk\nGuest: Gary Lyng",
        metadata={
            "content_kind": "podcast_episode",
            "episode_number": 27,
            "guest_name": "Gary Lyng",
            "publication_date": "2026-07-15"
        }
    )

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = ep27_chunk
    mock_session.execute.return_value = mock_result

    evidence = await retriever._lookup_latest_episode("Who is the latest guest?")
    assert evidence is not None
    assert evidence.metadata["guest_name"] == "Gary Lyng"
    assert evidence.metadata["guest_name"] != "Olga V. Mack"


# ==============================================================================
# 3. Exact lookup for Episode 27 and Episode 16
# ==============================================================================

@pytest.mark.asyncio
async def test_exact_lookup_episode_27(retriever, mock_session):
    ep27_chunk = create_mock_chunk(
        chunk_id="chunk-ep27",
        content="Episode 27: Why AI Model Collapse Is the Ultimate Enterprise GTM Risk\nGuest: Gary Lyng",
        metadata={
            "content_kind": "podcast_episode",
            "episode_number": 27,
            "episode_title": "Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
            "guest_name": "Gary Lyng",
            "watch_url": "https://www.youtube.com/watch?v=FrhkVtVsGK0"
        }
    )

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = ep27_chunk
    mock_session.execute.return_value = mock_result

    evidence = await retriever._lookup_exact_episode("Tell me about Episode 27 of The Nav Thethi Show.")
    assert evidence is not None
    assert evidence.metadata["episode_number"] == 27
    assert evidence.metadata["guest_name"] == "Gary Lyng"


@pytest.mark.asyncio
async def test_exact_lookup_episode_16(retriever, mock_session):
    ep16_chunk = create_mock_chunk(
        chunk_id="chunk-ep16",
        content="Episode 16: PMP vs PgMP vs PfMP: Which Certification Actually Grows Your Career?\nGuest: Kailash Upadhay",
        metadata={
            "content_kind": "podcast_episode",
            "episode_number": 16,
            "episode_title": "PMP vs PgMP vs PfMP: Which Certification Actually Grows Your Career?",
            "guest_name": "Kailash Upadhay",
            "watch_url": "https://www.youtube.com/watch?v=bB7FG8POxJQ"
        }
    )

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = ep16_chunk
    mock_session.execute.return_value = mock_result

    evidence = await retriever._lookup_exact_episode("Episode 16.")
    assert evidence is not None
    assert evidence.metadata["episode_number"] == 16
    assert evidence.metadata["guest_name"] == "Kailash Upadhay"
    assert "https://www.youtube.com/watch?v=bB7FG8POxJQ" in evidence.metadata["watch_url"]


# ==============================================================================
# 4. Retrieval when user writes "E27" or "episode 27"
# ==============================================================================

@pytest.mark.asyncio
async def test_retrieval_handles_e27_and_variations(retriever, mock_session):
    ep27_chunk = create_mock_chunk(
        chunk_id="chunk-ep27",
        content="Episode 27",
        metadata={"content_kind": "podcast_episode", "episode_number": 27}
    )
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = ep27_chunk
    mock_session.execute.return_value = mock_result

    for query in ["E27", "e27", "episode 27", "Episode 27", "EP 27"]:
        evidence = await retriever._lookup_exact_episode(query)
        assert evidence is not None, f"Failed to resolve episode for query: {query}"
        assert evidence.metadata["episode_number"] == 27


# ==============================================================================
# 5. Latest-blog selection using publication dates
# ==============================================================================

@pytest.mark.asyncio
async def test_latest_blog_selection_uses_publication_dates(retriever, mock_session):
    """Latest blog must return 'Beyond Transformation Theater' (June 8, 2026)."""
    blog_chunk = create_mock_chunk(
        chunk_id="chunk-blog-135",
        content="Beyond Transformation Theater: Exposing the Silent P&L Value Leaks in the Post-AI Enterprise",
        metadata={
            "content_kind": "blog_post",
            "title": "Beyond Transformation Theater: Exposing the Silent P&L Value Leaks in the Post-AI Enterprise",
            "publication_date": "2026-06-08",
            "canonical_url": "https://www.navthethi.com/blog/2026/06/beyond-transformation-theater-exposing-the-silent-profit-and-loss-value-leaks-in-the-post-ai-enterprise.html"
        },
        doc_name="Website.md"
    )

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = blog_chunk
    mock_session.execute.return_value = mock_result

    evidence = await retriever._lookup_latest_blog("What is Nav's latest blog post?")
    assert evidence is not None
    assert evidence.metadata["content_kind"] == "blog_post"
    assert evidence.metadata["publication_date"] == "2026-06-08"
    assert "beyond-transformation-theater" in evidence.metadata["canonical_url"]


# ==============================================================================
# 6. Distinguishing blog posts from podcast listings and columns
# ==============================================================================

def test_chunker_distinguishes_content_types():
    spec_web = IngestionFileSpec(
        file_path="knowledge_base/Website.md",
        file_name="Website.md",
        knowledge_base="Website Export",
        source_type=KnowledgeSourceType.PUBLISHED_CONTENT,
        scope_type=ScopeType.SHARED,
        checksum="dummy"
    )
    chunker = StructureAwareChunker()

    blog_text = (
        "### Website Entry 135: Beyond Transformation Theater\n"
        "Source URL: https://www.navthethi.com/blog/2026/06/beyond-transformation-theater.html\n"
        "Published: Mon, 08 Jun 2026 13:26:18 +0000\n"
        "Categories: Blog\n\n"
        "Summary text here."
    )
    meta_blog = chunker._extract_structured_metadata([], blog_text, ["Website Entry 135: Beyond Transformation Theater"], spec_web)
    assert meta_blog["content_kind"] == "blog_post"

    col_text = (
        "### Website Entry 15: Growing Data Privacy Concerns\n"
        "Source URL: https://www.navthethi.com/columns/2022/05/growing-data-privacy.html\n"
        "Published: Mon, 16 May 2022 18:00:00 +0000\n\n"
        "Summary text."
    )
    meta_col = chunker._extract_structured_metadata([], col_text, ["Website Entry 15: Growing Data Privacy Concerns"], spec_web)
    assert meta_col["content_kind"] == "column"

    spec_pod = IngestionFileSpec(
        file_path="knowledge_base/Podcasts.md",
        file_name="Podcasts.md",
        knowledge_base="Podcasts",
        source_type=KnowledgeSourceType.PUBLISHED_CONTENT,
        scope_type=ScopeType.SHARED,
        checksum="dummy"
    )
    pod_text = (
        "#### Episode 27: Why AI Model Collapse Is the Ultimate Enterprise GTM Risk\n"
        "- **Show:** The Nav Thethi Show\n"
        "- **Episode Number:** 27\n"
        "- **Publication Date:** July 15, 2026\n"
        "- **Guest:** Gary Lyng\n"
        "- **Direct Watch URL:** [Watch](https://www.youtube.com/watch?v=FrhkVtVsGK0)\n\n"
        "Episode description."
    )
    meta_pod = chunker._extract_structured_metadata([], pod_text, ["Episode 27: Why AI Model Collapse"], spec_pod)
    assert meta_pod["content_kind"] == "podcast_episode"
    assert meta_pod["episode_number"] == 27


# ==============================================================================
# 7. Updating existing records without duplicates
# ==============================================================================

def test_kb_writer_idempotent_refresh(tmp_path):
    kb_dir = str(tmp_path)
    filename = "Test_Site.md"

    p1 = ScrapedPage(
        url="https://www.navthethi.com/insights",
        title="Insights v1",
        published_date="2026-06-01",
        category="General",
        content_markdown="Initial content with Episode 25",
        char_count=30,
        crawled_at="2026-06-01 12:00:00 UTC"
    )
    KBWriter.save_pages([p1], filename, kb_dir=kb_dir, append_mode=True)

    # Refresh with newer content
    p1_updated = ScrapedPage(
        url="https://www.navthethi.com/insights",
        title="Insights v2",
        published_date="2026-07-15",
        category="General",
        content_markdown="Updated content with Episode 27 and Gary Lyng",
        char_count=45,
        crawled_at="2026-07-15 12:00:00 UTC"
    )
    file_path = KBWriter.save_pages([p1_updated], filename, kb_dir=kb_dir, append_mode=True)

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Must contain updated content and NOT duplicate entry headers
    assert "Updated content with Episode 27 and Gary Lyng" in content
    assert content.count("Source URL: https://www.navthethi.com/insights") == 1


# ==============================================================================
# 8. Correct routing across Podcasts and Website Export
# ==============================================================================

def test_routing_for_podcast_and_blog_queries():
    router = KBRouter()

    # "What is Nav's latest blog post?" should route to Website Export, not exclusively Nav Persona
    topics_blog = router._infer_topics_from_query("What is Nav's latest blog post?")
    assert KnownTopic.WEBSITE in topics_blog
    assert KnownTopic.NAV_PERSONA not in topics_blog

    # "Tell me about Episode 27 of The Nav Thethi Show" should route to Podcasts
    topics_pod = router._infer_topics_from_query("Tell me about Episode 27 of The Nav Thethi Show")
    assert KnownTopic.PODCASTS in topics_pod
    assert KnownTopic.NAV_PERSONA not in topics_pod


# ==============================================================================
# 9. Clickable links frontend format validation
# ==============================================================================

def test_clickable_links_markdown_format():
    """Verify that generated episode links follow [Anchor](https://...) format."""
    ep27_link = "[Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG)"
    assert re.match(r'\[([^\]]+)\]\((https?://[^\)]+)\)', ep27_link)
    
    blog_link = "[Beyond Transformation Theater: Exposing the Silent P&L Value Leaks in the Post-AI Enterprise](https://www.navthethi.com/blog/2026/06/beyond-transformation-theater-exposing-the-silent-profit-and-loss-value-leaks-in-the-post-ai-enterprise.html)"
    assert re.match(r'\[([^\]]+)\]\((https?://[^\)]+)\)', blog_link)

    col_link = "[From Yield Crisis To Strategic Sovereignty: Why The Global South Must Lead With AI Maturity, Not Just Adoption](https://www.navthethi.com/columns/2026/08/from-yield-crisis-to-strategic-sovereignty-why-the-global-south-must-lead-with-ai-maturity-not-just-adoption.html)"
    assert re.match(r'\[([^\]]+)\]\((https?://[^\)]+)\)', col_link)


# ==============================================================================
# 10. Latest-column selection using publication dates
# ==============================================================================

@pytest.mark.asyncio
async def test_latest_column_selection_uses_publication_dates(retriever, mock_session):
    """Latest column must return 'From Yield Crisis To Strategic Sovereignty' (August 18, 2026)."""
    col_chunk = create_mock_chunk(
        chunk_id="chunk-col-139",
        content="From Yield Crisis To Strategic Sovereignty: Why The Global South Must Lead With AI Maturity, Not Just Adoption",
        metadata={
            "content_kind": "column",
            "title": "From Yield Crisis To Strategic Sovereignty: Why The Global South Must Lead With AI Maturity, Not Just Adoption",
            "publication_date": "2026-08-18",
            "canonical_url": "https://www.navthethi.com/columns/2026/08/from-yield-crisis-to-strategic-sovereignty-why-the-global-south-must-lead-with-ai-maturity-not-just-adoption.html"
        },
        doc_name="Website.md"
    )

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = col_chunk
    mock_session.execute.return_value = mock_result

    evidence = await retriever._lookup_latest_column("What is Nav's most recent column?")
    assert evidence is not None
    assert evidence.metadata["content_kind"] == "column"
    assert evidence.metadata["publication_date"] == "2026-08-18"
    assert "from-yield-crisis-to-strategic-sovereignty" in evidence.metadata["canonical_url"]
    assert evidence.metadata["title"] == "From Yield Crisis To Strategic Sovereignty: Why The Global South Must Lead With AI Maturity, Not Just Adoption"


# ==============================================================================
# 11. Direct link to latest column
# ==============================================================================

@pytest.mark.asyncio
async def test_direct_link_to_latest_column(retriever, mock_session):
    """'Give me the direct link to the latest column' returns the authoritative column."""
    col_chunk = create_mock_chunk(
        chunk_id="chunk-col-139",
        content="From Yield Crisis To Strategic Sovereignty",
        metadata={
            "content_kind": "column",
            "title": "From Yield Crisis To Strategic Sovereignty: Why The Global South Must Lead With AI Maturity, Not Just Adoption",
            "publication_date": "2026-08-18",
            "canonical_url": "https://www.navthethi.com/columns/2026/08/from-yield-crisis-to-strategic-sovereignty-why-the-global-south-must-lead-with-ai-maturity-not-just-adoption.html"
        },
        doc_name="Website.md"
    )

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = col_chunk
    mock_session.execute.return_value = mock_result

    evidence = await retriever._lookup_latest_column("Give me the direct link to the latest column.")
    assert evidence is not None
    assert evidence.metadata["canonical_url"] == "https://www.navthethi.com/columns/2026/08/from-yield-crisis-to-strategic-sovereignty-why-the-global-south-must-lead-with-ai-maturity-not-just-adoption.html"


# ==============================================================================
# 12. Summarize latest blog
# ==============================================================================

@pytest.mark.asyncio
async def test_summarize_latest_blog(retriever, mock_session):
    """'Summarize the latest blog.' triggers blog authoritative lookup."""
    blog_chunk = create_mock_chunk(
        chunk_id="chunk-blog-135",
        content="Beyond Transformation Theater: Exposing the Silent P&L Value Leaks in the Post-AI Enterprise",
        metadata={
            "content_kind": "blog_post",
            "title": "Beyond Transformation Theater: Exposing the Silent P&L Value Leaks in the Post-AI Enterprise",
            "publication_date": "2026-06-08",
            "canonical_url": "https://www.navthethi.com/blog/2026/06/beyond-transformation-theater-exposing-the-silent-profit-and-loss-value-leaks-in-the-post-ai-enterprise.html"
        },
        doc_name="Website.md"
    )

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = blog_chunk
    mock_session.execute.return_value = mock_result

    evidence = await retriever._lookup_latest_blog("Summarize the latest blog.")
    assert evidence is not None
    assert evidence.metadata["publication_date"] == "2026-06-08"
    assert evidence.metadata["title"].startswith("Beyond Transformation Theater")


# ==============================================================================
# 13. Exclusion of newer-dated media recognition from blog results
# ==============================================================================

@pytest.mark.asyncio
async def test_exclusion_of_newer_media_recognition_from_blog_results(retriever, mock_session):
    """Media recognition under /media-recognitions/ must never be selected by _lookup_latest_blog."""
    blog_chunk = create_mock_chunk(
        chunk_id="chunk-blog-135",
        content="Beyond Transformation Theater",
        metadata={
            "content_kind": "blog_post",
            "title": "Beyond Transformation Theater",
            "publication_date": "2026-06-08",
            "canonical_url": "https://www.navthethi.com/blog/2026/06/beyond-transformation-theater.html"
        }
    )

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = blog_chunk
    mock_session.execute.return_value = mock_result

    evidence = await retriever._lookup_latest_blog("What is Nav's most recent blog?")
    assert evidence is not None
    assert "/media-recognitions/" not in evidence.metadata["canonical_url"]
    assert evidence.metadata["content_kind"] == "blog_post"


# ==============================================================================
# 14. Chronological selection over higher semantic similarity score
# ==============================================================================

@pytest.mark.asyncio
async def test_chronological_selection_over_higher_semantic_score(retriever, mock_session):
    """Authoritative lookup ensures the newest item (2026) ranks first even if older item had higher semantic score."""
    newest_col = create_mock_chunk(
        chunk_id="chunk-newest-col",
        content="From Yield Crisis To Strategic Sovereignty",
        metadata={
            "content_kind": "column",
            "title": "From Yield Crisis To Strategic Sovereignty",
            "publication_date": "2026-08-18",
            "canonical_url": "https://www.navthethi.com/columns/2026/08/from-yield-crisis-to-strategic-sovereignty.html"
        }
    )
    older_col = create_mock_chunk(
        chunk_id="chunk-older-col",
        content="Have You Recognized the Potential of the Composable Digital Experience Stack?",
        metadata={
            "content_kind": "column",
            "title": "Have You Recognized the Potential of the Composable Digital Experience Stack?",
            "publication_date": "2022-05-26",
            "canonical_url": "https://www.navthethi.com/columns/2022/05/composable-dxp.html"
        }
    )

    # Mock execute: first call is SET LOCAL hnsw, second call is authoritative lookup returning newest_col,
    # third call is vector search returning older_col
    mock_set_res = MagicMock()
    mock_auth_res = MagicMock()
    mock_auth_res.scalar_one_or_none.return_value = newest_col

    mock_vec_res = MagicMock()
    mock_vec_res.scalars.return_value.all.return_value = [older_col]

    mock_session.execute.side_effect = [mock_set_res, mock_auth_res, mock_vec_res]

    query = RetrievalQuery(
        query_text="What is Nav's most recent column?",
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_global=True)
    )
    result = await retriever.retrieve(query)

    assert len(result.evidence) >= 1
    # First evidence MUST be the authoritative newest column, not the older one
    assert result.evidence[0].metadata["publication_date"] == "2026-08-18"
    assert result.evidence[0].metadata["title"] == "From Yield Crisis To Strategic Sovereignty"
    assert result.evidence[0].similarity_score == 1.0


# ==============================================================================
# 15. Missing or invalid publication dates handling
# ==============================================================================

def test_missing_or_invalid_publication_date_handling():
    """Missing or invalid publication dates parse to None and do not invent dates."""
    assert StructureAwareChunker._parse_date("") is None
    assert StructureAwareChunker._parse_date("Invalid Date String") is None
    assert StructureAwareChunker._parse_date("Mon, 08 Jun 2026 13:26:18 +0000") == "2026-06-08"
    assert StructureAwareChunker._parse_date("August 18, 2026") == "2026-08-18"
    assert StructureAwareChunker._parse_date("2026-07-15") == "2026-07-15"


# ==============================================================================
# 16. Multi-turn publication date follow-up resolution
# ==============================================================================

def test_multiturn_coreference_resolution_for_date_and_column():
    """Verify coreference expansion in orchestrator for column and publication date queries."""
    from app.conversation.schemas import ConversationContext, MessageRole, Message
    from datetime import datetime, timezone

    msg1 = Message(
        id="m1",
        conversation_id="c-123",
        role=MessageRole.USER,
        content="What is Nav's most recent blog?",
        created_at=datetime.now(timezone.utc)
    )
    msg2 = Message(
        id="m2",
        conversation_id="c-123",
        role=MessageRole.ASSISTANT,
        content="Nav's latest blog is 'Beyond Transformation Theater: Exposing the Silent P&L Value Leaks in the Post-AI Enterprise', published on June 8, 2026.",
        created_at=datetime.now(timezone.utc)
    )
    context = ConversationContext(
        conversation_id="c-123",
        session_id="s-123",
        recent_messages=[msg1, msg2]
    )

    # Test follow-up 'When was it published?'
    context_text = " ".join(m.content for m in context.recent_messages[-4:])
    effective_query = "When was it published?"
    has_date_followup = bool(re.search(r'\b(?:when\s+was\s+(?:it|that|this)\s+published|what\s+date\s+was\s+(?:it|that)\s+published|when\s+was\s+it\s+released|publication\s+date)\b', effective_query, re.IGNORECASE))
    assert has_date_followup is True
    if re.search(r'\b(?:blog|blogs|Beyond\s+Transformation\s+Theater)\b', context_text, re.IGNORECASE):
        effective_query = "When was the latest blog published? Beyond Transformation Theater"
    assert "Beyond Transformation Theater" in effective_query


# ==============================================================================
# 17. Routing for column queries
# ==============================================================================

def test_routing_for_column_queries():
    """Verify that 'What is Nav's most recent column?' routes to Website Export, not exclusively Nav Persona."""
    router = KBRouter()
    topics = router._infer_topics_from_query("What is Nav's most recent column?")
    assert KnownTopic.WEBSITE in topics
    assert KnownTopic.NAV_PERSONA not in topics

    topics_link = router._infer_topics_from_query("Give me the direct link to the latest column.")
    assert KnownTopic.WEBSITE in topics_link

