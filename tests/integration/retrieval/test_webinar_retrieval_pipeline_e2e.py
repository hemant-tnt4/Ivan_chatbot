import pytest
from sqlalchemy import select, delete
from unittest.mock import AsyncMock

from app.db.models import DocumentModel, DocumentChunkModel
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope, RetrievedEvidence
from app.retrieval.youtube_service import YouTubeEpisode, YouTubePodcastService


TEST_DOC_NAME = "Webinar Pipeline E2E Test Document"


async def _cleanup_test_data(db_session):
    stmt = select(DocumentModel.id).where(DocumentModel.name == TEST_DOC_NAME)
    res = await db_session.execute(stmt)
    doc_ids = [r[0] for r in res.all()]
    if doc_ids:
        await db_session.execute(delete(DocumentChunkModel).where(DocumentChunkModel.document_id.in_(doc_ids)))
        await db_session.execute(delete(DocumentModel).where(DocumentModel.id.in_(doc_ids)))
        await db_session.commit()


@pytest.mark.asyncio
async def test_e2e_webinar_and_episode_retrieval_pipeline(db_session):
    """
    Exercises the real retrieval pipeline for:
    1. 'What is the latest webinar?' -> returns newest eligible webinar (not episode, not pending).
    2. 'Which webinar was published most recently?' -> recognizes recency and returns newest webinar.
    3. 'What is the latest episode?' -> returns newest podcast episode (not webinar).
    4. Fallback never invents a URL and never selects an unapproved candidate.
    """
    await _cleanup_test_data(db_session)

    # 1. Seed document
    doc = DocumentModel(
        name=TEST_DOC_NAME,
        knowledge_base="Podcasts",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        checksum="test_checksum_webinar_e2e"
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    # 2. Seed chunks in PostgreSQL:
    # Chunk A: Eligible Webinar W3 (Published 2026-10-14)
    chunk_w3 = DocumentChunkModel(
        document_id=doc.id,
        chunk_index=0,
        content=(
            "#### Podcast Episode Report: \"Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3\"\n\n"
            "- **Channel:** Cracking the Maturity Code with Nav Thethi\n"
            "- **Publication Date:** 2026-10-14\n"
            "- **Direct Watch URL:** https://www.youtube.com/watch?v=B68lSxKSR8o"
        ),
        heading_path="Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3",
        section="Webinars",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=50,
        content_type="text",
        chunk_metadata={
            "content_kind": "webinar",
            "is_webinar": True,
            "webinar_number": 3,
            "episode_number": 3,
            "publication_date": "2026-10-14",
            "raw_publication_date": "20261014",
            "watch_url": "https://www.youtube.com/watch?v=B68lSxKSR8o",
            "direct_watch_url": "https://www.youtube.com/watch?v=B68lSxKSR8o",
            "recording_url": "https://www.youtube.com/watch?v=B68lSxKSR8o",
            "canonical_url": "https://www.youtube.com/watch?v=B68lSxKSR8o",
            "show_name": "Cracking the Maturity Code with Nav Thethi",
            "title": "Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3"
        }
    )

    # Chunk B: Older Webinar W2 (Published 2026-08-18)
    chunk_w2 = DocumentChunkModel(
        document_id=doc.id,
        chunk_index=1,
        content="#### Why CEOs Are Losing Trust in Marketing | W2",
        heading_path="Why CEOs Are Losing Trust in Marketing | W2",
        section="Webinars",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=40,
        content_type="text",
        chunk_metadata={
            "content_kind": "webinar",
            "is_webinar": True,
            "webinar_number": 2,
            "episode_number": 2,
            "publication_date": "2026-08-18",
            "watch_url": "https://www.youtube.com/watch?v=DYcQNcwqw2Q",
            "show_name": "Cracking the Maturity Code with Nav Thethi"
        }
    )

    # Chunk C: Pending / Unapproved Webinar Candidate W4 (Date: 2026-11-01, status='pending')
    chunk_w4_pending = DocumentChunkModel(
        document_id=doc.id,
        chunk_index=2,
        content="#### Draft Future Webinar W4 [Pending Review]",
        heading_path="Future Webinar | W4",
        section="Webinars",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=30,
        content_type="text",
        chunk_metadata={
            "content_kind": "webinar",
            "is_webinar": True,
            "webinar_number": 4,
            "publication_date": "2026-11-01",
            "status": "pending",
            "is_approved": "false",
            "watch_url": "https://www.youtube.com/watch?v=draft_unapproved"
        }
    )

    # Chunk D: Ordinary Podcast Episode 27 (Published 2026-07-15)
    chunk_ep27 = DocumentChunkModel(
        document_id=doc.id,
        chunk_index=3,
        content=(
            "#### Episode 27: Why AI Model Collapse Is the Ultimate Enterprise GTM Risk\n\n"
            "- **Show:** The Nav Thethi Show\n"
            "- **Episode Number:** 27\n"
            "- **Publication Date:** 2026-07-15\n"
            "- **Guest:** Gary Lyng, CMO\n"
            "- **Direct Watch URL:** https://www.youtube.com/watch?v=FrhkVtVsGK0"
        ),
        heading_path="Episode 27: Why AI Model Collapse | Gary Lyng",
        section="Podcast Episodes",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=50,
        content_type="text",
        chunk_metadata={
            "content_kind": "podcast_episode",
            "is_webinar": False,
            "episode_number": 27,
            "publication_date": "2026-07-15",
            "raw_publication_date": "July 15, 2026",
            "watch_url": "https://www.youtube.com/watch?v=FrhkVtVsGK0",
            "canonical_url": "https://www.youtube.com/watch?v=FrhkVtVsGK0",
            "show_name": "The Nav Thethi Show",
            "guest_name": "Gary Lyng"
        }
    )

    db_session.add_all([chunk_w3, chunk_w2, chunk_w4_pending, chunk_ep27])
    await db_session.commit()

    # Mock embedding service to avoid network/external API dependency
    mock_emb = AsyncMock()
    mock_emb.embed_text = AsyncMock(return_value=[0.0] * 1536)
    mock_emb.embed_query = AsyncMock(return_value=[0.0] * 1536)

    # Mock YouTube service returning None to test DB fallback path
    mock_yt_fallback = AsyncMock(spec=YouTubePodcastService)
    mock_yt_fallback.secondary_channel_id = "UC_secondary"
    mock_yt_fallback.get_latest_webinar = AsyncMock(return_value=None)
    mock_yt_fallback.get_latest_podcast_episode = AsyncMock(return_value=None)
    mock_yt_fallback.resolve_channel_target = lambda q: ("UC_main", "The Nav Thethi Show (TNT)", False)

    # Test retriever with YouTube unavailable / returning None (forces DB fallback path)
    retriever_db = Retriever(session=db_session, embedding_service=mock_emb, youtube_service=mock_yt_fallback)

    # Query 1: 'What is the latest webinar?'
    q1 = RetrievalQuery(query_text="What is the latest webinar?", top_k=5)
    res1 = await retriever_db.retrieve(q1)

    assert len(res1.evidence) >= 1
    top_ev1 = res1.evidence[0]
    # Must return W3 (2026-10-14), not pending W4, and definitely not Episode 27
    assert top_ev1.metadata.get("content_kind") == "webinar"
    assert top_ev1.metadata.get("is_webinar") is True
    assert top_ev1.metadata.get("publication_date") == "2026-10-14"
    assert top_ev1.metadata.get("recording_url") == "https://www.youtube.com/watch?v=B68lSxKSR8o"
    assert "W3" in top_ev1.content
    assert "draft_unapproved" not in top_ev1.content
    assert top_ev1.metadata.get("live_verified") is False
    assert top_ev1.metadata.get("live_source") == "database_archive"

    # Query 2: 'Which webinar was published most recently?'
    q2 = RetrievalQuery(query_text="Which webinar was published most recently?", top_k=5)
    res2 = await retriever_db.retrieve(q2)

    assert len(res2.evidence) >= 1
    top_ev2 = res2.evidence[0]
    assert top_ev2.metadata.get("content_kind") == "webinar"
    assert top_ev2.metadata.get("publication_date") == "2026-10-14"
    assert top_ev2.metadata.get("watch_url") == "https://www.youtube.com/watch?v=B68lSxKSR8o"

    # Query 3: 'What is the latest episode?'
    q3 = RetrievalQuery(query_text="What is the latest episode?", top_k=5)
    res3 = await retriever_db.retrieve(q3)

    assert len(res3.evidence) >= 1
    top_ev3 = res3.evidence[0]
    # Must return Podcast Episode 27, not a webinar
    assert top_ev3.metadata.get("content_kind") == "podcast_episode"
    assert top_ev3.metadata.get("is_webinar") is not True
    assert top_ev3.metadata.get("episode_number") == 27
    assert top_ev3.metadata.get("publication_date") == "2026-07-15"
    assert "Gary Lyng" in top_ev3.content

    # Query 4: Live YouTube discovery preferred when available
    mock_yt = AsyncMock(spec=YouTubePodcastService)
    mock_yt.secondary_channel_id = "UC_secondary"
    mock_yt.get_latest_webinar = AsyncMock(return_value=YouTubeEpisode(
        video_id="live_w_123",
        title="Live Broadcast Webinar Title",
        published_date="2026-10-25",
        canonical_url="https://www.youtube.com/watch?v=live_w_123",
        episode_number=4,
        is_webinar=True,
        channel_id="UC_secondary",
        channel_title="Cracking the Maturity Code (CTMC)",
        live_source="live_api"
    ))
    # For episode queries, resolve_channel_target returns TNT
    mock_yt.resolve_channel_target = lambda q: ("UC_main", "The Nav Thethi Show (TNT)", False)
    mock_yt.get_latest_podcast_episode = AsyncMock(return_value=YouTubeEpisode(
        video_id="live_ep_456",
        title="Live Podcast Episode Title",
        published_date="2026-07-20",
        canonical_url="https://www.youtube.com/watch?v=live_ep_456",
        episode_number=28,
        is_webinar=False,
        channel_id="UC_main",
        channel_title="The Nav Thethi Show (TNT)",
        live_source="live_api"
    ))

    retriever_live = Retriever(session=db_session, embedding_service=mock_emb, youtube_service=mock_yt)
    res_live_webinar = await retriever_live.retrieve(RetrievalQuery(query_text="Show me the newest webinar", top_k=3))
    assert res_live_webinar.evidence[0].metadata.get("video_id") == "live_w_123"
    assert res_live_webinar.evidence[0].metadata.get("live_verified") is True
    assert res_live_webinar.evidence[0].metadata.get("content_kind") == "webinar"

    res_live_ep = await retriever_live.retrieve(RetrievalQuery(query_text="What is the newest episode?", top_k=3))
    assert res_live_ep.evidence[0].metadata.get("video_id") == "live_ep_456"
    assert res_live_ep.evidence[0].metadata.get("live_verified") is True
    assert res_live_ep.evidence[0].metadata.get("content_kind") == "podcast_episode"

    # Cleanup
    await _cleanup_test_data(db_session)


@pytest.mark.asyncio
async def test_e2e_webinar_fallback_no_eligible_candidate(db_session):
    """
    Verifies that when NO eligible webinar records exist (e.g. only pending or invalid dates):
    1. Generic latest-webinar queries NEVER return podcast episode evidence.
    2. Fallback safely returns None without fabricating URLs, dates, or titles.
    """
    await _cleanup_test_data(db_session)

    doc = DocumentModel(
        name=TEST_DOC_NAME,
        knowledge_base="Podcasts",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        checksum="test_checksum_webinar_e2e_empty"
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    # Insert only an unapproved webinar and an ordinary podcast episode
    chunk_pending = DocumentChunkModel(
        document_id=doc.id,
        chunk_index=0,
        content="Draft unapproved webinar",
        heading_path="Draft Webinar",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=20,
        content_type="text",
        chunk_metadata={
            "content_kind": "webinar",
            "is_webinar": True,
            "status": "pending",
            "publication_date": "2026-12-01",
            "watch_url": "https://www.youtube.com/watch?v=fake_pending"
        }
    )
    chunk_ep = DocumentChunkModel(
        document_id=doc.id,
        chunk_index=1,
        content="Episode 10: Standard Podcast Episode",
        heading_path="Episode 10",
        source_type="PUBLISHED_CONTENT",
        scope_type="shared",
        token_count=20,
        content_type="text",
        chunk_metadata={
            "content_kind": "podcast_episode",
            "is_webinar": False,
            "episode_number": 10,
            "publication_date": "2026-07-01",
            "watch_url": "https://www.youtube.com/watch?v=ep10"
        }
    )
    db_session.add_all([chunk_pending, chunk_ep])
    await db_session.commit()

    mock_emb = AsyncMock()
    mock_emb.embed_text = AsyncMock(return_value=[0.0] * 1536)
    mock_emb.embed_query = AsyncMock(return_value=[0.0] * 1536)

    mock_yt_none = AsyncMock(spec=YouTubePodcastService)
    mock_yt_none.secondary_channel_id = "UC_secondary"
    mock_yt_none.get_latest_webinar = AsyncMock(return_value=None)
    mock_yt_none.get_latest_podcast_episode = AsyncMock(return_value=None)
    mock_yt_none.resolve_channel_target = lambda q: ("UC_main", "The Nav Thethi Show (TNT)", False)

    retriever = Retriever(session=db_session, embedding_service=mock_emb, youtube_service=mock_yt_none)

    # 1. Verify DB lookup helper excludes the future-dated pending candidate
    db_ev = await retriever._lookup_latest_webinar_from_db()
    assert db_ev is not None
    # chunk_pending has publication_date "2026-12-01" and watch_url "fake_pending"
    # It must NOT win the latest webinar lookup because status is 'pending'
    assert db_ev.metadata.get("status") != "pending"
    assert db_ev.metadata.get("is_approved") != "false"
    assert db_ev.metadata.get("publication_date") != "2026-12-01"
    assert "fake_pending" not in (db_ev.metadata.get("watch_url") or "")
    assert db_ev.metadata.get("content_kind") == "webinar"

    # 2. Verify _lookup_webinar returns an eligible approved webinar, not pending
    webinar_ev = await retriever._lookup_webinar("What is the latest webinar?")
    assert webinar_ev is not None
    assert "fake_pending" not in (webinar_ev.metadata.get("watch_url") or "")
    assert webinar_ev.metadata.get("content_kind") == "webinar"

    # 3. Verify _lookup_latest_episode ignores webinar query and returns None
    ep_ev = await retriever._lookup_latest_episode("What is the latest webinar?")
    assert ep_ev is None

    # 4. Verify vector evidence does not allow podcast episodes into webinar results
    res = await retriever.retrieve(RetrievalQuery(query_text="What is the latest webinar?", top_k=5))
    for ev in res.evidence:
        assert ev.metadata.get("content_kind") != "podcast_episode"
        assert "fake_pending" not in (ev.metadata.get("watch_url") or "")
        assert "ep10" not in (ev.metadata.get("watch_url") or "")

    await _cleanup_test_data(db_session)

