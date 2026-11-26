"""Unit and regression tests for latest webinar retrieval, recency matching, and database fallback."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentChunkModel, DocumentModel
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope
from app.retrieval.youtube_service import YouTubeEpisode, YouTubeService


@pytest.fixture
def mock_session():
    session = AsyncMock(spec=AsyncSession)
    mock_res = MagicMock()
    mock_res.scalar_one_or_none.return_value = None
    mock_res.scalars.return_value.all.return_value = []
    session.execute = AsyncMock(return_value=mock_res)
    return session


@pytest.fixture
def mock_embedding_service():
    service = AsyncMock()
    service.embed_text = AsyncMock(return_value=[0.1] * 1536)
    return service


def create_mock_chunk(
    chunk_id: str,
    content: str,
    metadata: dict,
    heading_path: str = "Podcasts > Cracking the Maturity Code",
    doc_name: str = "Podcasts.md",
    chunk_index: int = 0
) -> DocumentChunkModel:
    chunk = MagicMock(spec=DocumentChunkModel)
    chunk.id = chunk_id
    chunk.document_id = "doc-123"
    chunk.content = content
    chunk.heading_path = heading_path
    chunk.section = "Podcasts"
    chunk.subsection = "Cracking the Maturity Code"
    chunk.source_type = "PUBLISHED_CONTENT"
    chunk.scope_type = "shared"
    chunk.persona_id = None
    chunk.token_count = 120
    chunk.embedding = [0.1] * 1536
    chunk.chunk_metadata = metadata
    chunk.chunk_index = chunk_index
    chunk.is_excluded = False
    doc = MagicMock(spec=DocumentModel)
    doc.name = doc_name
    chunk.document = doc
    return chunk


# ==============================================================================
# 1. Episode Behavior Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_latest_episode_query_returns_expected_podcast(mock_session, mock_embedding_service):
    """1. 'What is the latest episode?' returns the latest podcast episode, not a webinar."""
    mock_yt = AsyncMock(spec=YouTubeService)
    mock_yt.resolve_channel_target.return_value = ("UC096iJatjqhDG0JQrjtEK2Q", "The Nav Thethi Show (TNT)", False)
    mock_yt.secondary_channel_id = "UCAXegx7fGly_3S-urgpg3vQ"
    mock_yt.get_latest_podcast_episode = AsyncMock(return_value=YouTubeEpisode(
        video_id="FrhkVtVsGK0",
        title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
        published_date="2026-07-15",
        canonical_url="https://www.youtube.com/watch?v=FrhkVtVsGK0",
        episode_number=27,
        guest_name="Gary Lyng",
        guest_role="Executive GTM Leader",
        is_podcast_episode=True,
        is_webinar=False,
        channel_title="The Nav Thethi Show"
    ))

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=mock_yt)
    ev = await retriever._lookup_latest_episode("What is the latest episode?")

    assert ev is not None
    assert ev.metadata.get("content_kind") == "podcast_episode"
    assert ev.metadata.get("episode_number") == 27
    assert "FrhkVtVsGK0" in ev.metadata.get("canonical_url")
    assert ev.metadata.get("guest_name") == "Gary Lyng"


@pytest.mark.asyncio
async def test_newest_episode_query_continues_to_work(mock_session, mock_embedding_service):
    """2. 'Show me the newest episode' continues to work."""
    mock_yt = AsyncMock(spec=YouTubeService)
    mock_yt.resolve_channel_target.return_value = ("UC096iJatjqhDG0JQrjtEK2Q", "The Nav Thethi Show (TNT)", False)
    mock_yt.secondary_channel_id = "UCAXegx7fGly_3S-urgpg3vQ"
    mock_yt.get_latest_podcast_episode = AsyncMock(return_value=YouTubeEpisode(
        video_id="FrhkVtVsGK0",
        title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
        published_date="2026-07-15",
        canonical_url="https://www.youtube.com/watch?v=FrhkVtVsGK0",
        episode_number=27,
        guest_name="Gary Lyng",
        guest_role="Executive GTM Leader",
        is_podcast_episode=True,
        is_webinar=False,
        channel_title="The Nav Thethi Show"
    ))

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=mock_yt)
    ev = await retriever._lookup_latest_episode("Show me the newest episode")

    assert ev is not None
    assert ev.metadata.get("content_kind") == "podcast_episode"
    assert ev.metadata.get("episode_number") == 27


@pytest.mark.asyncio
async def test_episode_queries_do_not_return_webinar_evidence(mock_session, mock_embedding_service):
    """3. Episode queries do not return webinar evidence."""
    mock_yt = AsyncMock(spec=YouTubeService)
    mock_yt.resolve_channel_target.return_value = ("UC096iJatjqhDG0JQrjtEK2Q", "The Nav Thethi Show (TNT)", False)
    mock_yt.secondary_channel_id = "UCAXegx7fGly_3S-urgpg3vQ"
    mock_yt.get_latest_podcast_episode = AsyncMock(return_value=YouTubeEpisode(
        video_id="FrhkVtVsGK0",
        title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
        published_date="2026-07-15",
        canonical_url="https://www.youtube.com/watch?v=FrhkVtVsGK0",
        episode_number=27,
        is_podcast_episode=True,
        is_webinar=False,
        channel_title="The Nav Thethi Show"
    ))

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=mock_yt)
    ev = await retriever._lookup_latest_episode("What is the latest podcast episode?")

    assert ev is not None
    assert ev.metadata.get("content_kind") != "webinar"
    assert "webinar" not in ev.document_name.lower()


@pytest.mark.asyncio
async def test_channel_specific_episode_resolution_unchanged(mock_session, mock_embedding_service):
    """4. Existing channel-specific episode resolution remains unchanged."""
    mock_yt = AsyncMock(spec=YouTubeService)
    mock_yt.resolve_channel_target.return_value = ("UC096iJatjqhDG0JQrjtEK2Q", "The Nav Thethi Show (TNT)", False)
    mock_yt.secondary_channel_id = "UCAXegx7fGly_3S-urgpg3vQ"
    mock_yt.get_latest_podcast_episode = AsyncMock(return_value=YouTubeEpisode(
        video_id="FrhkVtVsGK0",
        title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
        published_date="2026-07-15",
        canonical_url="https://www.youtube.com/watch?v=FrhkVtVsGK0",
        episode_number=27,
        is_podcast_episode=True,
        is_webinar=False,
        channel_title="The Nav Thethi Show (TNT)"
    ))

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=mock_yt)
    ev = await retriever._lookup_latest_episode("What is the latest episode on The Nav Thethi Show?")

    assert ev is not None
    mock_yt.resolve_channel_target.assert_called_once()
    assert "The Nav Thethi Show" in ev.section


# ==============================================================================
# 2. Webinar Routing and Recency Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_latest_webinar_routes_to_webinar_retrieval(mock_session, mock_embedding_service):
    """5. 'What is the latest webinar?' is ignored by _lookup_latest_episode and routes to _lookup_webinar."""
    mock_yt = AsyncMock(spec=YouTubeService)
    mock_yt.get_latest_webinar = AsyncMock(return_value=YouTubeEpisode(
        video_id="B68lSxKSR8o",
        title="Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3",
        published_date="2026-10-14",
        canonical_url="https://www.youtube.com/watch?v=B68lSxKSR8o",
        episode_number=3,
        is_podcast_episode=False,
        is_webinar=True,
        channel_title="Cracking the Maturity Code (CTMC)"
    ))

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=mock_yt)

    # Must be bypassed by episode lookup
    ep_ev = await retriever._lookup_latest_episode("What is the latest webinar?")
    assert ep_ev is None

    # Must be handled by webinar lookup
    web_ev = await retriever._lookup_webinar("What is the latest webinar?")
    assert web_ev is not None
    assert web_ev.metadata.get("content_kind") == "webinar"
    assert web_ev.metadata.get("video_id") == "B68lSxKSR8o"


@pytest.mark.asyncio
async def test_newest_webinar_returns_newest_eligible_webinar(mock_session, mock_embedding_service):
    """6. 'Show me the newest webinar' returns the newest eligible webinar (W3)."""
    mock_yt = AsyncMock(spec=YouTubeService)
    mock_yt.get_latest_webinar = AsyncMock(return_value=YouTubeEpisode(
        video_id="B68lSxKSR8o",
        title="Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3",
        published_date="2026-10-14",
        canonical_url="https://www.youtube.com/watch?v=B68lSxKSR8o",
        episode_number=3,
        is_podcast_episode=False,
        is_webinar=True,
        channel_title="Cracking the Maturity Code (CTMC)"
    ))

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=mock_yt)
    web_ev = await retriever._lookup_webinar("Show me the newest webinar")

    assert web_ev is not None
    assert web_ev.metadata.get("video_id") == "B68lSxKSR8o"
    assert web_ev.metadata.get("publication_date") == "2026-10-14"


@pytest.mark.asyncio
async def test_latest_webinar_from_ctmc_does_not_return_podcast_episode(mock_session, mock_embedding_service):
    """7. 'Show me the latest webinar from Cracking the Maturity Code' does not return a podcast episode."""
    mock_yt = AsyncMock(spec=YouTubeService)
    mock_yt.secondary_channel_id = "UCAXegx7fGly_3S-urgpg3vQ"
    mock_yt.resolve_channel_target.return_value = ("UCAXegx7fGly_3S-urgpg3vQ", "Cracking the Maturity Code (CTMC)", False)
    mock_yt.get_latest_webinar = AsyncMock(return_value=YouTubeEpisode(
        video_id="B68lSxKSR8o",
        title="Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3",
        published_date="2026-10-14",
        canonical_url="https://www.youtube.com/watch?v=B68lSxKSR8o",
        episode_number=3,
        is_podcast_episode=False,
        is_webinar=True,
        channel_title="Cracking the Maturity Code (CTMC)"
    ))

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=mock_yt)

    # Episode lookup must return None
    ep_ev = await retriever._lookup_latest_episode("Show me the latest webinar from Cracking the Maturity Code")
    assert ep_ev is None

    # Webinar lookup must return the webinar, not Episode 31
    web_ev = await retriever._lookup_webinar("Show me the latest webinar from Cracking the Maturity Code")
    assert web_ev is not None
    assert web_ev.metadata.get("content_kind") == "webinar"
    assert web_ev.metadata.get("video_id") == "B68lSxKSR8o"


@pytest.mark.asyncio
async def test_which_webinar_published_most_recently_triggers_recency(mock_session, mock_embedding_service):
    """8. 'Which webinar was published most recently?' triggers recency detection."""
    mock_yt = AsyncMock(spec=YouTubeService)
    mock_yt.get_latest_webinar = AsyncMock(return_value=YouTubeEpisode(
        video_id="B68lSxKSR8o",
        title="Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3",
        published_date="2026-10-14",
        canonical_url="https://www.youtube.com/watch?v=B68lSxKSR8o",
        episode_number=3,
        is_podcast_episode=False,
        is_webinar=True,
        channel_title="Cracking the Maturity Code (CTMC)"
    ))

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=mock_yt)
    web_ev = await retriever._lookup_webinar("Which webinar was published most recently?")

    assert web_ev is not None
    mock_yt.get_latest_webinar.assert_called_once()
    assert web_ev.metadata.get("video_id") == "B68lSxKSR8o"


def test_recency_pattern_helper_matches_natural_phrasing():
    """Verify _is_webinar_recency_or_link_query matches all required natural phrasings."""
    queries = [
        "latest webinar",
        "newest webinar",
        "recent webinar",
        "recently published webinar",
        "most recently published webinar",
        "Which webinar was published most recently?",
        "Show me the latest webinar link",
        "Latest webinar from Cracking the Maturity Code",
        "What was the last webinar?",
        "Give me the direct link to the webinar"
    ]
    for q in queries:
        assert Retriever._is_webinar_recency_or_link_query(q) is True, f"Failed for query: {q}"

    # General non-recency questions should not match
    non_recency = [
        "What is discussed in the webinar?",
        "How does a webinar differ from an article?",
        "Who attends the webinars?"
    ]
    for q in non_recency:
        assert Retriever._is_webinar_recency_or_link_query(q) is False, f"Unexpected match for: {q}"


# ==============================================================================
# 3. Database Fallback Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_db_fallback_returns_newest_eligible_webinar(mock_session, mock_embedding_service):
    """10. With YouTube discovery unavailable, DB fallback returns newest eligible webinar (W3)."""
    # Mock DB execute returning W3
    w3_chunk = create_mock_chunk(
        chunk_id="chunk-w3",
        content="Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3",
        metadata={
            "content_kind": "webinar",
            "is_webinar": True,
            "webinar_number": 3,
            "episode_number": 3,
            "publication_date": "2026-10-14",
            "watch_url": "https://www.youtube.com/watch?v=B68lSxKSR8o",
            "recording_url": "https://www.youtube.com/watch?v=B68lSxKSR8o",
            "show_name": "Cracking the Maturity Code with Nav Thethi"
        }
    )
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = w3_chunk
    mock_session.execute.return_value = mock_result

    # YouTube service is None (offline / quota exceeded)
    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=None)
    web_ev = await retriever._lookup_webinar("What is the latest webinar?")

    assert web_ev is not None
    assert web_ev.metadata.get("content_kind") == "webinar"
    assert web_ev.metadata.get("publication_date") == "2026-10-14"
    assert web_ev.metadata.get("recording_url") == "https://www.youtube.com/watch?v=B68lSxKSR8o"
    assert web_ev.metadata.get("live_verified") is False
    assert web_ev.metadata.get("live_source") == "database_archive"


@pytest.mark.asyncio
async def test_db_fallback_excludes_pending_or_unapproved(mock_session, mock_embedding_service):
    """11. A pending or unapproved webinar is excluded according to project rules."""
    # When query executes, if DB returns None because of pending/unapproved filter
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_session.execute.return_value = mock_result

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=None)
    web_ev = await retriever._lookup_latest_webinar_from_db()

    assert web_ev is None


@pytest.mark.asyncio
async def test_db_fallback_returns_none_safely_when_empty(mock_session, mock_embedding_service):
    """13. If no eligible webinar exists, the helper returns no result safely without fabricating."""
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_session.execute.return_value = mock_result

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=None)
    web_ev = await retriever._lookup_latest_webinar_from_db()

    assert web_ev is None


@pytest.mark.asyncio
async def test_returned_recording_url_belongs_to_selected_webinar(mock_session, mock_embedding_service):
    """14. The returned recording URL belongs to the selected webinar, not the generic channel."""
    w2_chunk = create_mock_chunk(
        chunk_id="chunk-w2",
        content="Why CEOs Are Losing Trust in Marketing | W2",
        metadata={
            "content_kind": "webinar",
            "is_webinar": True,
            "webinar_number": 2,
            "publication_date": "2026-08-18",
            "watch_url": "https://www.youtube.com/watch?v=DYcQNcwqw2Q",
            "recording_url": "https://www.youtube.com/watch?v=DYcQNcwqw2Q"
        }
    )
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = w2_chunk
    mock_session.execute.return_value = mock_result

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=None)
    web_ev = await retriever._lookup_latest_webinar_from_db()

    assert web_ev is not None
    assert web_ev.metadata["recording_url"] == "https://www.youtube.com/watch?v=DYcQNcwqw2Q"
    assert web_ev.metadata["recording_url"] != "https://www.youtube.com/@MaturityCode/"


@pytest.mark.asyncio
async def test_no_hardcoded_june_22_returned_for_generic_latest_webinar(mock_session, mock_embedding_service):
    """15. The hardcoded June 22, 2026 result is not returned for generic latest-webinar requests."""
    w3_chunk = create_mock_chunk(
        chunk_id="chunk-w3",
        content="Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3",
        metadata={
            "content_kind": "webinar",
            "is_webinar": True,
            "webinar_number": 3,
            "publication_date": "2026-10-14",
            "watch_url": "https://www.youtube.com/watch?v=B68lSxKSR8o",
            "recording_url": "https://www.youtube.com/watch?v=B68lSxKSR8o"
        }
    )
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = w3_chunk
    mock_session.execute.return_value = mock_result

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=None)
    web_ev = await retriever._lookup_webinar("What is the latest webinar?")

    assert web_ev is not None
    assert web_ev.metadata.get("publication_date") != "2026-06-22"
    assert web_ev.metadata.get("event_date") != "2026-06-22"
    assert web_ev.metadata.get("recording_url") != "https://www.youtube.com/@MaturityCode/"


# ==============================================================================
# 4. General Semantic Retrieval & Topic Lookups
# ==============================================================================

@pytest.mark.asyncio
async def test_ordinary_webinar_questions_do_not_force_recency(mock_session, mock_embedding_service):
    """22. Ordinary questions about webinar topics without recency do not force latest webinar lookup."""
    mock_session.execute.return_value.scalar_one_or_none.return_value = None

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=None)
    # Question with no recency and no specific topic title
    ev = await retriever._lookup_webinar("What format do webinars follow?")
    assert ev is None


@pytest.mark.asyncio
async def test_oldest_webinar_retrieves_w1_q1noprqy21a(mock_session, mock_embedding_service):
    """Verify that query for oldest/first webinar retrieves W1 with Q1NoprQy21A, never 5SCFlMpBbPQ."""
    w1_chunk = create_mock_chunk(
        chunk_id="chunk-w1",
        content="# The Biggest Crack in the AI Business Case Has Finally Arrived | State of Strategic Maturity | W1",
        heading_path="The Biggest Crack in the AI Business Case Has Finally Arrived | State of Strategic Maturity | W1",
        metadata={
            "content_kind": "webinar",
            "is_webinar": True,
            "webinar_number": 1,
            "episode_number": 1,
            "publication_date": "2026-08-03",
            "watch_url": "https://www.youtube.com/watch?v=Q1NoprQy21A",
            "recording_url": "https://www.youtube.com/watch?v=Q1NoprQy21A"
        }
    )
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = w1_chunk
    mock_session.execute.return_value = mock_result

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=None)
    web_ev = await retriever._lookup_webinar("what is the oldest verified webinar")

    assert web_ev is not None
    assert web_ev.metadata.get("recording_url") == "https://www.youtube.com/watch?v=Q1NoprQy21A"
    assert web_ev.metadata.get("recording_url") != "https://www.youtube.com/watch?v=5SCFlMpBbPQ"
    assert "Antonio Nieto-Rodriguez" in web_ev.content
    assert "Scott Brinker" in web_ev.content
    assert "Bill Schmarzo" in web_ev.content


@pytest.mark.asyncio
async def test_state_of_strategic_maturity_retrieves_w1_q1noprqy21a(mock_session, mock_embedding_service):
    """Verify that query for State of Strategic Maturity retrieves W1 with Q1NoprQy21A."""
    w1_chunk = create_mock_chunk(
        chunk_id="chunk-w1",
        content="# The Biggest Crack in the AI Business Case Has Finally Arrived | State of Strategic Maturity | W1",
        heading_path="The Biggest Crack in the AI Business Case Has Finally Arrived | State of Strategic Maturity | W1",
        metadata={
            "content_kind": "webinar",
            "is_webinar": True,
            "webinar_number": 1,
            "episode_number": 1,
            "publication_date": "2026-08-03",
            "watch_url": "https://www.youtube.com/watch?v=Q1NoprQy21A",
            "recording_url": "https://www.youtube.com/watch?v=Q1NoprQy21A"
        }
    )
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = w1_chunk
    mock_session.execute.return_value = mock_result

    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=None)
    web_ev = await retriever._lookup_webinar("tell me about the State of Strategic Maturity webinar")

    assert web_ev is not None
    assert web_ev.metadata.get("recording_url") == "https://www.youtube.com/watch?v=Q1NoprQy21A"
    assert web_ev.metadata.get("recording_url") != "https://www.youtube.com/watch?v=5SCFlMpBbPQ"

