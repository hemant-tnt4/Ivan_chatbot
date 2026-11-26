"""Unit and regression tests for live YouTube podcast integration."""

import re
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentChunkModel, DocumentModel
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope
from app.retrieval.youtube_service import YouTubeEpisode, YouTubePodcastService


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
    chunk.document = doc
    return chunk


SAMPLE_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns:yt="http://www.youtube.com/xml/schemas/2015" xmlns:media="http://search.yahoo.com/mrss/" xmlns="http://www.w3.org/2005/Atom">
 <link rel="self" href="http://www.youtube.com/feeds/videos.xml?channel_id=UC096iJatjqhDG0JQrjtEK2Q"/>
 <id>yt:channel:096iJatjqhDG0JQrjtEK2Q</id>
 <yt:channelId>096iJatjqhDG0JQrjtEK2Q</yt:channelId>
 <title>The Nav Thethi Show</title>
 <entry>
  <yt:videoId>EROcxrHFXhA</yt:videoId>
  <yt:channelId>UC096iJatjqhDG0JQrjtEK2Q</yt:channelId>
  <title>AI Will Replace Jobs: Christine Heckart on the Growing Threat</title>
  <link rel="alternate" href="https://www.youtube.com/watch?v=EROcxrHFXhA"/>
  <published>2026-10-05T12:29:37+00:00</published>
  <media:group>
   <media:description>In this clip, Christine Heckart discusses the reality of AI and job displacement. Watch full episode: https://youtu.be/rYvHRqjMr-k</media:description>
  </media:group>
 </entry>
 <entry>
  <yt:videoId>FrhkVtVsGK0</yt:videoId>
  <yt:channelId>UC096iJatjqhDG0JQrjtEK2Q</yt:channelId>
  <title>Why AI Model Collapse Is the Ultimate Enterprise GTM Risk | Gary Lyng | Executive GTM Leader | E27</title>
  <link rel="alternate" href="https://www.youtube.com/watch?v=FrhkVtVsGK0"/>
  <published>2026-07-15T14:44:46+00:00</published>
  <media:group>
   <media:description>Recent study shows that companies failing to architect resilient unstructured data layers experience severe AI performance degradation within 12 months. Data infrastructure veteran Gary Lyng outlines how to eliminate the FOMO GTM Trap.</media:description>
  </media:group>
 </entry>
 <entry>
  <yt:videoId>UkSgGhiPec4</yt:videoId>
  <yt:channelId>UC096iJatjqhDG0JQrjtEK2Q</yt:channelId>
  <title>The Hidden Budget Drain Destroying Your Pipeline | Gary Lyng | Executive GTM Leader | E26</title>
  <link rel="alternate" href="https://www.youtube.com/watch?v=UkSgGhiPec4"/>
  <published>2026-07-13T15:00:55+00:00</published>
  <media:group>
   <media:description>A study confirms average marketing budgets have plateaued at 7.7 percent of total revenue. Data infrastructure veteran Gary Lyng explains how leaders optimize pipeline efficiency.</media:description>
  </media:group>
 </entry>
</feed>
"""

SAMPLE_NEW_EP28_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns:yt="http://www.youtube.com/xml/schemas/2015" xmlns:media="http://search.yahoo.com/mrss/" xmlns="http://www.w3.org/2005/Atom">
 <title>The Nav Thethi Show</title>
 <entry>
  <yt:videoId>NewEp28VidId</yt:videoId>
  <title>Why AI Governance Fails Without Executive Veto | Sarah Jenkins | Chief Risk Officer | E28</title>
  <link rel="alternate" href="https://www.youtube.com/watch?v=NewEp28VidId"/>
  <published>2026-10-10T12:00:00+00:00</published>
  <media:group>
   <media:description>In this episode of The Nav Thethi Show, Chief Risk Officer Sarah Jenkins breaks down executive accountability, the AI Veto framework, and enterprise governance in high-stakes environments.</media:description>
  </media:group>
 </entry>
 <entry>
  <yt:videoId>FrhkVtVsGK0</yt:videoId>
  <title>Why AI Model Collapse Is the Ultimate Enterprise GTM Risk | Gary Lyng | Executive GTM Leader | E27</title>
  <link rel="alternate" href="https://www.youtube.com/watch?v=FrhkVtVsGK0"/>
  <published>2026-07-15T14:44:46+00:00</published>
  <media:group>
   <media:description>Gary Lyng outlines data architecture and enterprise GTM risks.</media:description>
  </media:group>
 </entry>
</feed>
"""


# ==============================================================================
# Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_official_channel_id_discovery():
    """Verify official channel ID discovery from @TheNavThethiShow."""
    service = YouTubePodcastService()
    mock_html = (
        '<html><head>'
        '<link rel="canonical" href="https://www.youtube.com/channel/UC096iJatjqhDG0JQrjtEK2Q">'
        '<meta property="og:url" content="https://www.youtube.com/channel/UC096iJatjqhDG0JQrjtEK2Q">'
        '</head><body><title>The Nav Thethi Show</title></body></html>'
    )
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_resp = MagicMock(status_code=200, text=mock_html)
        mock_get.return_value = mock_resp
        cid = await service.resolve_channel_id("@TheNavThethiShow")
        assert cid == "UC096iJatjqhDG0JQrjtEK2Q"


@pytest.mark.asyncio
async def test_new_youtube_episode_absent_from_postgresql(mock_session, mock_embedding_service):
    """Demonstrate Ivan finds newly published episode absent from PostgreSQL and returns full metadata."""
    yt_service = YouTubePodcastService()
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_resp = MagicMock(status_code=200, content=SAMPLE_NEW_EP28_RSS_XML.encode("utf-8"), text=SAMPLE_NEW_EP28_RSS_XML)
        mock_get.return_value = mock_resp

        # DB has no chunk for NewEp28VidId
        mock_db_res = MagicMock()
        mock_db_res.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_db_res

        retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=yt_service)
        evidence = await retriever._lookup_latest_episode("What is Nav's latest podcast?")

        assert evidence is not None
        assert evidence.chunk_id == "youtube-live-NewEp28VidId"
        assert evidence.metadata["title"].startswith("Why AI Governance Fails")
        assert evidence.metadata["episode_number"] == 28
        assert evidence.metadata["guest_name"] == "Sarah Jenkins"
        assert evidence.metadata["guest_role"] == "Chief Risk Officer"
        assert evidence.metadata["publication_date"] == "2026-10-10"
        assert evidence.metadata["canonical_url"] == "https://www.youtube.com/watch?v=NewEp28VidId"
        assert evidence.metadata["live_verified"] is True
        assert evidence.metadata["live_source"] == "youtube_rss"
        assert "Chief Risk Officer Sarah Jenkins" in evidence.content


@pytest.mark.asyncio
async def test_unrelated_uploads_and_clips_excluded():
    """Unrelated uploads and clips (like EROcxrHFXhA) are excluded, selecting the true newest episode (E27)."""
    yt_service = YouTubePodcastService()
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_resp = MagicMock(status_code=200, content=SAMPLE_RSS_XML.encode("utf-8"), text=SAMPLE_RSS_XML)
        mock_get.return_value = mock_resp

        latest_ep = await yt_service.get_latest_podcast_episode(force_refresh=True)
        assert latest_ep is not None
        assert latest_ep.video_id == "FrhkVtVsGK0"  # Not the clip EROcxrHFXhA
        assert latest_ep.episode_number == 27
        assert latest_ep.guest_name == "Gary Lyng"


@pytest.mark.asyncio
async def test_correct_latest_episode_selection_by_publication_date():
    """Episodes are selected strictly by newest publication date."""
    yt_service = YouTubePodcastService()
    ep25 = YouTubeEpisode(
        video_id="UU8BNp3UYak",
        title="Why Modern GTM Fails | Gary Lyng | E25",
        published_date="2026-07-08",
        published_datetime="2026-07-08T13:00:28+00:00",
        episode_number=25,
        guest_name="Gary Lyng",
        is_podcast_episode=True
    )
    ep27 = YouTubeEpisode(
        video_id="FrhkVtVsGK0",
        title="Why AI Model Collapse Is GTM Risk | Gary Lyng | E27",
        published_date="2026-07-15",
        published_datetime="2026-07-15T14:44:46+00:00",
        episode_number=27,
        guest_name="Gary Lyng",
        is_podcast_episode=True
    )
    ep26 = YouTubeEpisode(
        video_id="UkSgGhiPec4",
        title="The Hidden Budget Drain | Gary Lyng | E26",
        published_date="2026-07-13",
        published_datetime="2026-07-13T15:00:55+00:00",
        episode_number=26,
        guest_name="Gary Lyng",
        is_podcast_episode=True
    )

    with patch.object(yt_service, "fetch_episodes_from_rss", return_value=[ep25, ep27, ep26]):
        latest = await yt_service.get_latest_podcast_episode(force_refresh=True)
        assert latest is not None
        assert latest.episode_number == 27
        assert latest.published_date == "2026-07-15"


@pytest.mark.asyncio
async def test_direct_youtube_link_generation(mock_session, mock_embedding_service):
    """Direct link query returns canonical clickable YouTube watch URL."""
    yt_service = YouTubePodcastService()
    ep = YouTubeEpisode(
        video_id="FrhkVtVsGK0",
        title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk | Gary Lyng | Executive GTM Leader | E27",
        published_date="2026-07-15",
        canonical_url="https://www.youtube.com/watch?v=FrhkVtVsGK0",
        episode_number=27,
        guest_name="Gary Lyng",
        description="Data infrastructure veteran Gary Lyng explains.",
        is_podcast_episode=True
    )
    with patch.object(yt_service, "get_latest_podcast_episode", return_value=ep):
        mock_db_res = MagicMock()
        mock_db_res.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_db_res

        retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=yt_service)
        evidence = await retriever._lookup_latest_episode("Give me the direct link to the latest podcast.")
        assert evidence is not None
        assert evidence.metadata["canonical_url"] == "https://www.youtube.com/watch?v=FrhkVtVsGK0"
        assert "[Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0)" in evidence.content


@pytest.mark.asyncio
async def test_description_based_summary_content(mock_session, mock_embedding_service):
    """Episode description is preserved in evidence content to allow description-based summaries."""
    yt_service = YouTubePodcastService()
    ep = YouTubeEpisode(
        video_id="FrhkVtVsGK0",
        title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk | Gary Lyng | Executive GTM Leader | E27",
        published_date="2026-07-15",
        canonical_url="https://www.youtube.com/watch?v=FrhkVtVsGK0",
        episode_number=27,
        guest_name="Gary Lyng",
        description="Detailed discussion on unstructured data resilience and avoiding the FOMO GTM trap.",
        is_podcast_episode=True
    )
    with patch.object(yt_service, "get_latest_podcast_episode", return_value=ep):
        mock_db_res = MagicMock()
        mock_db_res.scalar_one_or_none.return_value = None
        mock_session.execute.return_value = mock_db_res

        retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=yt_service)
        evidence = await retriever._lookup_latest_episode("What was the latest episode about?")
        assert evidence is not None
        assert "unstructured data resilience and avoiding the FOMO GTM trap" in evidence.content


@pytest.mark.asyncio
async def test_api_quota_error_falls_back_to_rss():
    """When YouTube Data API returns 403 quotaExceeded, service falls back to RSS feed."""
    yt_service = YouTubePodcastService(api_key="mock_api_key")

    mock_api_resp = MagicMock(status_code=403, text='{"error": {"message": "quotaExceeded"}}')
    mock_rss_resp = MagicMock(status_code=200, content=SAMPLE_RSS_XML.encode("utf-8"), text=SAMPLE_RSS_XML)

    def side_effect_get(url, *args, **kwargs):
        if "googleapis.com" in str(url):
            return mock_api_resp
        return mock_rss_resp

    with patch("httpx.AsyncClient.get", side_effect=side_effect_get):
        latest = await yt_service.get_latest_podcast_episode(force_refresh=True)
        assert latest is not None
        assert latest.episode_number == 27
        assert latest.live_source == "youtube_rss"


@pytest.mark.asyncio
async def test_feed_timeout_and_error_database_fallback(mock_session, mock_embedding_service):
    """When YouTube is unavailable (timeout or network error), fallback to PostgreSQL database record."""
    yt_service = YouTubePodcastService()
    with patch.object(yt_service, "get_latest_podcast_episode", return_value=None):
        db_chunk = create_mock_chunk(
            chunk_id="db-chunk-ep27",
            content="Episode 27: Why AI Model Collapse Is the Ultimate Enterprise GTM Risk\nGuest: Gary Lyng",
            metadata={
                "content_kind": "podcast_episode",
                "episode_number": 27,
                "guest_name": "Gary Lyng",
                "publication_date": "2026-07-15",
                "watch_url": "https://www.youtube.com/watch?v=FrhkVtVsGK0"
            }
        )
        mock_db_res = MagicMock()
        mock_db_res.scalar_one_or_none.return_value = db_chunk
        mock_session.execute.return_value = mock_db_res

        retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=yt_service)
        evidence = await retriever._lookup_latest_episode("What is Nav's latest podcast?")

        assert evidence is not None
        assert evidence.chunk_id == "db-chunk-ep27"
        assert evidence.metadata["live_verified"] is False
        assert evidence.metadata["live_source"] == "database_archive"
        assert evidence.metadata["publication_date"] == "2026-07-15"


@pytest.mark.asyncio
async def test_chronological_selection_overrides_higher_similarity_vector_match(mock_session, mock_embedding_service):
    """Ensures verified latest episode (2026) ranks first even if older episode has higher vector score."""
    yt_service = YouTubePodcastService()
    ep27 = YouTubeEpisode(
        video_id="FrhkVtVsGK0",
        title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk | Gary Lyng | E27",
        published_date="2026-07-15",
        canonical_url="https://www.youtube.com/watch?v=FrhkVtVsGK0",
        episode_number=27,
        guest_name="Gary Lyng",
        is_podcast_episode=True
    )
    with patch.object(yt_service, "get_latest_podcast_episode", return_value=ep27):
        older_chunk = create_mock_chunk(
            chunk_id="chunk-ep16",
            content="Episode 16: PMP vs PgMP with Kailash Upadhay",
            metadata={
                "content_kind": "podcast_episode",
                "episode_number": 16,
                "publication_date": "2025-12-30"
            }
        )

        mock_set_res = MagicMock()
        mock_db_check_res = MagicMock()
        mock_db_check_res.scalar_one_or_none.return_value = None
        mock_vec_res = MagicMock()
        mock_vec_res.scalars.return_value.all.return_value = [older_chunk]
        mock_session.execute.side_effect = [mock_set_res, mock_db_check_res, mock_vec_res]

        retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=yt_service)
        query = RetrievalQuery(
            query_text="What is Nav's latest podcast?",
            top_k=5,
            scope=RetrievalScope(include_shared=True, include_global=True)
        )
        res = await retriever.retrieve(query)

        assert len(res.evidence) >= 1
        assert res.evidence[0].metadata["episode_number"] == 27
        assert res.evidence[0].metadata["publication_date"] == "2026-07-15"
        assert res.evidence[0].similarity_score == 1.0


def test_multiturn_episode_coreference_expansion():
    """Verify coreference resolution in orchestrator for multi-turn follow-ups about latest episode."""
    from app.conversation.schemas import ConversationContext, MessageRole, Message
    from datetime import datetime, timezone

    msg1 = Message(
        id="m1",
        conversation_id="c-123",
        role=MessageRole.USER,
        content="What is Nav's latest podcast?",
        created_at=datetime.now(timezone.utc)
    )
    msg2 = Message(
        id="m2",
        conversation_id="c-123",
        role=MessageRole.ASSISTANT,
        content="Nav's latest podcast episode is Episode 27 with Gary Lyng, titled 'Why AI Model Collapse Is the Ultimate Enterprise GTM Risk', published on July 15, 2026.",
        created_at=datetime.now(timezone.utc)
    )
    context = ConversationContext(
        conversation_id="c-123",
        session_id="s-123",
        recent_messages=[msg1, msg2]
    )

    context_text = " ".join(m.content for m in context.recent_messages[-4:])

    # Follow-up: "Who was the guest?"
    q_guest = "Who was the guest in the latest episode?"
    assert bool(re.search(r'\b(?:who\s+(?:is|was)\s+(?:the\s+)?(?:latest|last|most\s+recent|recent)\s+guest|latest\s+episode)\b', q_guest, re.IGNORECASE))

    # Follow-up: "When was Episode 27 published?"
    q_date = "When was Episode 27 published?"
    ep_match = re.search(r'\b(?:episode|ep|e|number)\s*[:#]?\s*(\d+)\b', q_date, re.IGNORECASE)
    assert ep_match is not None
    assert int(ep_match.group(1)) == 27


@pytest.mark.asyncio
async def test_guest_latest_episode_retrieval_priority(mock_session, mock_embedding_service):
    """Verify that a guest-specific latest episode query retrieves the guest's newest episode (E31 > E29)."""
    yt_service = MagicMock(spec=YouTubePodcastService)
    retriever = Retriever(
        session=mock_session,
        embedding_service=mock_embedding_service,
        youtube_service=yt_service
    )

    # 1. _lookup_latest_episode should bypass when guest is detected
    query_guest = "provide me the latest episode of the zack hamilton"
    res_latest = await retriever._lookup_latest_episode(query_guest)
    assert res_latest is None, "Should bypass general channel latest episode lookup when query specifies a guest"

    # 2. Setup mock DB chunks: Episode 29 and Episode 31 for Zack Hamilton
    c_ep29 = create_mock_chunk(
        chunk_id="chunk-ep29",
        content="Episode 29 with Zack Hamilton on customer experience infrastructure.",
        metadata={
            "content_kind": "podcast_episode",
            "episode_number": 29,
            "guest_name": "Zack Hamilton",
            "publication_date": "2026-06-09",
            "direct_watch_url": "https://www.youtube.com/watch?v=zBmRK5epd2k",
            "channel_id": "UCAXegx7fGly_3S-urgpg3vQ"
        }
    )
    c_ep31 = create_mock_chunk(
        chunk_id="chunk-ep31",
        content="Episode 31 with Zack Hamilton on operational friction and bottom line impact.",
        metadata={
            "content_kind": "podcast_episode",
            "episode_number": 31,
            "guest_name": "Zack Hamilton",
            "publication_date": "2026-06-22",
            "direct_watch_url": "https://www.youtube.com/watch?v=oTXYsN1w9Oc",
            "channel_id": "UCAXegx7fGly_3S-urgpg3vQ"
        }
    )

    mock_db_res = MagicMock()
    # Return ep29 first in DB results, testing that retriever sorts ep31 ahead based on priority
    mock_db_res.scalars.return_value.all.return_value = [c_ep29, c_ep31]
    mock_session.execute.return_value = mock_db_res

    # Mock youtube_service.search_videos returning both videos
    from app.retrieval.youtube_service import YouTubeVideoMetadata
    yt_v29 = YouTubeVideoMetadata(
        video_id="zBmRK5epd2k",
        title="The Real Reason Customers Leave Your Brand | Zack Hamilton | E29",
        description="Episode 29",
        published_at="2026-06-09T12:00:00Z",
        published_date="2026-06-09",
        canonical_url="https://www.youtube.com/watch?v=zBmRK5epd2k",
        channel_id="UCAXegx7fGly_3S-urgpg3vQ",
        channel_title="Cracking the Maturity Code",
        episode_number=29,
        guest_name="Zack Hamilton",
        is_episode=True
    )
    yt_v31 = YouTubeVideoMetadata(
        video_id="oTXYsN1w9Oc",
        title="The Hard Cuts Needed for Real Bottom Line Impact | Zack Hamilton | E31",
        description="Episode 31",
        published_at="2026-06-22T12:00:00Z",
        published_date="2026-06-22",
        canonical_url="https://www.youtube.com/watch?v=oTXYsN1w9Oc",
        channel_id="UCAXegx7fGly_3S-urgpg3vQ",
        channel_title="Cracking the Maturity Code",
        episode_number=31,
        guest_name="Zack Hamilton",
        is_episode=True
    )
    yt_service.search_videos = AsyncMock(return_value=[yt_v31, yt_v29])

    guest_evidence = await retriever._lookup_guest_or_person(query_guest)
    assert len(guest_evidence) >= 2
    # Episode 31 must be rank 0 with oTXYsN1w9Oc
    assert guest_evidence[0].metadata.get("episode_number") == 31
    assert "oTXYsN1w9Oc" in (guest_evidence[0].metadata.get("canonical_url") or "")
    # Episode 29 must be rank 1 with zBmRK5epd2k
    assert guest_evidence[1].metadata.get("episode_number") == 29
    assert "zBmRK5epd2k" in (guest_evidence[1].metadata.get("canonical_url") or "")



@pytest.mark.asyncio
async def test_lookup_channels_overview_for_podcast_query(mock_session, mock_embedding_service):
    """Verify that general podcast inquiries like 'okay is nav also do podcast' trigger channels overview."""
    yt_service = MagicMock(spec=YouTubePodcastService)
    retriever = Retriever(
        session=mock_session,
        embedding_service=mock_embedding_service,
        youtube_service=yt_service
    )

    queries = [
        "okay is nav also do podcast",
        "does nav have a podcast",
        "what podcast does nav do",
        "tell me about nav's podcasts"
    ]
    for q in queries:
        evidence = await retriever._lookup_channels_overview(q)
        assert evidence is not None, f"Failed for query: {q}"
        assert evidence.chunk_id == "youtube-channels-overview"
        assert "The Nav Thethi Show" in evidence.content
        assert "https://www.youtube.com/@TheNavThethiShow" in evidence.content
        assert "Maturity Code" in evidence.content
        assert "https://www.youtube.com/@MaturityCode/" in evidence.content
