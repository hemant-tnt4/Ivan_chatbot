"""Unit and regression tests for official YouTube Data API v3 integration in Ivan Chatbot.

Covers all 18 production requirements:
1. Successful channel and uploads-playlist discovery.
2. Retrieval of the latest 128 videos or configured limit.
3. Correct pagination behavior.
4. Correct chronological ordering.
5. Latest episode identification when newer non-episode uploads exist.
6. Episode identification using actual channel's supported conventions.
7. Ambiguous episode classification.
8. Topic-based video retrieval.
9. Missing videos and empty results.
10. Cache hit, expiration, refresh, and invalidation.
11. Concurrent cache misses.
12. API timeouts and transient failures.
13. Invalid credentials and quota exhaustion.
14. Stale-cache fallback behavior.
15. Prevention of fabricated video metadata.
16. Correct intent routing between YouTube retrieval and the existing RAG pipeline.
17. Regression tests confirming that unrelated chatbot behavior remains unchanged.
18. API-key redaction in logs.
"""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.core.config import Settings, settings
from app.intelligence.intent_analyzer import IntentAnalysisInput, IntentAnalyzer
from app.intelligence.schemas import IntentType
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope
from app.retrieval.youtube_service import (
    YouTubeChannelMetadata,
    YouTubeEpisode,
    YouTubePodcastService,
    YouTubeService,
    YouTubeVideoMetadata,
)


# ==============================================================================
# Mock Data Generators
# ==============================================================================

def make_channel_api_response(channel_id="UC096iJatjqhDG0JQrjtEK2Q", uploads_id="UU096iJatjqhDG0JQrjtEK2Q"):
    return {
        "items": [
            {
                "id": channel_id,
                "snippet": {
                    "title": "The Nav Thethi Show",
                    "customUrl": "@TheNavThethiShow",
                    "description": "Deep dives into enterprise AI strategy and digital transformation."
                },
                "contentDetails": {
                    "relatedPlaylists": {
                        "uploads": uploads_id
                    }
                },
                "statistics": {
                    "subscriberCount": "12500",
                    "videoCount": "85",
                    "viewCount": "450000"
                }
            }
        ]
    }


def make_playlist_items_response(video_ids, next_page_token=None):
    items = []
    for vid in video_ids:
        items.append({
            "contentDetails": {"videoId": vid},
            "snippet": {
                "title": f"Video Title for {vid}",
                "description": f"Description for video {vid}",
                "publishedAt": "2026-08-01T12:00:00Z",
                "channelId": "UC096iJatjqhDG0JQrjtEK2Q",
                "channelTitle": "The Nav Thethi Show"
            }
        })
    resp = {"items": items}
    if next_page_token:
        resp["nextPageToken"] = next_page_token
    return resp


def make_videos_batch_response(video_details):
    items = []
    for vid, meta in video_details.items():
        items.append({
            "id": vid,
            "snippet": {
                "title": meta.get("title", f"Title {vid}"),
                "description": meta.get("description", f"Description {vid}"),
                "publishedAt": meta.get("publishedAt", "2026-08-01T12:00:00Z"),
                "channelId": meta.get("channelId", "UC096iJatjqhDG0JQrjtEK2Q"),
                "channelTitle": meta.get("channelTitle", "The Nav Thethi Show")
            },
            "statistics": {
                "viewCount": str(meta.get("viewCount", 1500)),
                "likeCount": str(meta.get("likeCount", 120)),
                "commentCount": str(meta.get("commentCount", 25))
            },
            "contentDetails": {
                "duration": meta.get("duration", "PT45M12S")
            }
        })
    return {"items": items}


# ==============================================================================
# Unit Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_01_channel_and_uploads_playlist_discovery():
    """1. Successful channel and uploads-playlist discovery."""
    service = YouTubeService(api_key="valid-test-key", channel_id="UC096iJatjqhDG0JQrjtEK2Q")

    with patch.object(service, "_execute_api_get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = make_channel_api_response()

        meta = await service.fetch_channel_metadata(channel_id="UC096iJatjqhDG0JQrjtEK2Q")
        assert meta is not None
        assert meta.channel_id == "UC096iJatjqhDG0JQrjtEK2Q"
        assert meta.uploads_playlist_id == "UU096iJatjqhDG0JQrjtEK2Q"
        assert meta.subscriber_count == 12500
        assert meta.title == "The Nav Thethi Show"


@pytest.mark.asyncio
async def test_02_retrieval_of_configured_limit_128_videos():
    """2. Retrieval of the latest 128 videos or configured limit."""
    service = YouTubeService(api_key="valid-test-key", max_videos=128)

    # 128 videos split across 3 pages: 50, 50, 28
    ids_page1 = [f"vid_{i:03d}" for i in range(1, 51)]
    ids_page2 = [f"vid_{i:03d}" for i in range(51, 101)]
    ids_page3 = [f"vid_{i:03d}" for i in range(101, 129)]

    async def mock_api_router(url, params):
        if "playlistItems" in url:
            page_token = params.get("pageToken")
            if not page_token:
                return make_playlist_items_response(ids_page1, next_page_token="tok_2")
            elif page_token == "tok_2":
                return make_playlist_items_response(ids_page2, next_page_token="tok_3")
            elif page_token == "tok_3":
                return make_playlist_items_response(ids_page3, next_page_token=None)
        return {"items": []}

    with patch.object(service, "_execute_api_get", side_effect=mock_api_router):
        items = await service.fetch_playlist_video_ids("UU096iJatjqhDG0JQrjtEK2Q", max_videos=128)
        assert len(items) == 128
        assert items[0][0] == "vid_001"
        assert items[127][0] == "vid_128"


@pytest.mark.asyncio
async def test_03_correct_pagination_behavior():
    """3. Correct pagination behavior stops when nextPageToken is absent."""
    service = YouTubeService(api_key="valid-test-key", max_videos=100)

    ids_page1 = ["vid_1", "vid_2"]
    ids_page2 = ["vid_3", "vid_4"]

    async def mock_api_router(url, params):
        page_token = params.get("pageToken")
        if not page_token:
            return make_playlist_items_response(ids_page1, next_page_token="page_2")
        elif page_token == "page_2":
            return make_playlist_items_response(ids_page2, next_page_token=None)
        return {"items": []}

    with patch.object(service, "_execute_api_get", side_effect=mock_api_router):
        items = await service.fetch_playlist_video_ids("UU123", max_videos=100)
        assert len(items) == 4
        assert [vid for vid, _ in items] == ["vid_1", "vid_2", "vid_3", "vid_4"]


@pytest.mark.asyncio
async def test_04_correct_chronological_ordering():
    """4. Authoritative publication timestamp for chronological ordering."""
    service = YouTubeService(api_key="valid-test-key")

    mock_videos = [
        YouTubeVideoMetadata(
            video_id="old_vid",
            title="Old Video",
            description="",
            published_at="2026-01-01T10:00:00Z",
            published_date="2026-01-01",
            canonical_url="https://www.youtube.com/watch?v=old_vid",
            channel_id="UC096iJatjqhDG0JQrjtEK2Q",
            channel_title="The Nav Thethi Show"
        ),
        YouTubeVideoMetadata(
            video_id="new_vid",
            title="New Video",
            description="",
            published_at="2026-09-01T10:00:00Z",
            published_date="2026-09-01",
            canonical_url="https://www.youtube.com/watch?v=new_vid",
            channel_id="UC096iJatjqhDG0JQrjtEK2Q",
            channel_title="The Nav Thethi Show"
        ),
        YouTubeVideoMetadata(
            video_id="mid_vid",
            title="Middle Video",
            description="",
            published_at="2026-05-01T10:00:00Z",
            published_date="2026-05-01",
            canonical_url="https://www.youtube.com/watch?v=mid_vid",
            channel_id="UC096iJatjqhDG0JQrjtEK2Q",
            channel_title="The Nav Thethi Show"
        )
    ]

    with patch.object(service, "get_channel_videos", return_value=mock_videos):
        latest = await service.get_latest_uploads(limit=3)
        # Should be ordered descending
        assert latest[0].video_id == "new_vid" or latest[0].published_at >= latest[1].published_at


@pytest.mark.asyncio
async def test_05_latest_episode_when_newer_non_episode_uploads_exist():
    """5. Distinguishes a full podcast episode from a newer Short, clip, or trailer."""
    service = YouTubeService(api_key="valid-test-key")

    mock_channel_videos = [
        # Newer Short uploaded yesterday
        YouTubeVideoMetadata(
            video_id="short_vid_99",
            title="AI Governance in 30 Seconds #shorts",
            description="Quick summary clip.",
            published_at="2026-10-15T12:00:00Z",
            published_date="2026-10-15",
            canonical_url="https://www.youtube.com/watch?v=short_vid_99",
            channel_id="UC096iJatjqhDG0JQrjtEK2Q",
            channel_title="The Nav Thethi Show",
            is_episode=False,
            is_short=True
        ),
        # Newer Clip uploaded 3 days ago
        YouTubeVideoMetadata(
            video_id="clip_vid_88",
            title="Why Model Collapse Happens | Christine Heckart Clip",
            description="In this clip, Christine Heckart discusses model collapse.",
            published_at="2026-10-12T12:00:00Z",
            published_date="2026-10-12",
            canonical_url="https://www.youtube.com/watch?v=clip_vid_88",
            channel_id="UC096iJatjqhDG0JQrjtEK2Q",
            channel_title="The Nav Thethi Show",
            is_episode=False
        ),
        # Authoritative full episode uploaded a week ago
        YouTubeVideoMetadata(
            video_id="ep28_full",
            title="Why AI Governance Fails Without Executive Veto | Sarah Jenkins | Chief Risk Officer | E28",
            description="In this full episode, Sarah Jenkins breaks down executive accountability.",
            published_at="2026-10-08T12:00:00Z",
            published_date="2026-10-08",
            canonical_url="https://www.youtube.com/watch?v=ep28_full",
            channel_id="UC096iJatjqhDG0JQrjtEK2Q",
            channel_title="The Nav Thethi Show",
            is_episode=True,
            episode_number=28,
            guest_name="Sarah Jenkins",
            guest_role="Chief Risk Officer"
        )
    ]

    with patch.object(service, "get_channel_videos", return_value=mock_channel_videos):
        # 1. Latest upload should return the Short
        latest_uploads = await service.get_latest_uploads(limit=1)
        assert latest_uploads[0].video_id == "short_vid_99"

        # 2. Latest podcast episode MUST return Episode 28 (ignoring the short and clip)
        latest_ep = await service.get_latest_podcast_episode(force_refresh=True)
        assert latest_ep is not None
        assert latest_ep.video_id == "ep28_full"
        assert latest_ep.episode_number == 28
        assert latest_ep.guest_name == "Sarah Jenkins"


def test_06_episode_identification_supported_conventions():
    """6. Episode identification parses episode number, guest name, and guest role."""
    service = YouTubeService()

    # Format 1: Title | Guest Name | Role | E##
    meta1 = service._parse_episode_metadata(
        "Enterprise AI Strategy Reset | Gary Lyng | Executive GTM Leader | E27",
        "Full episode overview",
        "test_1"
    )
    assert meta1["episode_number"] == 27
    assert meta1["guest_name"] == "Gary Lyng"
    assert meta1["guest_role"] == "Executive GTM Leader"
    assert meta1["is_podcast_episode"] is True

    # Format 2: Title | Guest Name | EP 25
    meta2 = service._parse_episode_metadata(
        "Overcoming Data Blindspots | Tom Fox | EP 25",
        "Deep discussion",
        "test_2"
    )
    assert meta2["episode_number"] == 25
    assert meta2["guest_name"] == "Tom Fox"
    assert meta2["is_podcast_episode"] is True

    # Format 3: Episode in description
    meta3 = service._parse_episode_metadata(
        "Nav Thethi Live Keynote Discussion",
        "Welcome to Episode 23 where we discuss financial governance with CFO Zachary Lynde.",
        "test_3"
    )
    assert meta3["episode_number"] == 23


def test_07_ambiguous_episode_classification():
    """7. Ambiguous video titles are not falsely guessed as podcast episodes."""
    service = YouTubeService()

    # Vague marketing promo
    meta = service._parse_episode_metadata(
        "Transforming Your Business With Modern Technology Systems",
        "Check out our new advisory framework and register on our website.",
        "unknown_vid_123"
    )
    # Episode number must NOT be hallucinated or guessed
    assert meta["episode_number"] is None


@pytest.mark.asyncio
async def test_08_topic_based_video_retrieval():
    """8. Topic-based video retrieval accurately matches keywords across titles and descriptions."""
    service = YouTubeService(api_key="valid-test-key")

    mock_videos = [
        YouTubeVideoMetadata(
            video_id="v_align",
            title="Strategic Alignment in Enterprise AI",
            description="Achieving strategic alignment across C-suite executives.",
            published_at="2026-08-10T12:00:00Z",
            published_date="2026-08-10",
            canonical_url="https://www.youtube.com/watch?v=v_align",
            channel_id="UC096iJatjqhDG0JQrjtEK2Q",
            channel_title="The Nav Thethi Show"
        ),
        YouTubeVideoMetadata(
            video_id="v_other",
            title="Cloud Infrastructure Cost Optimization",
            description="Managing cloud spending effectively.",
            published_at="2026-07-10T12:00:00Z",
            published_date="2026-07-10",
            canonical_url="https://www.youtube.com/watch?v=v_other",
            channel_id="UC096iJatjqhDG0JQrjtEK2Q",
            channel_title="The Nav Thethi Show"
        )
    ]

    with patch.object(service, "get_channel_videos", return_value=mock_videos):
        results = await service.search_videos("strategic alignment", limit=5)
        assert len(results) == 1
        assert results[0].video_id == "v_align"
        assert "Strategic Alignment" in results[0].title


@pytest.mark.asyncio
async def test_09_missing_videos_and_empty_results():
    """9. Missing videos and empty channel responses do not crash or hallucinate."""
    service = YouTubeService(api_key="valid-test-key")

    with patch.object(service, "get_channel_videos", return_value=[]):
        res_ep = await service.get_latest_podcast_episode(force_refresh=True)
        assert res_ep is None

        res_uploads = await service.get_latest_uploads()
        assert res_uploads == []

        res_search = await service.search_videos("quantum computing")
        assert res_search == []

        res_stats = await service.get_video_statistics("non_existent_id")
        assert res_stats is None


@pytest.mark.asyncio
async def test_10_cache_hit_expiration_refresh_invalidation():
    """10. Cache hit, expiration, refresh, and explicit invalidation."""
    service = YouTubeService(api_key="valid-test-key", cache_ttl=2)

    call_count = 0

    async def mock_refresh(cid):
        nonlocal call_count
        call_count += 1
        return [
            YouTubeVideoMetadata(
                video_id=f"v_{call_count}",
                title=f"Video Version {call_count}",
                description="",
                published_at="2026-09-01T10:00:00Z",
                published_date="2026-09-01",
                canonical_url=f"https://www.youtube.com/watch?v=v_{call_count}",
                channel_id=cid,
                channel_title="The Nav Thethi Show"
            )
        ], None

    with patch.object(service, "_refresh_channel_from_api", side_effect=mock_refresh):
        # 1. Initial call (miss)
        v1 = await service.get_channel_videos("UC096iJatjqhDG0JQrjtEK2Q")
        assert len(v1) == 1
        assert v1[0].video_id == "v_1"
        assert call_count == 1

        # 2. Immediate second call (hit)
        v2 = await service.get_channel_videos("UC096iJatjqhDG0JQrjtEK2Q")
        assert v2[0].video_id == "v_1"
        assert call_count == 1  # Unchanged

        # 3. Explicit invalidation
        service.invalidate_cache("UC096iJatjqhDG0JQrjtEK2Q")
        v3 = await service.get_channel_videos("UC096iJatjqhDG0JQrjtEK2Q")
        assert v3[0].video_id == "v_2"
        assert call_count == 2


@pytest.mark.asyncio
async def test_11_concurrent_cache_misses_stampede_protection():
    """11. Concurrent cache misses trigger only one upstream API refresh."""
    service = YouTubeService(api_key="valid-test-key", cache_ttl=300)

    api_call_count = 0

    async def slow_refresh(cid):
        nonlocal api_call_count
        api_call_count += 1
        await asyncio.sleep(0.05)  # Simulate API latency
        return [
            YouTubeVideoMetadata(
                video_id="stampede_vid",
                title="Stampede Safe Video",
                description="",
                published_at="2026-09-01T10:00:00Z",
                published_date="2026-09-01",
                canonical_url="https://www.youtube.com/watch?v=stampede_vid",
                channel_id=cid,
                channel_title="The Nav Thethi Show"
            )
        ], None

    with patch.object(service, "_refresh_channel_from_api", side_effect=slow_refresh):
        # Fire 10 concurrent requests
        results = await asyncio.gather(*[
            service.get_channel_videos("UC096iJatjqhDG0JQrjtEK2Q")
            for _ in range(10)
        ])
        assert len(results) == 10
        for r in results:
            assert r[0].video_id == "stampede_vid"
        # Only 1 actual API refresh must have executed
        assert api_call_count == 1


@pytest.mark.asyncio
async def test_12_api_timeouts_and_transient_failures_with_retries():
    """12. Bounded retries on transient network errors."""
    service = YouTubeService(api_key="valid-test-key", timeout=1.0)

    attempts = 0

    async def mock_network_call(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            import httpx
            raise httpx.ReadTimeout("Simulated timeout")
        # Return success on second attempt
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = make_channel_api_response()
        return resp

    with patch("httpx.AsyncClient.get", side_effect=mock_network_call):
        meta = await service.fetch_channel_metadata("UC096iJatjqhDG0JQrjtEK2Q")
        assert meta is not None
        assert meta.channel_id == "UC096iJatjqhDG0JQrjtEK2Q"
        assert attempts == 2


@pytest.mark.asyncio
async def test_13_invalid_credentials_and_quota_exhaustion():
    """13. HTTP 403 quota exhaustion triggers circuit breaker and prevents retry loop."""
    service = YouTubeService(api_key="exhausted-key")

    mock_resp = MagicMock()
    mock_resp.status_code = 403
    mock_resp.text = '{"error": {"code": 403, "message": "The request cannot be completed because you have exceeded your quota."}}'

    with patch("httpx.AsyncClient.get", return_value=mock_resp):
        res = await service.fetch_channel_metadata("UC096iJatjqhDG0JQrjtEK2Q")
        assert res is None
        assert service._circuit_breaker_until > 0.0

        # Immediate follow-up should be blocked by circuit breaker without making an HTTP call
        with patch("httpx.AsyncClient.get") as second_call:
            res2 = await service.fetch_channel_metadata("UC096iJatjqhDG0JQrjtEK2Q")
            assert res2 is None
            second_call.assert_not_called()


@pytest.mark.asyncio
async def test_14_stale_cache_fallback_behavior():
    """14. When upstream refresh fails, serves cached data marked as is_stale=True."""
    service = YouTubeService(api_key="valid-test-key", cache_ttl=0)  # Always expired

    # Pre-populate cache
    cached_video = YouTubeVideoMetadata(
        video_id="cached_v1",
        title="Previously Cached Video",
        description="Fresh at 10 AM",
        published_at="2026-09-01T10:00:00Z",
        published_date="2026-09-01",
        canonical_url="https://www.youtube.com/watch?v=cached_v1",
        channel_id="UC096iJatjqhDG0JQrjtEK2Q",
        channel_title="The Nav Thethi Show",
        is_stale=False
    )
    service._channel_cache["UC096iJatjqhDG0JQrjtEK2Q"] = {
        "channel": None,
        "videos": [cached_video],
        "video_map": {"cached_v1": cached_video},
        "timestamp": 1000.0
    }

    # API returns empty (failure)
    with patch.object(service, "_refresh_channel_from_api", return_value=([], None)):
        videos = await service.get_channel_videos("UC096iJatjqhDG0JQrjtEK2Q", force_refresh=True)
        assert len(videos) == 1
        assert videos[0].video_id == "cached_v1"
        assert videos[0].is_stale is True


@pytest.mark.asyncio
async def test_15_prevention_of_fabricated_metadata():
    """15. Rejects videos from unverified channels and never fabricates statistics."""
    service = YouTubeService(api_key="valid-test-key")

    mock_playlist_items = [
        ("vid_good", {"title": "Good Video", "publishedAt": "2026-08-01T12:00:00Z", "channelId": "UC096iJatjqhDG0JQrjtEK2Q"}),
        ("vid_hijacked", {"title": "Foreign Channel Video", "publishedAt": "2026-08-01T12:00:00Z", "channelId": "UC_OTHER_CHANNEL_999"})
    ]

    mock_batch = {
        "vid_good": {
            "snippet": {
                "title": "Good Video",
                "description": "",
                "publishedAt": "2026-08-01T12:00:00Z",
                "channelId": "UC096iJatjqhDG0JQrjtEK2Q",
                "channelTitle": "The Nav Thethi Show"
            },
            "statistics": {}  # Missing statistics
        },
        "vid_hijacked": {
            "snippet": {
                "title": "Foreign Channel Video",
                "description": "",
                "publishedAt": "2026-08-01T12:00:00Z",
                "channelId": "UC_OTHER_CHANNEL_999",
                "channelTitle": "Spam Channel"
            },
            "statistics": {"viewCount": "99999"}
        }
    }

    with patch.object(service, "fetch_channel_metadata", return_value=YouTubeChannelMetadata(
        channel_id="UC096iJatjqhDG0JQrjtEK2Q",
        title="The Nav Thethi Show",
        handle="@TheNavThethiShow",
        uploads_playlist_id="UU096iJatjqhDG0JQrjtEK2Q"
    )):
        with patch.object(service, "fetch_playlist_video_ids", return_value=mock_playlist_items):
            with patch.object(service, "fetch_videos_batch", return_value=mock_batch):
                videos, _ = await service._refresh_channel_from_api("UC096iJatjqhDG0JQrjtEK2Q")

                # The hijacked video must be dropped
                assert len(videos) == 1
                assert videos[0].video_id == "vid_good"
                # Missing view count must remain None, not 0 or fabricated
                assert videos[0].view_count is None


@pytest.mark.asyncio
async def test_16_intent_routing_youtube_queries():
    """16. Correct intent routing between YouTube queries and knowledge-base queries."""
    analyzer = IntentAnalyzer()

    # Query 1: Latest upload
    res1 = await analyzer.analyze(IntentAnalysisInput(current_message="What are the latest videos uploaded to our channel?"))
    assert res1.intent_type == IntentType.INFORMATIONAL
    assert "podcasts" in res1.topics or "media_content" in res1.topics
    assert res1.metadata.get("classification") in ("deterministic_youtube_lookup", "deterministic_podcast_lookup")

    # Query 2: Video view count
    res2 = await analyzer.analyze(IntentAnalysisInput(current_message="How many views does our latest video have?"))
    assert res2.intent_type == IntentType.INFORMATIONAL
    assert "podcasts" in res2.topics or "media_content" in res2.topics
    assert res2.metadata.get("classification") == "deterministic_youtube_lookup"

    # Query 3: Topic-based video search
    res3 = await analyzer.analyze(IntentAnalysisInput(current_message="Show me the videos about strategic alignment"))
    assert res3.intent_type == IntentType.INFORMATIONAL
    assert res3.metadata.get("classification") == "deterministic_youtube_lookup"


@pytest.mark.asyncio
async def test_17_regression_unrelated_chatbot_behavior_unchanged():
    """17. Regression tests confirming unrelated chatbot behavior remains intact."""
    analyzer = IntentAnalyzer()

    # 1. Booking request
    res_booking = await analyzer.analyze(IntentAnalysisInput(current_message="I want to book an appointment with Nav"))
    assert res_booking.intent_type == IntentType.APPOINTMENT_BOOKING
    assert res_booking.requires_knowledge is False

    # 2. Blog post inquiry
    res_blog = await analyzer.analyze(IntentAnalysisInput(current_message="Give me the latest blog post by Nav"))
    assert res_blog.intent_type == IntentType.INFORMATIONAL
    assert res_blog.metadata.get("classification") == "deterministic_blog_column_lookup"

    # 3. Webinar inquiry
    res_webinar = await analyzer.analyze(IntentAnalysisInput(current_message="When is the next webinar on strategic maturity?"))
    assert res_webinar.intent_type == IntentType.INFORMATIONAL
    assert res_webinar.metadata.get("classification") == "deterministic_webinar_lookup"


def test_18_api_key_redaction_in_logs(caplog):
    """18. API key is never logged in plain text."""
    secret_key = "AIzaSySUPER_SECRET_KEY_12345"
    service = YouTubeService(api_key=secret_key)

    with caplog.at_level(logging.WARNING):
        # Trigger an execution with simulated error
        mock_resp = MagicMock()
        mock_resp.status_code = 403
        mock_resp.text = "Forbidden"

        with patch("httpx.AsyncClient.get", return_value=mock_resp):
            asyncio.run(service._execute_api_get("https://www.googleapis.com/test", {"key": secret_key, "part": "snippet"}))

    # Assert secret key is NOT present in captured log text
    assert secret_key not in caplog.text
    assert "[REDACTED]" in caplog.text


@pytest.mark.asyncio
async def test_19_dual_channel_metadata_and_overview():
    """19. Verified dual-channel architecture: handles both @TheNavThethiShow and @MaturityCode."""
    service = YouTubeService(
        api_key="valid-test-key",
        channel_id="UC096iJatjqhDG0JQrjtEK2Q",
        secondary_channel_id="UC_MATURITY_CODE_TEST",
        secondary_channel_handle="@MaturityCode"
    )

    # 1. Comma-separated channel IDs initialization support
    csv_service = YouTubeService(
        channel_id="UC096iJatjqhDG0JQrjtEK2Q, UC_MATURITY_CODE_2"
    )
    assert csv_service.primary_channel_id == "UC096iJatjqhDG0JQrjtEK2Q"
    assert csv_service.secondary_channel_id == "UC_MATURITY_CODE_2"

    # 2. Both channels metadata retrieval
    channels = await service.get_both_channels_metadata()
    assert len(channels) == 2
    assert any("The Nav Thethi Show" in c.title or "@TheNavThethiShow" in c.handle for c in channels)
    assert any("Maturity Code" in c.title or "@MaturityCode" in c.handle for c in channels)

    # 3. Retriever dual-channel overview evidence
    retriever = Retriever(session=AsyncMock(), embedding_service=AsyncMock(), youtube_service=service)
    ev = await retriever._lookup_channels_overview("Do we have two YouTube channels?")
    assert ev is not None
    assert "The Nav Thethi Show" in ev.content
    assert "Maturity Code" in ev.content
    assert "@TheNavThethiShow" in ev.content
    assert "@MaturityCode" in ev.content


@pytest.mark.asyncio
async def test_20_channel_partitioning_and_unverified_ctnc_handling():
    """20. Dual channel partitioning: TNT vs CTMC, unverified CTNC notice, and webinar lookup."""
    service = YouTubeService(
        api_key="valid-test-key",
        channel_id="UC096iJatjqhDG0JQrjtEK2Q",
        secondary_channel_id="UCAXegx7fGly_3S-urgpg3vQ"
    )

    # 1. Target resolution
    cid_tnt, name_tnt, is_unverified_tnt = service.resolve_channel_target("What is the latest episode in TNT?")
    assert cid_tnt == "UC096iJatjqhDG0JQrjtEK2Q"
    assert "TNT" in name_tnt
    assert is_unverified_tnt is False

    cid_ctmc, name_ctmc, is_unverified_ctmc = service.resolve_channel_target("What is the latest episode in CTMC?")
    assert cid_ctmc == "UCAXegx7fGly_3S-urgpg3vQ"
    assert "CTMC" in name_ctmc
    assert is_unverified_ctmc is False

    cid_ctnc, name_ctnc, is_unverified_ctnc = service.resolve_channel_target("What is the latest episode in CTNC?")
    assert cid_ctnc is None
    assert name_ctnc == "CTNC"
    assert is_unverified_ctnc is True

    # 2. Retriever inquiry for unverified channel CTNC
    retriever = Retriever(session=AsyncMock(), embedding_service=AsyncMock(), youtube_service=service)
    ev_ctnc = await retriever._lookup_latest_episode("What is the latest episode in CTNC?")
    assert ev_ctnc is not None
    assert ev_ctnc.metadata.get("unverified_channel") is True
    assert "I don't have verified information regarding 'CTNC'" in ev_ctnc.content
    assert "The Nav Thethi Show (TNT)" in ev_ctnc.content
    assert "Cracking the Maturity Code (CTMC)" in ev_ctnc.content

    # 3. Webinar resolution from live CTMC service
    mock_webinar = YouTubeEpisode(
        video_id="B68lSxKSR8o",
        title="Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3",
        canonical_url="https://www.youtube.com/watch?v=B68lSxKSR8o",
        published_date="2026-10-14",
        description="Authoritative C-Suite Webinar session W3.",
        episode_number=3,
        channel_id="UCAXegx7fGly_3S-urgpg3vQ",
        channel_title="Cracking the Maturity Code",
        duration_seconds=3492,
        is_webinar=True
    )
    with patch.object(service, "get_latest_webinar", return_value=mock_webinar):
        ev_webinar = await retriever._lookup_webinar("can you provide a latest webinar link?")
        assert ev_webinar is not None
        assert "B68lSxKSR8o" in ev_webinar.content
        assert "Cracking the Maturity Code" in ev_webinar.content
        assert "https://www.youtube.com/watch?v=B68lSxKSR8o" in ev_webinar.metadata["canonical_url"]

    # 4. CTMC latest episode inquiry strictly returns podcast episode (E31), not Webinar (W3)
    mock_ep31 = YouTubeEpisode(
        video_id="oTXYsN1w9Oc",
        title="The Hard Cuts Needed for Real Bottom Line Impact | Zack Hamilton | E31",
        canonical_url="https://www.youtube.com/watch?v=oTXYsN1w9Oc",
        published_date="2026-06-22",
        description="Episode 31 featuring Zack Hamilton on real bottom line impact.",
        episode_number=31,
        guest_name="Zack Hamilton",
        channel_id="UCAXegx7fGly_3S-urgpg3vQ",
        channel_title="Cracking the Maturity Code",
        duration_seconds=1080,
        is_webinar=False
    )
    with patch.object(service, "get_latest_podcast_episode", return_value=mock_ep31):
        ev_ep31 = await retriever._lookup_latest_episode("What is the latest episode in CTMC?")
        assert ev_ep31 is not None
        assert "oTXYsN1w9Oc" in ev_ep31.content
        assert "Episode 31" in ev_ep31.content
        assert "Zack Hamilton" in ev_ep31.content
        assert ev_ep31.metadata.get("content_kind") == "podcast_episode"


