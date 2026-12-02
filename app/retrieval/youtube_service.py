"""Production-grade YouTube Data API v3 service, metadata resolver, and cache for Ivan Chatbot.

Supports official channels:
1) The Nav Thethi Show (@TheNavThethiShow) — podcasts, interviews, and episodes.
2) Maturity Code (@MaturityCode) — executive webinars, webinar sessions, and video discourse.
"""

import asyncio
import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

from app.core.config import settings
from app.retrieval.entity_matching import (
    match_person_entity,
    names_conflict,
    get_first_and_last_names,
    detect_query_entities,
    KNOWN_GUESTS,
    GUEST_ALIASES,
    normalize_entity_name
)

logger = logging.getLogger(__name__)


@dataclass
class YouTubeVideoMetadata:
    """Canonical metadata for a video retrieved from YouTube."""
    video_id: str
    title: str
    description: str
    published_at: str  # Full ISO 8601 string
    published_date: str  # YYYY-MM-DD
    canonical_url: str  # https://www.youtube.com/watch?v={video_id}
    channel_id: str
    channel_title: str
    view_count: Optional[int] = None
    like_count: Optional[int] = None
    comment_count: Optional[int] = None
    duration: Optional[str] = None
    duration_seconds: int = 0
    is_episode: bool = False
    is_short: bool = False
    is_webinar: bool = False
    episode_number: Optional[int] = None
    guest_name: Optional[str] = None
    guest_role: Optional[str] = None
    live_source: str = "youtube_api"  # "youtube_api" | "youtube_cache" | "youtube_rss"
    is_stale: bool = False


@dataclass
class YouTubeChannelMetadata:
    """Metadata for an official YouTube channel."""
    channel_id: str
    title: str
    handle: str
    uploads_playlist_id: str
    subscriber_count: Optional[int] = None
    video_count: Optional[int] = None
    view_count: Optional[int] = None
    description: str = ""
    is_stale: bool = False


@dataclass
class YouTubeEpisode:
    """Dataclass representing a classified podcast episode or webinar."""
    video_id: str
    title: str
    published_date: str  # YYYY-MM-DD
    published_datetime: Optional[str] = None  # Full ISO 8601 string
    canonical_url: str = ""  # https://www.youtube.com/watch?v={video_id}
    episode_number: Optional[int] = None
    guest_name: Optional[str] = None
    guest_role: Optional[str] = None
    description: str = ""
    transcript: Optional[str] = None
    duration_seconds: int = 0
    is_podcast_episode: bool = True
    is_webinar: bool = False
    live_source: str = "youtube_api"
    view_count: Optional[int] = None
    like_count: Optional[int] = None
    channel_id: str = ""
    channel_title: str = ""
    is_stale: bool = False


def parse_iso8601_duration(duration_str: Optional[str]) -> int:
    """Parse ISO 8601 duration (e.g. PT1H0M58S, PT59S, PT15M) into integer seconds."""
    if not duration_str or not isinstance(duration_str, str):
        return 0
    m = re.match(r'^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$', duration_str.strip())
    if not m:
        return 0
    hours = int(m.group(1) or 0)
    minutes = int(m.group(2) or 0)
    seconds = int(m.group(3) or 0)
    return hours * 3600 + minutes * 60 + seconds


class YouTubeService:
    """
    Production-grade YouTube Data API v3 service.
    
    Features:
    - Official YouTube Data API v3 playlist and video batching (quota-efficient).
    - Multi-channel support (@TheNavThethiShow and @MaturityCode).
    - Asynchronous in-memory TTL caching with stampede protection (asyncio.Lock).
    - Authoritative episode identification vs general upload classification.
    - Stale-while-revalidate / graceful fallback on upstream timeouts or quota limits.
    - Strict credential protection and sanitization in logs.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        channel_id: Optional[str] = None,
        channel_handle: Optional[str] = None,
        secondary_channel_id: Optional[str] = None,
        secondary_channel_handle: Optional[str] = None,
        cache_ttl: Optional[int] = None,
        max_videos: Optional[int] = None,
        timeout: Optional[float] = None,
        episode_playlist_id: Optional[str] = None
    ):
        raw_key = api_key
        if raw_key is None and hasattr(settings, "YOUTUBE_API_KEY"):
            raw_key = (
                settings.YOUTUBE_API_KEY.get_secret_value()
                if hasattr(settings.YOUTUBE_API_KEY, "get_secret_value")
                else str(settings.YOUTUBE_API_KEY)
            )
        self.api_key = (raw_key or "").strip()

        raw_primary = (
            channel_id
            or getattr(settings, "YOUTUBE_NAV_SHOW_CHANNEL_ID", "")
            or getattr(settings, "YOUTUBE_CHANNEL_ID", "UC096iJatjqhDG0JQrjtEK2Q")
        )
        raw_secondary = secondary_channel_id

        # Support comma-separated channel IDs in channel_id or YOUTUBE_CHANNEL_ID (Channel 1, Channel 2)
        if "," in raw_primary:
            cids = [c.strip() for c in raw_primary.split(",") if c.strip()]
            self.primary_channel_id = cids[0]
            if len(cids) > 1 and not raw_secondary:
                raw_secondary = cids[1]
        else:
            self.primary_channel_id = raw_primary.strip()

        if not raw_secondary:
            raw_secondary = (
                getattr(settings, "YOUTUBE_CTMC_CHANNEL_ID", "")
                or getattr(settings, "YOUTUBE_SECONDARY_CHANNEL_ID", "")
            )

        self.primary_channel_handle = channel_handle or getattr(settings, "YOUTUBE_CHANNEL_HANDLE", "@TheNavThethiShow")
        self.secondary_channel_id = (raw_secondary or "").strip()
        self.secondary_channel_handle = secondary_channel_handle or getattr(settings, "YOUTUBE_SECONDARY_CHANNEL_HANDLE", "@MaturityCode")

        # Fallback alias for backward compatibility
        self.channel_id = self.primary_channel_id
        self.channel_handle = self.primary_channel_handle

        self.cache_ttl = cache_ttl or getattr(settings, "YOUTUBE_CACHE_TTL_SECONDS", 300)
        self.max_videos = max_videos or getattr(settings, "YOUTUBE_MAX_VIDEOS", 128)
        self.timeout = timeout or getattr(settings, "YOUTUBE_TIMEOUT_SECONDS", 8.0)
        self.episode_playlist_id = episode_playlist_id or getattr(settings, "YOUTUBE_EPISODE_PLAYLIST_ID", "PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG")

        # Cache storage: channel_id -> { "channel": ..., "videos": [...], "video_map": {...}, "timestamp": float }
        self._channel_cache: Dict[str, Dict[str, Any]] = {}
        self._cached_latest_episode: Optional[YouTubeEpisode] = None
        self._cache_timestamp: float = 0.0
        self._cached_channel_id: Optional[str] = self.primary_channel_id

        # Concurrency control
        self._lock = asyncio.Lock()
        self._circuit_breaker_until: float = 0.0

        # Observability metrics
        self._metrics = {
            "api_requests": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "stale_fallbacks": 0,
            "quota_errors": 0,
            "total_latency_ms": 0.0
        }

        # Known archive mapping for historical episode metadata
        self._archive_enrichment: Dict[str, Dict[str, Any]] = {
            "FrhkVtVsGK0": {"episode_number": 27, "guest_name": "Gary Lyng", "guest_role": "Executive GTM Leader"},
            "UkSgGhiPec4": {"episode_number": 26, "guest_name": "Gary Lyng", "guest_role": "Executive GTM Leader"},
            "UU8BNp3UYak": {"episode_number": 25, "guest_name": "Gary Lyng", "guest_role": "Executive GTM Leader"},
            "Kc6lQXWizwc": {"episode_number": 24, "guest_name": "Tom Fox", "guest_role": "CCO"},
            "WexesGjooiY": {"episode_number": 23, "guest_name": "Zachary Lynde", "guest_role": "CFO"},
            "Mp3F4opYVHs": {"episode_number": 22, "guest_name": "Russ Finney", "guest_role": "Director, McCombs, UT Austin"},
            "AZVrE1yqpU8": {"episode_number": 21, "guest_name": "Elizabeth Maxson", "guest_role": "CMO"},
            "Uv8jrBfEzMc": {"episode_number": 20, "guest_name": "Dr. David Gruder", "guest_role": "Psychologist"},
            "hTENHi-AFpM": {"episode_number": 19, "guest_name": "Dr. Dennis Cummins", "guest_role": "Speaking Coach"},
            "bLrE5pS7By4": {"episode_number": 18, "guest_name": "Ralph Vasami", "guest_role": "CSO"},
            "rYvHRqjMr-k": {"episode_number": 17, "guest_name": "Christine Heckart", "guest_role": "CEO"},
            "bB7FG8POxJQ": {"episode_number": 16, "guest_name": "Kailash Upadhay", "guest_role": "PMI Trainer"},
            "oxcKCAV6N6I": {"episode_number": 19, "guest_name": "Bill Schmarzo", "guest_role": "AI & Big Data Strategist", "show_name": "Cracking the Maturity Code"},
            "z55zAiQcdWc": {"episode_number": 18, "guest_name": "Hong Yi Lim", "guest_role": "CEO & Digital Transformation Leader", "show_name": "Cracking the Maturity Code"},
            "m2rEnj4Rf6g": {"episode_number": 20, "guest_name": "Tabitha Dunn", "guest_role": "Global Executive CX Leader", "show_name": "Cracking the Maturity Code"},
            "zBmRK5epd2k": {"episode_number": 29, "guest_name": "Zack Hamilton", "guest_role": "Creator, Experience Performance System", "show_name": "Cracking the Maturity Code"},
            "oTXYsN1w9Oc": {"episode_number": 31, "guest_name": "Zack Hamilton", "guest_role": "Creator, Experience Performance System", "show_name": "Cracking the Maturity Code"},
            "BQgSVfcMKPE": {"episode_number": 32, "guest_name": "Dr. Sam Khoze", "guest_role": "CEO, CrowdGen AI", "show_name": "Cracking the Maturity Code"},
            "FQkyREY7z5E": {"episode_number": 1, "guest_name": "Olga V. Mack", "guest_role": "CEO, TermScout", "show_name": "The Nav Thethi Show"}
        }

    # -------------------------------------------------------------------------
    # Channel ID Resolution & Discovery
    # -------------------------------------------------------------------------
    async def resolve_channel_id(self, channel_handle_or_url: Optional[str] = None) -> str:
        """Resolve and verify official channel ID from handle, URL, or API."""
        target = (channel_handle_or_url or self.primary_channel_handle or self.primary_channel_id).strip()
        if target.startswith("UC") and len(target) == 24:
            return target

        # Handle secondary channel shortcut
        if "@maturitycode" in target.lower():
            if self.secondary_channel_id:
                return self.secondary_channel_id
            target = self.secondary_channel_handle

        # 1. Direct Web / canonical resolution
        if not target.startswith("http"):
            handle = target if target.startswith("@") else f"@{target}"
            url = f"https://www.youtube.com/{handle}"
        else:
            url = target

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9"
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 200:
                    text = resp.text
                    m_canon = re.findall(r'<link rel="canonical" href="https://www.youtube.com/channel/(UC[a-zA-Z0-9_-]{22})"', text)
                    if m_canon:
                        self._cached_channel_id = m_canon[0]
                        return m_canon[0]

                    m_ext = re.findall(r'"externalId":"(UC[a-zA-Z0-9_-]{22})"', text)
                    if m_ext:
                        self._cached_channel_id = m_ext[0]
                        return m_ext[0]

                    m_meta = re.findall(r'<meta property="og:url" content="https://www.youtube.com/channel/(UC[a-zA-Z0-9_-]{22})"', text)
                    if m_meta:
                        self._cached_channel_id = m_meta[0]
                        return m_meta[0]
        except Exception as e:
            logger.debug(f"Failed to dynamically scrape YouTube channel ID from {url}: {e}")

        # 2. Try API resolution if API key is present
        if self.api_key and not self._is_circuit_breaker_active():
            try:
                handle = target.replace("https://www.youtube.com/", "").replace("http://www.youtube.com/", "").strip()
                if not handle.startswith("@"):
                    handle = f"@{handle}"
                chan = await self.fetch_channel_metadata(handle=handle)
                if chan and chan.channel_id:
                    self._cached_channel_id = chan.channel_id
                    return chan.channel_id
            except Exception as e:
                logger.debug(f"API resolution for handle {target} failed: {e}")

        return self._cached_channel_id or self.primary_channel_id

    # -------------------------------------------------------------------------
    # Core YouTube Data API v3 Operations
    # -------------------------------------------------------------------------
    async def fetch_channel_metadata(
        self,
        channel_id: Optional[str] = None,
        handle: Optional[str] = None
    ) -> Optional[YouTubeChannelMetadata]:
        """Fetch channel metadata, subscriber count, and uploads playlist ID."""
        if not self.api_key or self._is_circuit_breaker_active():
            return None

        url = "https://www.googleapis.com/youtube/v3/channels"
        params: Dict[str, Any] = {
            "part": "snippet,contentDetails,statistics",
            "key": self.api_key
        }

        if channel_id:
            params["id"] = channel_id
        elif handle:
            params["forHandle"] = handle if handle.startswith("@") else f"@{handle}"
        else:
            params["id"] = self.primary_channel_id

        data = await self._execute_api_get(url, params)
        if not isinstance(data, dict):
            return None
        items = data.get("items")
        if not isinstance(items, list) or not items:
            return None

        item = items[0]
        if not isinstance(item, dict):
            return None
        cid = item.get("id", "")
        snippet = item.get("snippet", {})
        stats = item.get("statistics", {})
        content_details = item.get("contentDetails", {})

        related = content_details.get("relatedPlaylists", {})
        uploads_id = related.get("uploads")
        if not uploads_id and cid.startswith("UC"):
            uploads_id = "UU" + cid[2:]

        return YouTubeChannelMetadata(
            channel_id=cid,
            title=snippet.get("title", ""),
            handle=snippet.get("customUrl", handle or ""),
            uploads_playlist_id=uploads_id or "",
            subscriber_count=int(stats["subscriberCount"]) if "subscriberCount" in stats else None,
            video_count=int(stats["videoCount"]) if "videoCount" in stats else None,
            view_count=int(stats["viewCount"]) if "viewCount" in stats else None,
            description=snippet.get("description", "")
        )

    async def fetch_playlist_video_ids(
        self,
        playlist_id: str,
        max_videos: Optional[int] = None
    ) -> List[Tuple[str, dict]]:
        """
        Paginates through a playlist (e.g. uploads playlist) using playlistItems.list.
        Returns list of (video_id, item_snippet).
        """
        if not self.api_key or self._is_circuit_breaker_active() or not playlist_id:
            return []

        limit = max_videos or self.max_videos
        url = "https://www.googleapis.com/youtube/v3/playlistItems"
        results: List[Tuple[str, dict]] = []
        next_page_token: Optional[str] = None

        while len(results) < limit:
            batch_size = min(50, limit - len(results))
            params: Dict[str, Any] = {
                "part": "snippet,contentDetails",
                "playlistId": playlist_id,
                "maxResults": batch_size,
                "key": self.api_key
            }
            if next_page_token:
                params["pageToken"] = next_page_token

            data = await self._execute_api_get(url, params)
            if not isinstance(data, dict):
                break

            items = data.get("items")
            if not isinstance(items, list) or not items:
                break

            for item in items:
                if not isinstance(item, dict):
                    continue
                # Content details has authoritative videoId; fallback to snippet
                vid = (
                    item.get("contentDetails", {}).get("videoId")
                    or item.get("snippet", {}).get("resourceId", {}).get("videoId")
                )
                if vid:
                    results.append((vid, item.get("snippet", {})))
                if len(results) >= limit:
                    break

            next_page_token = data.get("nextPageToken")
            if not next_page_token:
                break

        return results

    async def fetch_videos_batch(self, video_ids: List[str]) -> Dict[str, dict]:
        """
        Batches requests to videos.list for up to 50 IDs per call.
        Returns mapping of video_id -> video_item.
        """
        if not self.api_key or self._is_circuit_breaker_active() or not video_ids:
            return {}

        url = "https://www.googleapis.com/youtube/v3/videos"
        results: Dict[str, dict] = {}

        # Chunk IDs into groups of 50
        for i in range(0, len(video_ids), 50):
            chunk = video_ids[i:i + 50]
            params = {
                "part": "snippet,statistics,contentDetails",
                "id": ",".join(chunk),
                "key": self.api_key
            }
            data = await self._execute_api_get(url, params)
            if not isinstance(data, dict):
                continue

            items = data.get("items")
            if not isinstance(items, list) or not items:
                continue

            for item in items:
                if not isinstance(item, dict):
                    continue
                vid = item.get("id")
                if vid:
                    results[vid] = item

        return results

    async def _execute_api_get(self, url: str, params: Dict[str, Any]) -> Optional[dict]:
        """Execute HTTP GET with bounded retries, latency tracking, and error sanitization."""
        self._metrics["api_requests"] += 1
        start_time = time.time()

        # Sanitize parameters for logging (never expose key)
        sanitized_params = {k: ("[REDACTED]" if k == "key" else v) for k, v in params.items()}

        timeout_config = httpx.Timeout(self.timeout, connect=5.0)
        max_retries = 2

        for attempt in range(max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=timeout_config) as client:
                    resp = await client.get(url, params=params)
                    latency = (time.time() - start_time) * 1000.0
                    self._metrics["total_latency_ms"] += latency

                    if resp.status_code == 200:
                        try:
                            parsed_data = resp.json()
                            if isinstance(parsed_data, dict):
                                return parsed_data
                            return None
                        except Exception:
                            return None

                    if resp.status_code in (401, 403):
                        # Quota exceeded or invalid key: trigger circuit breaker & do not retry
                        self._metrics["quota_errors"] += 1
                        self._circuit_breaker_until = time.time() + 60.0  # Cool down 60s
                        logger.warning(
                            f"YouTube API credential or quota error (status {resp.status_code}) for endpoint {url}. "
                            f"Parameters: {sanitized_params}. Circuit breaker activated."
                        )
                        return None

                    if resp.status_code == 404:
                        logger.info(f"YouTube resource not found (404) at {url}.")
                        return None

                    if resp.status_code >= 500 and attempt < max_retries:
                        await asyncio.sleep(0.5 * (2 ** attempt))
                        continue

                    logger.warning(
                        f"YouTube API returned HTTP {resp.status_code} for {url} with params {sanitized_params}: {resp.text[:200]}"
                    )
                    return None

            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                if attempt < max_retries:
                    await asyncio.sleep(0.5 * (2 ** attempt))
                    continue
                logger.warning(f"YouTube API request to {url} failed after retries: {exc}")
                return None
            except Exception as exc:
                logger.warning(f"Unexpected error calling YouTube API: {exc}")
                return None

        return None

    def _is_circuit_breaker_active(self) -> bool:
        """Check if circuit breaker is currently cooling down after a quota or auth failure."""
        return time.time() < self._circuit_breaker_until

    # -------------------------------------------------------------------------
    # Episode & Metadata Classification
    # -------------------------------------------------------------------------
    def _parse_episode_metadata(
        self,
        title: str,
        description: str,
        video_id: str,
        duration_seconds: int = 0,
        channel_id: Optional[str] = None
    ) -> dict:
        """Parse title, description, and duration to extract episode, webinar, and short classification."""
        info = {
            "episode_number": None,
            "guest_name": None,
            "guest_role": None,
            "is_podcast_episode": True,
            "is_short": False,
            "is_webinar": False
        }

        t_clean = title.strip()
        d_clean = description.strip()

        # 1. Detect Shorts strictly by duration (<= 180s) or explicit YouTube Shorts tags when duration is unknown.
        # Never match plain English "short" (e.g. "short-term", "short commitments") in descriptions.
        is_explicit_short = bool(
            re.search(r'#shorts?\b|\byoutube\s+shorts?\b|\bshorts\b', t_clean, re.IGNORECASE)
            or re.search(r'#shorts?\b|\byoutube\s+shorts?\b', d_clean, re.IGNORECASE)
        )
        if (0 < duration_seconds <= 180) or (duration_seconds == 0 and is_explicit_short):
            info["is_short"] = True
            info["is_podcast_episode"] = False

        # 2. Detect promotional clips/excerpts (< 10 mins or explicit clip phrases)
        is_clip = bool(
            re.search(r'\b(?:clip|clips)\b', t_clean, re.IGNORECASE)
            or re.search(r'\b(?:in this clip|watch the full clip|watch full episode:|subscribe for more clips)\b', d_clean, re.IGNORECASE)
            or (0 < duration_seconds < 600 and not info["is_short"])
        )
        if is_clip:
            info["is_podcast_episode"] = False

        # 3. Extract Episode / Webinar Number
        # Convention B: W##, Webinar ##, Webinar Episode ## (e.g. "... | W4", "Webinar Episode 2", "Webinar E1")
        m_web_num = re.search(r'\b(?:W(\d+)|Webinar\s*(?:Episode\s*|E|#)?(\d+))\b', t_clean, re.IGNORECASE)
        m_web_word = re.search(r'\bWebinar\b', t_clean, re.IGNORECASE)
        # Convention A: E##, Episode ##, EP ## (e.g. "... | E27", "... | E32")
        m_ep = re.search(r'\b(?:E|Episode|EP)\s*[:#]?\s*(\d+)\b', t_clean, re.IGNORECASE)

        if m_web_num or (m_web_word and not m_ep):
            num = None
            if m_web_num:
                for g in (m_web_num.group(1), m_web_num.group(2)):
                    if g:
                        num = int(g)
                        break
            info["episode_number"] = num
            info["is_webinar"] = True
            info["is_podcast_episode"] = False
            if duration_seconds >= 600:
                info["is_short"] = False
        elif m_ep:
            info["episode_number"] = int(m_ep.group(1))
            info["is_webinar"] = False
            if (duration_seconds >= 600 or (duration_seconds == 0 and not info["is_short"])) and not is_clip:
                info["is_short"] = False
                info["is_podcast_episode"] = True
        else:
            # Check description for Episode ##
            m_ep_desc = re.search(r'\bEpisode\s+(\d+)\b', d_clean, re.IGNORECASE)
            if m_ep_desc:
                info["episode_number"] = int(m_ep_desc.group(1))
                if duration_seconds >= 600 or duration_seconds == 0:
                    info["is_podcast_episode"] = True

        # Check for CTMC live audit / webinar series titles (if not an explicit episode like E31)
        if not m_ep and re.search(r'\b(?:State of Strategic Maturity|Future of the C-?Suite|Live Audit)\b', t_clean, re.IGNORECASE):
            info["is_webinar"] = True
            info["is_podcast_episode"] = False

        # 4. Extract Guest and Role from segmented title: "Title | Guest Name | Role | E##" or "Title | Role | Guest Name | E##"
        parts = [p.strip() for p in t_clean.split("|") if p.strip()]
        role_pattern = re.compile(
            r'^(?:CEO|CTO|CFO|CMO|COO|CCO|CIO|Founder(?:\s*&.*)?|Co-Founder(?:\s*&.*)?|'
            r'Director(?:\s*of.*)?|Executive(?:\s*.*)?|Leader(?:\s*.*)?|President|VP|Vice President|'
            r'Data Scientist|Data Analyst|Consultant|Author|Speaker|Attorney|Counsel|CMO\s*&\s*CX\s*Head)$',
            re.IGNORECASE
        )
        if len(parts) >= 3:
            if re.match(r'^(?:E|Episode|EP|W|Webinar)\s*[:#]?\s*\d+$', parts[-1], re.IGNORECASE):
                if len(parts) >= 4:
                    if role_pattern.match(parts[1]) and not role_pattern.match(parts[2]):
                        info["guest_name"] = parts[2]
                        info["guest_role"] = parts[1]
                    else:
                        info["guest_name"] = parts[1]
                        info["guest_role"] = parts[2]
                elif len(parts) == 3:
                    if role_pattern.match(parts[1]):
                        info["guest_role"] = parts[1]
                    else:
                        info["guest_name"] = parts[1]
            else:
                if role_pattern.match(parts[1]) and not role_pattern.match(parts[2]):
                    info["guest_name"] = parts[2]
                    info["guest_role"] = parts[1]
                else:
                    info["guest_name"] = parts[1]
                    info["guest_role"] = parts[2]
        elif len(parts) == 2:
            if not re.match(r'^(?:E|Episode|EP|W|Webinar)\s*[:#]?\s*\d+$', parts[1], re.IGNORECASE):
                info["guest_name"] = parts[1]

        # 5. Enrich from known archive if missing or to guarantee canonical accuracy
        if video_id in self._archive_enrichment:
            arch = self._archive_enrichment[video_id]
            if info["episode_number"] is None and "episode_number" in arch:
                info["episode_number"] = arch["episode_number"]
            if not info["guest_name"] and "guest_name" in arch:
                info["guest_name"] = arch["guest_name"]
            if not info["guest_role"] and "guest_role" in arch:
                info["guest_role"] = arch["guest_role"]

        return info

    def _convert_video_to_episode(self, vid: YouTubeVideoMetadata) -> YouTubeEpisode:
        """Convert a YouTubeVideoMetadata instance into a YouTubeEpisode."""
        return YouTubeEpisode(
            video_id=vid.video_id,
            title=vid.title,
            published_date=vid.published_date,
            published_datetime=vid.published_at,
            canonical_url=vid.canonical_url,
            episode_number=vid.episode_number,
            guest_name=vid.guest_name,
            guest_role=vid.guest_role,
            description=vid.description,
            duration_seconds=vid.duration_seconds,
            is_podcast_episode=vid.is_episode,
            is_webinar=vid.is_webinar,
            live_source=vid.live_source,
            view_count=vid.view_count,
            like_count=vid.like_count,
            channel_id=vid.channel_id,
            channel_title=vid.channel_title,
            is_stale=vid.is_stale
        )

    # -------------------------------------------------------------------------
    # In-Memory Asynchronous TTL Cache & Synchronization
    # -------------------------------------------------------------------------
    async def get_channel_videos(
        self,
        channel_id: Optional[str] = None,
        force_refresh: bool = False
    ) -> List[YouTubeVideoMetadata]:
        """
        Fetch up to max_videos for a channel with concurrency-safe caching.
        If API fails and cached data exists, returns stale-marked fallback.
        """
        cid = channel_id or self.primary_channel_id
        now = time.time()

        # Check existing valid cache
        cached = self._channel_cache.get(cid)
        if cached and not force_refresh:
            if (now - cached.get("timestamp", 0.0)) < self.cache_ttl:
                self._metrics["cache_hits"] += 1
                return cached.get("videos", [])

        # Acquire lock to prevent cache stampede during concurrent misses
        async with self._lock:
            # Re-check cache in case another task refreshed while waiting for lock
            cached = self._channel_cache.get(cid)
            if cached and not force_refresh:
                if (now - cached.get("timestamp", 0.0)) < self.cache_ttl:
                    self._metrics["cache_hits"] += 1
                    return cached.get("videos", [])

            self._metrics["cache_misses"] += 1

            # Execute API refresh
            videos, chan_meta = await self._refresh_channel_from_api(cid)

            if videos:
                video_map = {v.video_id: v for v in videos}
                self._channel_cache[cid] = {
                    "channel": chan_meta,
                    "videos": videos,
                    "video_map": video_map,
                    "timestamp": time.time()
                }
                return videos

            # If API returned nothing (e.g. key missing, quota exceeded, or network error), check stale fallback
            if cached and cached.get("videos"):
                self._metrics["stale_fallbacks"] += 1
                logger.warning(f"Upstream YouTube refresh failed for {cid}. Serving stale cache.")
                stale_videos = []
                for v in cached.get("videos", []):
                    stale_copy = YouTubeVideoMetadata(**v.__dict__)
                    stale_copy.is_stale = True
                    stale_videos.append(stale_copy)
                return stale_videos

            # Fallback to RSS if API fails and no cache exists
            rss_episodes = await self.fetch_episodes_from_rss(cid)
            if rss_episodes:
                rss_videos = [
                    YouTubeVideoMetadata(
                        video_id=ep.video_id,
                        title=ep.title,
                        description=ep.description,
                        published_at=ep.published_datetime or ep.published_date,
                        published_date=ep.published_date,
                        canonical_url=ep.canonical_url,
                        channel_id=cid,
                        channel_title=(
                            "Cracking the Maturity Code (CTMC)"
                            if self.secondary_channel_id and cid == self.secondary_channel_id
                            else "The Nav Thethi Show"
                        ),
                        is_episode=ep.is_podcast_episode,
                        is_webinar=ep.is_webinar,
                        episode_number=ep.episode_number,
                        guest_name=ep.guest_name,
                        guest_role=ep.guest_role,
                        live_source="youtube_rss"
                    )
                    for ep in rss_episodes
                ]
                self._channel_cache[cid] = {
                    "channel": None,
                    "videos": rss_videos,
                    "video_map": {v.video_id: v for v in rss_videos},
                    "timestamp": time.time()
                }
                return rss_videos

            return []

    async def _refresh_channel_from_api(
        self,
        channel_id: str
    ) -> Tuple[List[YouTubeVideoMetadata], Optional[YouTubeChannelMetadata]]:
        """Internal helper to retrieve channel info, uploads playlist, and batched video details."""
        if not self.api_key:
            return [], None

        chan_meta = await self.fetch_channel_metadata(channel_id=channel_id)
        uploads_id = chan_meta.uploads_playlist_id if chan_meta else None
        if not uploads_id and channel_id.startswith("UC"):
            uploads_id = "UU" + channel_id[2:]

        if not uploads_id:
            return [], chan_meta

        playlist_items = await self.fetch_playlist_video_ids(uploads_id, max_videos=self.max_videos)
        if not playlist_items:
            return [], chan_meta

        vid_ids = [vid for vid, _ in playlist_items]
        video_details = await self.fetch_videos_batch(vid_ids)

        videos: List[YouTubeVideoMetadata] = []
        for vid, pl_snippet in playlist_items:
            item = video_details.get(vid)
            snippet = item.get("snippet", pl_snippet) if item else pl_snippet
            stats = item.get("statistics", {}) if item else {}
            content_details = item.get("contentDetails", {}) if item else {}

            title = snippet.get("title", "")
            description = snippet.get("description", "")
            published_at = snippet.get("publishedAt", "")
            pub_date = published_at[:10] if len(published_at) >= 10 else ""
            chan_title = snippet.get("channelTitle", chan_meta.title if chan_meta else "")

            # Verify channel ownership
            item_channel_id = snippet.get("channelId", channel_id)
            if item_channel_id != channel_id:
                continue

            duration = content_details.get("duration")
            dur_secs = parse_iso8601_duration(duration)

            parsed = self._parse_episode_metadata(
                title=title,
                description=description,
                video_id=vid,
                duration_seconds=dur_secs,
                channel_id=channel_id
            )
            views = int(stats["viewCount"]) if "viewCount" in stats else None
            likes = int(stats["likeCount"]) if "likeCount" in stats else None
            comments = int(stats["commentCount"]) if "commentCount" in stats else None

            v = YouTubeVideoMetadata(
                video_id=vid,
                title=title,
                description=description,
                published_at=published_at,
                published_date=pub_date,
                canonical_url=f"https://www.youtube.com/watch?v={vid}",
                channel_id=channel_id,
                channel_title=chan_title,
                view_count=views,
                like_count=likes,
                comment_count=comments,
                duration=duration,
                duration_seconds=dur_secs,
                is_episode=parsed["is_podcast_episode"],
                is_short=parsed["is_short"],
                is_webinar=parsed.get("is_webinar", False),
                episode_number=parsed["episode_number"],
                guest_name=parsed["guest_name"],
                guest_role=parsed["guest_role"],
                live_source="youtube_api"
            )
            videos.append(v)

        # Sort authoritatively by publication timestamp descending
        videos.sort(key=lambda x: x.published_at or x.published_date, reverse=True)
        return videos, chan_meta

    # -------------------------------------------------------------------------
    # High-Level Query Methods
    # -------------------------------------------------------------------------
    async def get_latest_uploads(
        self,
        channel_id: Optional[str] = None,
        limit: int = 5
    ) -> List[YouTubeVideoMetadata]:
        """Return the most recent uploads from a channel regardless of whether they are episodes."""
        videos = await self.get_channel_videos(channel_id=channel_id)
        sorted_videos = sorted(videos, key=lambda x: x.published_at or x.published_date, reverse=True)
        return sorted_videos[:limit]

    async def get_latest_podcast_episode(
        self,
        force_refresh: bool = False,
        channel_id: Optional[str] = None
    ) -> Optional[YouTubeEpisode]:
        """
        Authoritatively identify the latest full podcast episode.
        Distinguishes full episodes from shorts, promotional clips, and webinar announcements.
        """
        now = time.time()
        cid = channel_id or self.primary_channel_id

        if not hasattr(self, "_cached_latest_episodes"):
            self._cached_latest_episodes = {}

        if not force_refresh and cid in self._cached_latest_episodes:
            cached_ep, t = self._cached_latest_episodes[cid]
            if (now - t) < self.cache_ttl:
                return cached_ep

        videos = await self.get_channel_videos(channel_id=cid, force_refresh=force_refresh)
        if not videos:
            return None

        # Filter for full podcast episodes (strictly exclude webinars, shorts, and clips)
        valid_videos = [
            v for v in videos 
            if v.is_episode and not getattr(v, "is_webinar", False) and not v.is_short and (v.duration_seconds >= 600 or v.duration_seconds == 0)
        ]

        if not valid_videos:
            return None

        # Sort chronologically by published_at DESC, then episode_number DESC
        valid_videos.sort(
            key=lambda ep: (
                ep.published_at or ep.published_date,
                ep.episode_number or 0
            ),
            reverse=True
        )

        latest_meta = valid_videos[0]
        latest_ep = self._convert_video_to_episode(latest_meta)
        self._cached_latest_episodes[cid] = (latest_ep, now)
        if cid == self.primary_channel_id:
            self._cached_latest_episode = latest_ep
            self._cache_timestamp = now
        return latest_ep

    def resolve_channel_target(
        self,
        query: str,
        default_to_primary: bool = True
    ) -> Tuple[Optional[str], Optional[str], bool]:
        """
        Identify whether a query targets Channel A (TNT), Channel B (CTMC), or an unverified channel (e.g. CTNC).
        Returns: (channel_id, channel_display_name, is_unverified)
        """
        q_lower = query.lower()
        
        # 1. Explicit check for unverified channel acronyms/names (e.g. "CTNC")
        if re.search(r'\bctnc\b', q_lower):
            return (None, "CTNC", True)
            
        # 2. Check for CTMC / Maturity Code (explicit channel names or acronyms)
        is_ctmc = bool(re.search(r'\b(?:ctmc|cmtc|ctm|maturity\s*code|cracking\s+the\s+maturity\s+code)\b', q_lower))
        if is_ctmc:
            cid = self.secondary_channel_id or getattr(settings, "YOUTUBE_CTMC_CHANNEL_ID", "UCAXegx7fGly_3S-urgpg3vQ")
            return (cid, "Cracking the Maturity Code (CTMC)", False)

        # 3. Check for The Nav Thethi Show / TNT / TNTS
        is_tnt = bool(re.search(r'\b(?:tnt|tnts|the\s+nav\s+thethi\s+show|nav\s+thethi\s+show|nav\s+thethi\s+podcast|nav(?:[\'’]s)?\s+(?:show|podcast))\b', q_lower))
        if is_tnt:
            cid = self.primary_channel_id or getattr(settings, "YOUTUBE_NAV_SHOW_CHANNEL_ID", "UC096iJatjqhDG0JQrjtEK2Q")
            return (cid, "The Nav Thethi Show (TNT)", False)

        # 4. Check for unrecognized explicit show names (e.g. "Episode 20 of The XYZ Show" or "of XYZ")
        # Ensure ambiguous or unrecognized show names do not accidentally become unrestricted cross-show lookups
        unrec_match = re.search(
            r'\b(?:of|in|from|on)\s+(?:the\s+)?([a-z0-9_\'-]+(?:\s+[a-z0-9_\'-]+){0,3}?)\s*(?:podcast|show|channel|series)\b',
            q_lower
        )
        if unrec_match:
            cand = unrec_match.group(1).strip()
            if cand and cand not in ("our", "your", "this", "the", "a", "an", "his"):
                return (None, unrec_match.group(0).strip(), True)

        # 5. Default to Channel A if default_to_primary is enabled
        if default_to_primary:
            cid = self.primary_channel_id or getattr(settings, "YOUTUBE_NAV_SHOW_CHANNEL_ID", "UC096iJatjqhDG0JQrjtEK2Q")
            return (cid, "The Nav Thethi Show (TNT)", False)

        return (None, None, False)

    async def get_latest_webinar(self, force_refresh: bool = False) -> Optional[YouTubeEpisode]:
        """Retrieve the authoritative newest webinar or live audit from CTMC."""
        cid = self.secondary_channel_id or getattr(settings, "YOUTUBE_CTMC_CHANNEL_ID", "UCAXegx7fGly_3S-urgpg3vQ")
        videos = await self.get_channel_videos(channel_id=cid, force_refresh=force_refresh)
        if not videos:
            return None
        valid_webinars = [
            v for v in videos
            if getattr(v, "is_webinar", False) and not v.is_short and (v.duration_seconds >= 600 or v.duration_seconds == 0)
        ]
        if not valid_webinars:
            return None
        valid_webinars.sort(
            key=lambda w: (w.published_at or w.published_date, w.episode_number or 0),
            reverse=True
        )
        return self._convert_video_to_episode(valid_webinars[0])

    async def get_episode_by_number(
        self,
        episode_number: int,
        channel_id: Optional[str] = None
    ) -> Optional[YouTubeEpisode]:
        """Find a specific podcast episode by its episode number."""
        videos = await self.get_channel_videos(channel_id=channel_id)
        sec_cid = self.secondary_channel_id or getattr(settings, "YOUTUBE_CTMC_CHANNEL_ID", "UCAXegx7fGly_3S-urgpg3vQ")
        for v in videos:
            if v.is_episode and v.episode_number == episode_number:
                if channel_id and v.channel_id and v.channel_id != channel_id:
                    continue
                # If searching CTMC channel, ensure the video is genuinely Cracking the Maturity Code,
                # not The Digital Maturity Blueprint or a webinar series
                if channel_id and channel_id == sec_cid:
                    v_desc = (v.description or "").lower()
                    v_title = (v.title or "").lower()
                    if "digital maturity blueprint" in v_desc or "digital maturity blueprint" in v_title:
                        continue
                    if getattr(v, "is_webinar", False):
                        continue
                return self._convert_video_to_episode(v)
        return None

    async def search_videos(
        self,
        query: str,
        channel_id: Optional[str] = None,
        limit: int = 5,
        prefer_full_episodes: bool = True
    ) -> List[YouTubeVideoMetadata]:
        """
        Search recent channel videos by keyword/topic across titles and descriptions.
        If channel_id is not specified and secondary channel is available, can search both.
        Prioritizes full-length podcast episodes and webinars over YouTube Shorts unless
        explicitly queried for clips or shorts.
        """
        target_channels = []
        if channel_id:
            target_channels.append(channel_id)
        else:
            target_channels.append(self.primary_channel_id)
            # Ensure secondary channel (@MaturityCode) is included when searching across channels
            sec_id = self.secondary_channel_id or await self.resolve_channel_id(self.secondary_channel_handle)
            if sec_id and sec_id not in target_channels:
                target_channels.append(sec_id)

        all_matches: List[YouTubeVideoMetadata] = []
        seen_ids = set()
        q_tokens = [t.lower() for t in re.split(r'[^a-zA-Z0-9]+', query) if len(t) >= 3]
        asks_for_shorts = bool(re.search(r'\b(?:shorts?|short\s+video|clip|clips|snippet|reel|reels)\b', query, re.IGNORECASE))

        # Detect recognized entities in query (e.g. "Scott Brinker", "Scott Berg", or both)
        target_entities = detect_query_entities(query, KNOWN_GUESTS, GUEST_ALIASES)

        for cid in target_channels:
            videos = await self.get_channel_videos(channel_id=cid)
            for v in videos:
                if v.video_id in seen_ids:
                    continue
                text_to_search = f"{v.title} {v.description} {v.guest_name or ''} {v.guest_role or ''}".lower()

                if target_entities:
                    # 1. Structured metadata conflict check:
                    # If candidate has a guest_name that conflicts with any target entity, and is not an alias/match for any target
                    if v.guest_name:
                        is_cand_match = any(match_person_entity(target, text_to_search, candidate_guest_name=v.guest_name)[0] for target in target_entities)
                        if not is_cand_match and any(names_conflict(target, v.guest_name) for target in target_entities):
                            continue

                    # 2. Candidate text conflict check:
                    # If candidate text specifically features a conflicting person sharing a first name, and does not feature any target
                    has_conflict = False
                    for target in target_entities:
                        for kg in KNOWN_GUESTS:
                            if names_conflict(target, kg):
                                kg_tokens = [t for t in normalize_entity_name(kg).split() if len(t) >= 2]
                                if len(kg_tokens) >= 2 and all(re.search(rf'\b{re.escape(tok)}\b', text_to_search) for tok in kg_tokens):
                                    # Candidate text specifically mentions a conflicting person!
                                    is_target_in_cand, _, _ = match_person_entity(target, text_to_search, candidate_guest_name=v.guest_name)
                                    if not is_target_in_cand:
                                        has_conflict = True
                                        break
                        if has_conflict:
                            break
                    if has_conflict:
                        continue

                    # 3. Match against target entities
                    matches_target = False
                    for target in target_entities:
                        is_match, score, _ = match_person_entity(target, text_to_search, candidate_guest_name=v.guest_name)
                        if is_match:
                            matches_target = True
                            break

                    if matches_target:
                        seen_ids.add(v.video_id)
                        all_matches.append(v)
                    else:
                        # Query targeted specific entity/entities; non-matching candidates must not be accepted by general tokens
                        continue

                else:
                    # General topic-based search (no recognized entities in query)
                    first_q, last_q = get_first_and_last_names(query)
                    is_entity_match, entity_score, _ = match_person_entity(query, text_to_search, candidate_guest_name=v.guest_name)
                    if first_q and last_q:
                        if not is_entity_match and not re.search(rf'\b{re.escape(last_q)}\b', text_to_search):
                            continue

                    match_count = sum(1 for token in q_tokens if re.search(rf'\b{re.escape(token)}\b', text_to_search))
                    if is_entity_match or match_count > 0:
                        seen_ids.add(v.video_id)
                        all_matches.append(v)

        def _ranking_key(vid: YouTubeVideoMetadata):
            if asks_for_shorts:
                format_score = 2 if vid.is_short else 1
            else:
                if vid.is_episode and vid.episode_number is not None:
                    format_score = 4
                elif vid.is_episode or vid.is_webinar or (not vid.is_short and vid.duration_seconds >= 600):
                    format_score = 3
                elif not vid.is_short and vid.duration_seconds >= 180:
                    format_score = 2
                else:
                    format_score = 0

            text = f"{vid.title} {vid.description} {vid.guest_name or ''} {vid.guest_role or ''}".lower()
            best_entity_score = 0.0
            if target_entities:
                for target in target_entities:
                    is_m, e_score, _ = match_person_entity(target, text, candidate_guest_name=vid.guest_name)
                    if is_m and e_score > best_entity_score:
                        best_entity_score = e_score
            else:
                is_entity_match, entity_score, _ = match_person_entity(query, text, candidate_guest_name=vid.guest_name)
                if is_entity_match:
                    best_entity_score = entity_score

            entity_rank = int(best_entity_score * 100)
            token_score = sum(1 for token in q_tokens if re.search(rf'\b{re.escape(token)}\b', text))
            if vid.guest_name:
                if target_entities:
                    for target in target_entities:
                        if not names_conflict(target, vid.guest_name):
                            cand_first, cand_last = get_first_and_last_names(vid.guest_name)
                            t_first, t_last = get_first_and_last_names(target)
                            if t_last and cand_last and t_last == cand_last:
                                token_score += 10
                else:
                    if not names_conflict(query, vid.guest_name):
                        cand_first, cand_last = get_first_and_last_names(vid.guest_name)
                        q_first, q_last = get_first_and_last_names(query)
                        if q_last and cand_last and q_last == cand_last:
                            token_score += 10

            pub = vid.published_at or vid.published_date or ""
            return (entity_rank, token_score, format_score, pub)

        all_matches.sort(key=_ranking_key, reverse=True)

        if prefer_full_episodes and not asks_for_shorts:
            long_matches = [m for m in all_matches if (m.is_episode or m.is_webinar or (not m.is_short and m.duration_seconds >= 180))]
            if long_matches:
                return long_matches[:limit]

        return all_matches[:limit]

    async def get_video_by_id(
        self,
        video_id: str,
        channel_id: Optional[str] = None
    ) -> Optional[YouTubeVideoMetadata]:
        """Lookup a video by its unique video ID."""
        target_channels = [channel_id] if channel_id else [self.primary_channel_id]
        if not channel_id and self.secondary_channel_id:
            target_channels.append(self.secondary_channel_id)

        for cid in target_channels:
            videos = await self.get_channel_videos(channel_id=cid)
            for v in videos:
                if v.video_id == video_id:
                    return v

        # If not in cache, query videos.list directly if API key available
        if self.api_key and not self._is_circuit_breaker_active():
            batch = await self.fetch_videos_batch([video_id])
            if video_id in batch:
                item = batch[video_id]
                snippet = item.get("snippet", {})
                stats = item.get("statistics", {})
                content_details = item.get("contentDetails", {})
                title = snippet.get("title", "")
                desc = snippet.get("description", "")
                pub_at = snippet.get("publishedAt", "")
                parsed = self._parse_episode_metadata(title, desc, video_id)
                return YouTubeVideoMetadata(
                    video_id=video_id,
                    title=title,
                    description=desc,
                    published_at=pub_at,
                    published_date=pub_at[:10] if len(pub_at) >= 10 else "",
                    canonical_url=f"https://www.youtube.com/watch?v={video_id}",
                    channel_id=snippet.get("channelId", ""),
                    channel_title=snippet.get("channelTitle", ""),
                    view_count=int(stats["viewCount"]) if "viewCount" in stats else None,
                    like_count=int(stats["likeCount"]) if "likeCount" in stats else None,
                    comment_count=int(stats["commentCount"]) if "commentCount" in stats else None,
                    duration=content_details.get("duration"),
                    is_episode=parsed["is_podcast_episode"],
                    is_short=parsed["is_short"],
                    episode_number=parsed["episode_number"],
                    guest_name=parsed["guest_name"],
                    guest_role=parsed["guest_role"]
                )
        return None

    async def get_video_statistics(self, video_id_or_title: str) -> Optional[dict]:
        """Retrieve view count, likes, and published date for a video."""
        vid_meta = None
        # Check if argument is a direct video ID
        if re.match(r'^[a-zA-Z0-9_-]{11}$', video_id_or_title):
            vid_meta = await self.get_video_by_id(video_id_or_title)
        else:
            matches = await self.search_videos(video_id_or_title, limit=1)
            if matches:
                vid_meta = matches[0]

        if vid_meta:
            return {
                "video_id": vid_meta.video_id,
                "title": vid_meta.title,
                "canonical_url": vid_meta.canonical_url,
                "view_count": vid_meta.view_count,
                "like_count": vid_meta.like_count,
                "comment_count": vid_meta.comment_count,
                "published_date": vid_meta.published_date,
                "is_stale": vid_meta.is_stale
            }
        return None

    async def get_both_channels_metadata(self) -> List[YouTubeChannelMetadata]:
        """Retrieve authoritative metadata for both official channels."""
        channels: List[YouTubeChannelMetadata] = []

        # Channel 1: The Nav Thethi Show
        c1 = await self.fetch_channel_metadata(channel_id=self.primary_channel_id)
        if not c1:
            c1 = YouTubeChannelMetadata(
                channel_id=self.primary_channel_id,
                title="The Nav Thethi Show",
                handle=self.primary_channel_handle,
                uploads_playlist_id="UU" + self.primary_channel_id[2:] if self.primary_channel_id.startswith("UC") else "",
                description="Deep dives into enterprise AI strategy and digital transformation with industry authorities."
            )
        channels.append(c1)

        # Channel 2: Maturity Code
        sec_id = self.secondary_channel_id or await self.resolve_channel_id(self.secondary_channel_handle)
        c2 = None
        if sec_id and sec_id != self.primary_channel_id:
            c2 = await self.fetch_channel_metadata(channel_id=sec_id)
        if not c2:
            c2 = await self.fetch_channel_metadata(handle=self.secondary_channel_handle)
        if not c2:
            c2 = YouTubeChannelMetadata(
                channel_id=sec_id or "UC_MATURITY_CODE",
                title="Maturity Code",
                handle=self.secondary_channel_handle,
                uploads_playlist_id="",
                description="Corporate media property of TNT4. Host for executive webinar sessions, webinars, and Cracking the Maturity Code."
            )
        channels.append(c2)
        return channels

    def invalidate_cache(self, channel_id: Optional[str] = None) -> None:
        """Explicitly clear the in-memory cache."""
        if channel_id:
            self._channel_cache.pop(channel_id, None)
        else:
            self._channel_cache.clear()
        self._cached_latest_episode = None
        self._cache_timestamp = 0.0

    def get_metrics(self) -> dict:
        """Return cache and API observability metrics."""
        return dict(self._metrics)

    # -------------------------------------------------------------------------
    # Backward-Compatibility Fallbacks (RSS & Old Method Signatures)
    # -------------------------------------------------------------------------
    async def fetch_episodes_from_rss(self, channel_id: Optional[str] = None) -> List[YouTubeEpisode]:
        """Fetch and parse recent uploads from official YouTube Atom feed as a network fallback."""
        cid = channel_id or await self.resolve_channel_id()
        feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}"

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/atom+xml,application/xml,text/xml"
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(feed_url, headers=headers)
                if resp.status_code != 200:
                    logger.warning(f"YouTube RSS feed returned status {resp.status_code} for {feed_url}")
                    return []
        except Exception as e:
            logger.warning(f"Failed to fetch YouTube RSS feed: {e}")
            return []

        try:
            root = ET.fromstring(resp.content)
        except Exception as e:
            logger.warning(f"Failed to parse YouTube RSS XML: {e}")
            return []

        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "yt": "http://www.youtube.com/xml/schemas/2015",
            "media": "http://search.yahoo.com/mrss/"
        }

        episodes: List[YouTubeEpisode] = []
        entries = root.findall("atom:entry", ns)
        for entry in entries:
            vid_elem = entry.find("yt:videoId", ns)
            title_elem = entry.find("atom:title", ns)
            pub_elem = entry.find("atom:published", ns)
            if vid_elem is None or title_elem is None:
                continue

            video_id = vid_elem.text or ""
            title = title_elem.text or ""
            pub_raw = pub_elem.text if pub_elem is not None else ""
            pub_date = pub_raw[:10] if len(pub_raw) >= 10 else ""

            media_group = entry.find("media:group", ns)
            desc = ""
            if media_group is not None:
                desc_elem = media_group.find("media:description", ns)
                if desc_elem is not None and desc_elem.text:
                    desc = desc_elem.text

            meta = self._parse_episode_metadata(title, desc, video_id)
            ep = YouTubeEpisode(
                video_id=video_id,
                title=title,
                published_date=pub_date,
                published_datetime=pub_raw,
                canonical_url=f"https://www.youtube.com/watch?v={video_id}",
                episode_number=meta["episode_number"],
                guest_name=meta["guest_name"],
                guest_role=meta["guest_role"],
                description=desc,
                is_podcast_episode=meta["is_podcast_episode"],
                is_webinar=meta["is_webinar"],
                live_source="youtube_rss",
                channel_id=cid
            )
            episodes.append(ep)

        return episodes

    async def fetch_episodes_from_api(
        self,
        channel_id: Optional[str] = None,
        api_key: Optional[str] = None
    ) -> List[YouTubeEpisode]:
        """Legacy compatibility wrapper for direct API call."""
        cid = channel_id or self.primary_channel_id
        videos = await self.get_channel_videos(channel_id=cid)
        return [self._convert_video_to_episode(v) for v in videos]


# Backward compatibility alias
YouTubePodcastService = YouTubeService
