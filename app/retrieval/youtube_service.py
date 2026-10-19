"""Live YouTube podcast episode resolver and metadata enrichment for The Nav Thethi Show."""

import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Optional

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class YouTubeEpisode:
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
    is_podcast_episode: bool = True
    live_source: str = "youtube_rss"  # "youtube_rss" | "youtube_api" | "database_fallback"


class YouTubePodcastService:
    """Service to discover official channel ID, retrieve live uploads, and resolve podcast episodes."""

    def __init__(
        self,
        channel_handle: Optional[str] = None,
        channel_id: Optional[str] = None,
        timeout: Optional[float] = None,
        cache_ttl: Optional[int] = None,
        api_key: Optional[str] = None
    ):
        self.channel_handle = channel_handle or getattr(settings, "YOUTUBE_CHANNEL_HANDLE", "@TheNavThethiShow")
        self.channel_id = channel_id or getattr(settings, "YOUTUBE_CHANNEL_ID", "UC096iJatjqhDG0JQrjtEK2Q")
        self.timeout = timeout or getattr(settings, "YOUTUBE_TIMEOUT_SECONDS", 8.0)
        self.cache_ttl = cache_ttl or getattr(settings, "YOUTUBE_CACHE_TTL_SECONDS", 900)
        
        # API Key
        raw_key = api_key
        if raw_key is None and hasattr(settings, "YOUTUBE_API_KEY"):
            raw_key = settings.YOUTUBE_API_KEY.get_secret_value() if hasattr(settings.YOUTUBE_API_KEY, "get_secret_value") else str(settings.YOUTUBE_API_KEY)
        self.api_key = raw_key or ""

        # In-memory caching
        self._cached_channel_id: Optional[str] = self.channel_id
        self._cached_latest_episode: Optional[YouTubeEpisode] = None
        self._cache_timestamp: float = 0.0

        # Known archive mapping for fallback enrichment when title omits episode number
        self._archive_enrichment = {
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
            "bB7FG8POxJQ": {"episode_number": 16, "guest_name": "Kailash Upadhay", "guest_role": "PMI Trainer"}
        }

    async def resolve_channel_id(self, channel_handle_or_url: Optional[str] = None) -> str:
        """Resolve and verify the official channel ID from handle or URL."""
        target = channel_handle_or_url or self.channel_handle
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
                    # Check canonical URL or externalId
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
            logger.warning(f"Failed to dynamically resolve YouTube channel ID from {url}: {e}")

        # Return configured verified fallback ID
        return self._cached_channel_id or self.channel_id

    def _parse_episode_metadata(self, title: str, description: str, video_id: str) -> dict:
        """Parse title and description to extract episode number, guest name, role, and clip classification."""
        info = {
            "episode_number": None,
            "guest_name": None,
            "guest_role": None,
            "is_podcast_episode": True
        }

        t_clean = title.strip()
        d_clean = description.strip()

        # 1. Detect clips, shorts, previews, or unrelated promotional snippets
        is_clip_or_short = bool(
            re.search(r'\b(?:clip|shorts?)\b|#shorts?', t_clean, re.IGNORECASE)
            or re.search(r'\b(?:in this clip|watch the full clip|watch full episode:|subscribe for more clips)\b', d_clean, re.IGNORECASE)
        )
        if is_clip_or_short:
            info["is_podcast_episode"] = False

        # 2. Extract Episode Number from title (e.g. "... | E27", "... | Episode 27", "E26", "EP 27")
        m_ep = re.search(r'\b(?:E|Episode|EP)\s*[:#]?\s*(\d+)\b', t_clean, re.IGNORECASE)
        if m_ep:
            info["episode_number"] = int(m_ep.group(1))
        else:
            # Try description
            m_ep_desc = re.search(r'\bEpisode\s+(\d+)\b', d_clean, re.IGNORECASE)
            if m_ep_desc:
                info["episode_number"] = int(m_ep_desc.group(1))

        # 3. Extract Guest and Role from segmented title: "Title | Guest Name | Role | E##"
        parts = [p.strip() for p in t_clean.split("|") if p.strip()]
        if len(parts) >= 3:
            # Check if last part is episode number
            if re.match(r'^(?:E|Episode|EP)\s*[:#]?\s*\d+$', parts[-1], re.IGNORECASE):
                # Pattern: Title | Guest | Role | E##
                if len(parts) >= 4:
                    info["guest_name"] = parts[1]
                    info["guest_role"] = parts[2]
                elif len(parts) == 3:
                    # Pattern: Title | Guest | E##
                    info["guest_name"] = parts[1]
            else:
                # Pattern: Title | Guest | Role (e.g. Episode 22 Russ Finney)
                info["guest_name"] = parts[1]
                info["guest_role"] = parts[2]
        elif len(parts) == 2:
            if not re.match(r'^(?:E|Episode|EP)\s*[:#]?\s*\d+$', parts[1], re.IGNORECASE):
                info["guest_name"] = parts[1]

        # 4. Enrich from known archive if missing or to guarantee canonical accuracy
        if video_id in self._archive_enrichment:
            arch = self._archive_enrichment[video_id]
            if info["episode_number"] is None and "episode_number" in arch:
                info["episode_number"] = arch["episode_number"]
            if not info["guest_name"] and "guest_name" in arch:
                info["guest_name"] = arch["guest_name"]
            if not info["guest_role"] and "guest_role" in arch:
                info["guest_role"] = arch["guest_role"]

        return info

    async def fetch_episodes_from_rss(self, channel_id: Optional[str] = None) -> List[YouTubeEpisode]:
        """Fetch and parse recent uploads from official YouTube Atom feed."""
        cid = channel_id or await self.resolve_channel_id()
        feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}"

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/atom+xml,application/xml,text/xml"
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(feed_url, headers=headers)
            if resp.status_code != 200:
                logger.warning(f"YouTube RSS feed returned status {resp.status_code} for {feed_url}")
                return []

        root = ET.fromstring(resp.content)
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
                live_source="youtube_rss"
            )
            episodes.append(ep)

        return episodes

    async def fetch_episodes_from_api(
        self,
        channel_id: Optional[str] = None,
        api_key: Optional[str] = None
    ) -> List[YouTubeEpisode]:
        """Fetch uploads using official YouTube Data API v3 when key is configured."""
        key = api_key or self.api_key
        if not key:
            return []

        cid = channel_id or await self.resolve_channel_id()
        search_url = "https://www.googleapis.com/youtube/v3/search"
        params = {
            "part": "snippet",
            "channelId": cid,
            "maxResults": 15,
            "order": "date",
            "type": "video",
            "key": key
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(search_url, params=params)
            if resp.status_code == 403:
                logger.warning("YouTube Data API quota exceeded or forbidden.")
                return []
            if resp.status_code != 200:
                logger.warning(f"YouTube Data API error: {resp.status_code} {resp.text[:200]}")
                return []
            data = resp.json()

        items = data.get("items", [])
        episodes: List[YouTubeEpisode] = []
        for item in items:
            vid = item.get("id", {}).get("videoId")
            snippet = item.get("snippet", {})
            if not vid or not snippet:
                continue

            title = snippet.get("title", "")
            pub_raw = snippet.get("publishedAt", "")
            pub_date = pub_raw[:10] if len(pub_raw) >= 10 else ""
            desc = snippet.get("description", "")

            meta = self._parse_episode_metadata(title, desc, vid)
            ep = YouTubeEpisode(
                video_id=vid,
                title=title,
                published_date=pub_date,
                published_datetime=pub_raw,
                canonical_url=f"https://www.youtube.com/watch?v={vid}",
                episode_number=meta["episode_number"],
                guest_name=meta["guest_name"],
                guest_role=meta["guest_role"],
                description=desc,
                is_podcast_episode=meta["is_podcast_episode"],
                live_source="youtube_api"
            )
            episodes.append(ep)

        return episodes

    async def get_latest_podcast_episode(self, force_refresh: bool = False) -> Optional[YouTubeEpisode]:
        """Retrieve the authoritative latest full podcast episode from live YouTube sources."""
        now = time.time()
        if not force_refresh and self._cached_latest_episode and (now - self._cache_timestamp < self.cache_ttl):
            return self._cached_latest_episode

        episodes: List[YouTubeEpisode] = []

        # 1. Try YouTube Data API if configured
        if self.api_key:
            try:
                episodes = await self.fetch_episodes_from_api()
            except Exception as e:
                logger.warning(f"Error fetching episodes via YouTube API: {e}")

        # 2. Try YouTube RSS feed if API returned no episodes
        if not episodes:
            try:
                episodes = await self.fetch_episodes_from_rss()
            except Exception as e:
                logger.warning(f"Error fetching episodes via YouTube RSS: {e}")

        if not episodes:
            return None

        # Filter strictly for full podcast episodes (excluding clips and shorts)
        podcast_episodes = [ep for ep in episodes if ep.is_podcast_episode]
        if not podcast_episodes:
            return None

        # Sort chronologically by published_datetime / published_date DESC, then episode_number DESC
        podcast_episodes.sort(
            key=lambda ep: (
                ep.published_datetime or ep.published_date,
                ep.episode_number or 0
            ),
            reverse=True
        )

        latest = podcast_episodes[0]
        self._cached_latest_episode = latest
        self._cache_timestamp = now
        return latest

    async def get_episode_by_number(self, episode_number: int) -> Optional[YouTubeEpisode]:
        """Find a specific episode by its episode number from live uploads."""
        try:
            episodes = await self.fetch_episodes_from_rss()
        except Exception:
            return None

        for ep in episodes:
            if ep.is_podcast_episode and ep.episode_number == episode_number:
                return ep
        return None
