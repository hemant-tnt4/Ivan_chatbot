"""Latest-appearance lookup helpers: the newest video across Nav's official YouTube channels.

A question such as "what is Nav's latest digital appearance?" must be answered from the newest video on
EITHER official channel, not from the primary channel alone and not from older indexed chunks.

This module only holds the pieces that need no database, so they are easy to test:

* ``is_latest_appearance_query``: token-based intent check (no regular expressions).
* ``newest_videos_across_channels``: collects each channel's videos (read-only, cached by the service),
  merges them and sorts by publication time.
"""

from __future__ import annotations

import asyncio
import logging
import string
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Sequence

logger = logging.getLogger(__name__)

_RECENCY_WORDS = frozenset({"latest", "lastest", "newest", "recent", "recently", "last"})
_APPEARANCE_WORDS = frozenset({"appearance", "appearances", "appearence", "appearences"})
_PUNCTUATION_TO_SPACE = str.maketrans({char: " " for char in string.punctuation})


def _tokens(text: str) -> List[str]:
    return (text or "").lower().translate(_PUNCTUATION_TO_SPACE).split()


def is_latest_appearance_query(query_text: str) -> bool:
    """True for questions that ask for the latest/newest/most recent *appearance* (for example "latest digital appearance")."""
    words = set(_tokens(query_text))
    return bool(words & _RECENCY_WORDS) and bool(words & _APPEARANCE_WORDS)


@dataclass
class NewestVideosResult:
    videos: List[Any] = field(default_factory=list)
    channels_checked: List[str] = field(default_factory=list)
    channels_failed: List[str] = field(default_factory=list)


def _published_key(video: Any) -> str:
    return getattr(video, "published_at", "") or getattr(video, "published_date", "") or ""


async def _videos_for_channel(service: Any, channel_id: str) -> Sequence[Any]:
    return await service.get_channel_videos(channel_id=channel_id)


async def newest_videos_across_channels(
    service: Any,
    channel_ids: Iterable[str],
    *,
    limit: int = 1,
    include_shorts: bool = False,
) -> NewestVideosResult:
    """Newest videos across the given channels, newest first.

    Full videos are preferred; Shorts are only used when no full video exists. A channel that cannot be read is
    reported in ``channels_failed`` so the caller never presents a partial check as complete.
    """
    unique_ids: List[str] = []
    for channel_id in channel_ids:
        if channel_id and channel_id not in unique_ids:
            unique_ids.append(channel_id)

    outcomes = await asyncio.gather(
        *(_videos_for_channel(service, channel_id) for channel_id in unique_ids),
        return_exceptions=True,
    )

    result = NewestVideosResult()
    pool: List[Any] = []
    seen_video_ids = set()
    for channel_id, outcome in zip(unique_ids, outcomes):
        if isinstance(outcome, BaseException) or not outcome:
            if isinstance(outcome, BaseException):
                logger.warning("Latest appearance: reading channel %s failed: %s", channel_id, outcome)
            result.channels_failed.append(channel_id)
            continue
        result.channels_checked.append(channel_id)
        for video in outcome:
            video_id = getattr(video, "video_id", None)
            if video_id in seen_video_ids:
                continue
            seen_video_ids.add(video_id)
            pool.append(video)

    candidates = pool if include_shorts else ([v for v in pool if not getattr(v, "is_short", False)] or pool)
    candidates.sort(key=_published_key, reverse=True)
    result.videos = candidates[:limit]
    return result
