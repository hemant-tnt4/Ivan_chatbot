import asyncio
from types import SimpleNamespace

import pytest

from app.retrieval.latest_appearance import is_latest_appearance_query, newest_videos_across_channels


def video(video_id, published_at, *, is_short=False, channel_id="A"):
    return SimpleNamespace(
        video_id=video_id,
        published_at=published_at,
        published_date=published_at[:10],
        is_short=is_short,
        channel_id=channel_id,
    )


class FakeService:
    def __init__(self, channels, failing=()):
        self.channels = channels
        self.failing = set(failing)
        self.calls = []

    async def get_channel_videos(self, channel_id=None, force_refresh=False):
        self.calls.append(channel_id)
        if channel_id in self.failing:
            raise RuntimeError("quota exceeded")
        return self.channels.get(channel_id, [])


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize(
    "question",
    [
        "What is Nav's latest digital appearance?",
        "what is the most recent appearance of nav",
        "newest appearance please",
        "Tell me about his latest appearances.",
        "latest digital appearence",
    ],
)
def test_appearance_questions_are_detected(question):
    assert is_latest_appearance_query(question)


@pytest.mark.parametrize(
    "question",
    [
        "What is the latest episode?",
        "Show me the latest videos",
        "Tell me about Nav's appearance on the podcast",
        "Who is Nav?",
        "",
    ],
)
def test_other_questions_are_not_detected(question):
    assert not is_latest_appearance_query(question)


def test_newest_video_comes_from_the_second_channel_when_it_is_newer():
    service = FakeService(
        {
            "A": [video("a1", "2026-11-01T10:00:00Z", channel_id="A")],
            "B": [video("b1", "2026-11-20T10:00:00Z", channel_id="B"), video("b0", "2026-10-01T10:00:00Z", channel_id="B")],
        }
    )
    result = run(newest_videos_across_channels(service, ["A", "B"]))
    assert [v.video_id for v in result.videos] == ["b1"]
    assert result.channels_checked == ["A", "B"] and result.channels_failed == []


def test_newest_video_comes_from_the_first_channel_when_it_is_newer():
    service = FakeService({"A": [video("a1", "2026-12-01T10:00:00Z")], "B": [video("b1", "2026-11-20T10:00:00Z")]})
    assert run(newest_videos_across_channels(service, ["A", "B"])).videos[0].video_id == "a1"


def test_full_videos_are_preferred_over_newer_shorts():
    service = FakeService(
        {"A": [video("short", "2026-12-01T10:00:00Z", is_short=True)], "B": [video("full", "2026-11-20T10:00:00Z")]}
    )
    assert run(newest_videos_across_channels(service, ["A", "B"])).videos[0].video_id == "full"


def test_shorts_are_used_when_there_is_no_full_video():
    service = FakeService({"A": [video("short", "2026-12-01T10:00:00Z", is_short=True)], "B": []})
    result = run(newest_videos_across_channels(service, ["A", "B"]))
    assert result.videos[0].video_id == "short"
    assert result.channels_failed == ["B"]


def test_failed_channel_is_reported_and_the_other_still_answers():
    service = FakeService({"A": [video("a1", "2026-11-01T10:00:00Z")]}, failing={"B"})
    result = run(newest_videos_across_channels(service, ["A", "B"]))
    assert result.videos[0].video_id == "a1"
    assert result.channels_checked == ["A"] and result.channels_failed == ["B"]


def test_all_channels_failing_returns_nothing_without_raising():
    service = FakeService({}, failing={"A", "B"})
    result = run(newest_videos_across_channels(service, ["A", "B"]))
    assert result.videos == [] and result.channels_failed == ["A", "B"]


def test_duplicate_and_empty_channel_ids_are_ignored():
    service = FakeService({"A": [video("a1", "2026-11-01T10:00:00Z")]})
    run(newest_videos_across_channels(service, ["A", "", "A", None]))
    assert service.calls == ["A"]


def test_date_only_and_datetime_values_sort_correctly():
    service = FakeService({"A": [video("a1", "2026-11-20")], "B": [video("b1", "2026-11-20T08:00:00Z")]})
    assert run(newest_videos_across_channels(service, ["A", "B"])).videos[0].video_id == "b1"
