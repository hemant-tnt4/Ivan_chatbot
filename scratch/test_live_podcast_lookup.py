import asyncio
import os
import sys

sys.path.insert(0, os.path.abspath("."))

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.retrieval.retriever import Retriever
from app.retrieval.youtube_service import YouTubePodcastService


async def main():
    print("=== Testing Live YouTube Podcast Discovery ===")
    yt = YouTubePodcastService()

    # 1. Official channel ID discovery
    cid = await yt.resolve_channel_id()
    print(f"Official Channel ID: {cid}")

    # 2. Fetch live episodes from YouTube
    episodes = await yt.fetch_episodes_from_rss()
    print(f"Total live uploads in RSS feed: {len(episodes)}")
    podcast_eps = [e for e in episodes if e.is_podcast_episode]
    print(f"Verified full podcast episodes: {len(podcast_eps)}")

    # 3. Retrieve latest podcast episode
    latest = await yt.get_latest_podcast_episode(force_refresh=True)
    if latest:
        print("\n--- Latest Verified Episode from YouTube ---")
        print(f"Title: {latest.title}")
        print(f"Publication Date: {latest.published_date} ({latest.published_datetime})")
        print(f"Episode Number: {latest.episode_number}")
        print(f"Guest: {latest.guest_name} ({latest.guest_role})")
        print(f"Watch URL: {latest.canonical_url}")
        print(f"Description snippet: {latest.description[:180]}...")
        print(f"Live Source: {latest.live_source}")
    else:
        print("No episode resolved from YouTube.")

    # 4. End-to-end lookup through Retriever
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with async_session() as session:
        retriever = Retriever(session=session, embedding_service=None, youtube_service=yt)

        test_queries = [
            "What is Nav's latest podcast?",
            "Who was the guest in the latest episode?",
            "What was the latest episode about?",
            "Give me the direct link to the latest podcast.",
            "When was Episode 27 published?"
        ]

        print("\n=== Testing Retriever Lookups ===")
        for q in test_queries:
            if "Episode 27" in q:
                ev = await retriever._lookup_exact_episode(q)
            else:
                ev = await retriever._lookup_latest_episode(q)

            if ev:
                print(f"\nQuery: '{q}'")
                print(f"  -> Title: {ev.metadata.get('title')}")
                print(f"  -> Episode Number: {ev.metadata.get('episode_number')}")
                print(f"  -> Guest: {ev.metadata.get('guest_name')}")
                print(f"  -> Publication Date: {ev.metadata.get('publication_date')}")
                print(f"  -> Canonical URL: {ev.metadata.get('canonical_url')}")
                print(f"  -> Live Verified: {ev.metadata.get('live_verified')}")
                print(f"  -> Live Source: {ev.metadata.get('live_source')}")
            else:
                print(f"\nQuery: '{q}' -> NOT FOUND")


if __name__ == "__main__":
    asyncio.run(main())
