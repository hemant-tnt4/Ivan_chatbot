import asyncio
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.db.session import AsyncSessionLocal
from app.retrieval.retriever import Retriever
from app.retrieval.youtube_service import YouTubeService
from app.retrieval.schemas import RetrievalQuery, RetrievalScope

async def test():
    yt = YouTubeService()
    await yt.initialize()
    async with AsyncSessionLocal() as session:
        retriever = Retriever(session=session, youtube_service=yt)
        
        # Test 1: TNT latest episode
        q1 = "what is the lastest episode of TNT"
        res1 = await retriever.retrieve(RetrievalQuery(query_text=q1, scope_filter=RetrievalScope.COMPANY))
        print("=== Test 1: what is the lastest episode of TNT ===")
        for i, ev in enumerate(res1.evidence[:2], 1):
            print(f"[{i}] {ev.document_name} | Show: {ev.metadata.get('show_name') or ev.metadata.get('channel_title')} | Guest: {ev.metadata.get('guest_name')} | Ep: {ev.metadata.get('episode_number')} | URL: {ev.metadata.get('canonical_url')}")

        # Test 2: CTMC latest episode
        q2 = "what is the latest episode of ctmc"
        res2 = await retriever.retrieve(RetrievalQuery(query_text=q2, scope_filter=RetrievalScope.COMPANY))
        print("\n=== Test 2: what is the latest episode of ctmc ===")
        for i, ev in enumerate(res2.evidence[:2], 1):
            print(f"[{i}] {ev.document_name} | Show: {ev.metadata.get('show_name') or ev.metadata.get('channel_title')} | Guest: {ev.metadata.get('guest_name')} | Ep: {ev.metadata.get('episode_number')} | URL: {ev.metadata.get('canonical_url')}")

        # Test 3: Hang Yi Lim
        q3 = "who is hang yi lim"
        res3 = await retriever.retrieve(RetrievalQuery(query_text=q3, scope_filter=RetrievalScope.COMPANY))
        print("\n=== Test 3: who is hang yi lim ===")
        for i, ev in enumerate(res3.evidence[:3], 1):
            print(f"[{i}] {ev.document_name} | Show: {ev.metadata.get('show_name') or ev.metadata.get('channel_title')} | Guest: {ev.metadata.get('guest_name')} | Ep: {ev.metadata.get('episode_number')} | URL: {ev.metadata.get('canonical_url')}")

        # Test 4: Hong Yi Lim
        q4 = "who is hong yi lim"
        res4 = await retriever.retrieve(RetrievalQuery(query_text=q4, scope_filter=RetrievalScope.COMPANY))
        print("\n=== Test 4: who is hong yi lim ===")
        for i, ev in enumerate(res4.evidence[:3], 1):
            print(f"[{i}] {ev.document_name} | Show: {ev.metadata.get('show_name') or ev.metadata.get('channel_title')} | Guest: {ev.metadata.get('guest_name')} | Ep: {ev.metadata.get('episode_number')} | URL: {ev.metadata.get('canonical_url')}")

    await yt.close()

if __name__ == "__main__":
    asyncio.run(test())
