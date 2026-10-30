import asyncio
from app.db.session import AsyncSessionLocal
from app.retrieval.retriever import Retriever
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.schemas import RetrievalQuery
from app.retrieval.youtube_service import YouTubePodcastService

async def test_queries():
    emb = get_embedding_service()
    yt = YouTubePodcastService()
    async with AsyncSessionLocal() as session:
        retriever = Retriever(session=session, embedding_service=emb, youtube_service=yt)

        queries = [
            ("Scott Brinker Query", "What did Scott Brinker discuss with Nav?"),
            ("Scott Berg Query", "What did Scott Berg discuss with Nav?"),
            ("Comparison Query", "Compare Scott Brinker and Scott Berg")
        ]

        for label, q in queries:
            print(f"\n==========================================")
            print(f"TEST: {label} -> '{q}'")
            print(f"==========================================")
            rq = RetrievalQuery(query_text=q, top_k=5)
            res = await retriever.retrieve(rq)
            print(f"Total evidence retrieved: {len(res.evidence)}")
            for i, ev in enumerate(res.evidence):
                title = ev.metadata.get("episode_title") or ev.document_name or ""
                guest = ev.metadata.get("guest_name", "")
                target_ent = ev.metadata.get("target_entity", "")
                kind = ev.metadata.get("content_kind", "")
                url = ev.metadata.get("canonical_url", "")
                snippet = ev.content.replace('\n', ' ')[:140]
                print(f"  [{i+1}] Target: '{target_ent}' | Guest: '{guest}' | Kind: '{kind}' | URL: {url}")
                print(f"      Heading: {ev.heading_path}")
                print(f"      Snippet: {snippet}...\n")

            # Verification assertions
            if label == "Scott Brinker Query":
                assert any("Scott Brinker" in (e.metadata.get("guest_name") or e.content) for e in res.evidence), "Missing Scott Brinker"
                assert not any("Scott Berg" in (e.metadata.get("guest_name") or "") for e in res.evidence), "Scott Berg contaminated Brinker query!"
                print(">>> VERIFIED: Scott Brinker query contains Scott Brinker evidence with ZERO Scott Berg contamination!")

            elif label == "Scott Berg Query":
                assert any("Scott Berg" in (e.metadata.get("guest_name") or e.content) for e in res.evidence), "Missing Scott Berg"
                assert not any("Scott Brinker" in (e.metadata.get("guest_name") or "") for e in res.evidence), "Scott Brinker contaminated Berg query!"
                print(">>> VERIFIED: Scott Berg query contains Scott Berg evidence with ZERO Scott Brinker contamination!")

            elif label == "Comparison Query":
                has_brinker = any("Scott Brinker" in (e.metadata.get("target_entity") or e.metadata.get("guest_name") or e.content) for e in res.evidence)
                has_berg = any("Scott Berg" in (e.metadata.get("target_entity") or e.metadata.get("guest_name") or e.content) for e in res.evidence)
                assert has_brinker, "Missing Scott Brinker evidence in comparison"
                assert has_berg, "Missing Scott Berg evidence in comparison"
                print(">>> VERIFIED: Comparison query retrieved evidence for BOTH Scott Brinker AND Scott Berg independently!")

if __name__ == "__main__":
    asyncio.run(test_queries())
