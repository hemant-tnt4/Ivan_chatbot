"""
End-to-end live retrieval verification script.
Tests live database retrieval for entity resolution:
- Scott Brinker query
- Scott Berg query
- Comparison query (Scott Brinker and Scott Berg)
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.db.session import AsyncSessionLocal
from app.retrieval.retriever import Retriever
from app.retrieval.embeddings import BaseEmbeddingService
from app.retrieval.schemas import RetrievalQuery


class DummyEmbeddingService(BaseEmbeddingService):
    async def embed_text(self, text: str):
        return [0.0] * 1536

    async def embed_documents(self, texts):
        return [[0.0] * 1536 for _ in texts]


async def run_live_checks():
    async with AsyncSessionLocal() as session:
        emb_service = DummyEmbeddingService()
        retriever = Retriever(session=session, embedding_service=emb_service)

        print("\n--- TEST 1: Scott Brinker Query ---")
        brinker_results = await retriever._lookup_guest_or_person("What did Scott Brinker discuss with Nav?")
        print(f"Total evidence items returned: {len(brinker_results)}")
        for idx, ev in enumerate(brinker_results):
            guest = ev.metadata.get("guest_name")
            target = ev.metadata.get("target_entity")
            print(f"[{idx+1}] Doc: {ev.document_name} | Heading: {ev.heading_path} | Guest: {guest} | Target: {target}")
            assert "berg" not in (guest or "").lower(), f"Defect! Scott Berg returned for Scott Brinker query: {ev.heading_path}"
            assert target == "Scott Brinker", f"Wrong target entity: {target}"
        print("PASS: Scott Brinker query returned ONLY Scott Brinker evidence; no Scott Berg contamination.")

        print("\n--- TEST 2: Scott Berg Query ---")
        berg_results = await retriever._lookup_guest_or_person("What did Scott Berg discuss with Nav?")
        print(f"Total evidence items returned: {len(berg_results)}")
        for idx, ev in enumerate(berg_results):
            guest = ev.metadata.get("guest_name")
            target = ev.metadata.get("target_entity")
            print(f"[{idx+1}] Doc: {ev.document_name} | Heading: {ev.heading_path} | Guest: {guest} | Target: {target}")
            assert "brinker" not in (guest or "").lower(), f"Defect! Scott Brinker returned for Scott Berg query: {ev.heading_path}"
            assert target == "Scott Berg", f"Wrong target entity: {target}"
        print("PASS: Scott Berg query returned ONLY Scott Berg evidence; no Scott Brinker contamination.")

        print("\n--- TEST 3: Multi-Entity Comparison Query ---")
        compare_results = await retriever._lookup_guest_or_person("Compare Scott Brinker and Scott Berg.")
        print(f"Total evidence items returned: {len(compare_results)}")
        entities = set()
        for idx, ev in enumerate(compare_results):
            guest = ev.metadata.get("guest_name")
            target = ev.metadata.get("target_entity")
            entities.add(target)
            print(f"[{idx+1}] Doc: {ev.document_name} | Heading: {ev.heading_path} | Guest: {guest} | Target: {target}")
        
        assert "Scott Brinker" in entities, "Missing Scott Brinker evidence in comparison"
        assert "Scott Berg" in entities, "Missing Scott Berg evidence in comparison"
        print("PASS: Comparison query returned independently attributable evidence for BOTH entities!")


if __name__ == "__main__":
    asyncio.run(run_live_checks())
