import sys, asyncio
sys.path.insert(0, ".")
from unittest.mock import AsyncMock, MagicMock
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.models import DocumentChunkModel, DocumentModel
from app.retrieval.retriever import Retriever
from app.retrieval.youtube_service import YouTubePodcastService, YouTubeVideoMetadata


def create_guest_chunk(chunk_id, guest_name, guest_role="", show_name="The Nav Thethi Show",
                       episode_number=None, episode_title="", watch_url="", content_kind="podcast_episode"):
    chunk = MagicMock(spec=DocumentChunkModel)
    chunk.id = chunk_id
    chunk.document_id = "doc-123"
    chunk.content = f"{show_name} Episode {episode_number} | {guest_name}" if episode_number else f"{show_name} | {guest_name}"
    chunk.heading_path = f"Podcasts > {show_name} | E{episode_number}" if episode_number else f"Podcasts > {show_name}"
    chunk.section = "Podcasts"
    chunk.subsection = show_name
    chunk.source_type = "PUBLISHED_CONTENT"
    chunk.scope_type = "shared"
    chunk.persona_id = None
    chunk.token_count = 120
    chunk.chunk_index = 0
    chunk.chunk_metadata = {
        "guest_name": guest_name, "guest_role": guest_role,
        "content_kind": content_kind, "show_name": show_name,
        "episode_number": episode_number, "episode_title": episode_title,
        "watch_url": watch_url, "direct_watch_url": watch_url,
    }
    doc = MagicMock(spec=DocumentModel)
    doc.name = "Podcasts.md"
    doc.knowledge_base = "Podcasts"
    chunk.document = doc
    return chunk


async def main():
    session = AsyncMock(spec=AsyncSession)
    ch27 = create_guest_chunk("c27", "Gary Lyng", "Executive GTM Leader", episode_number=27,
                              episode_title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
                              watch_url="https://www.youtube.com/watch?v=FrhkVtVsGK0")
    ch26 = create_guest_chunk("c26", "Gary Lyng", "Executive GTM Leader", episode_number=26,
                              episode_title="Hidden Budget Drain", watch_url="https://www.youtube.com/watch?v=UkSgGhiPec4")
    ch25 = create_guest_chunk("c25", "Gary Lyng", "Executive GTM Leader", episode_number=25,
                              episode_title="Content Mesh", watch_url="https://www.youtube.com/watch?v=UU8BNp3UYak")
    ch24 = create_guest_chunk("c24", "Thomas (Tom) Fox", "Chief Compliance Officer", episode_number=24,
                              episode_title="From Red Tape to ROI", watch_url="https://www.youtube.com/watch?v=Kc6lQXWizwc")
    result = MagicMock()
    result.scalars.return_value.all.return_value = [ch27, ch26, ch25, ch24]
    session.execute = AsyncMock(return_value=result)

    emb = AsyncMock(); emb.embed_text = AsyncMock(return_value=[0.1] * 1536)
    retriever = Retriever(session=session, embedding_service=emb, youtube_service=AsyncMock(spec=YouTubePodcastService))

    roster = await retriever._lookup_guest_roster("Can you provide me a list of guests who appeared on Nav's podcast?")
    print("None!" if roster is None else roster.metadata.get("guest_counts"))
    if roster:
        for ln in roster.content.splitlines():
            print("  ", ln)


asyncio.run(main())
