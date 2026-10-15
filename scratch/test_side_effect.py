import sys, os
sys.path.insert(0, os.path.abspath("."))
import asyncio
from unittest.mock import AsyncMock, MagicMock
from app.db.models import DocumentChunkModel, DocumentModel
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope

def create_mock_chunk(chunk_id, content, metadata):
    chunk = MagicMock(spec=DocumentChunkModel)
    chunk.id = chunk_id
    chunk.document_id = "doc-123"
    chunk.content = content
    chunk.heading_path = "Website > Columns"
    chunk.section = "Website"
    chunk.subsection = "Columns"
    chunk.source_type = "PUBLISHED_CONTENT"
    chunk.scope_type = "shared"
    chunk.persona_id = None
    chunk.token_count = 120
    chunk.embedding = [0.1] * 1536
    chunk.chunk_metadata = metadata
    chunk.chunk_index = 0
    doc = MagicMock(spec=DocumentModel)
    doc.name = "Website.md"
    doc.knowledge_base = "Website Export"
    chunk.document = doc
    return chunk

async def test():
    mock_session = AsyncMock()
    mock_es = AsyncMock()
    mock_es.embed_text = AsyncMock(return_value=[0.1]*1536)
    retriever = Retriever(session=mock_session, embedding_service=mock_es)

    newest_col = create_mock_chunk("chunk-1", "From Yield Crisis", {"title": "From Yield Crisis", "publication_date": "2026-08-18"})
    older_col = create_mock_chunk("chunk-2", "Have You Recognized", {"title": "Have You Recognized", "publication_date": "2022-05-26"})

    call_num = 0
    async def mock_execute(stmt):
        nonlocal call_num
        call_num += 1
        print(f"Executing call {call_num} with stmt:\n{stmt}")
        if call_num == 1:
            res = MagicMock()
            res.scalar_one_or_none.return_value = newest_col
            return res
        else:
            res = MagicMock()
            res.scalars.return_value.all.return_value = [older_col]
            return res

    mock_session.execute = mock_execute

    query = RetrievalQuery(
        query_text="What is Nav's most recent column?",
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_global=True)
    )
    result = await retriever.retrieve(query)
    print("Success! Result evidence count:", len(result.evidence))
    for e in result.evidence:
        print("Evidence:", e.metadata.get("title"), e.metadata.get("publication_date"), "score:", e.similarity_score)

asyncio.run(test())
