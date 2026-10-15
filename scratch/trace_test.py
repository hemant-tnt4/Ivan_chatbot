import sys, os
sys.path.insert(0, os.path.abspath("."))
import asyncio
from unittest.mock import AsyncMock, MagicMock
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope

async def test():
    session = AsyncMock()
    mock_es = AsyncMock()
    mock_es.embed_text = AsyncMock(return_value=[0.1]*1536)
    r = Retriever(session=session, embedding_service=mock_es)
    query = RetrievalQuery(
        query_text="What is Nav's most recent column?",
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_global=True)
    )
    await r.retrieve(query)
    print("execute call count:", session.execute.call_count)
    for i, call in enumerate(session.execute.call_args_list):
        print(f"Call {i}:", call)

asyncio.run(test())
