from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repositories.documents import DocumentRepository
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope


@pytest.mark.asyncio
async def test_retrieval_does_not_search_other_bases_when_selected_base_has_no_evidence():
    session = AsyncMock(spec=AsyncSession)
    empty_result = MagicMock()
    empty_result.scalars.return_value.all.return_value = []
    session.execute.side_effect = [MagicMock(), empty_result]
    embedding_service = AsyncMock()
    embedding_service.embed_text.return_value = [0.0] * 1536

    retriever = Retriever(session=session, embedding_service=embedding_service)
    query = RetrievalQuery(
        query_text="What is SMAF?",
        knowledge_base_filters=["SMAF Framework"],
        scope=RetrievalScope(include_global=True, include_shared=True, include_persona=False)
    )

    result = await retriever.retrieve(query)

    assert session.execute.await_count == 2
    assert result.retrieval_metadata["knowledge_base_filters"] == ["SMAF Framework"]
    assert result.evidence == []
    assert result.retrieval_metadata["knowledge_base_fallback_used"] is False


@pytest.mark.asyncio
async def test_retrieval_applies_minimum_similarity_score():
    session = AsyncMock(spec=AsyncSession)
    result = MagicMock()
    result.scalars.return_value.all.return_value = []
    session.execute.side_effect = [MagicMock(), result]
    embedding_service = AsyncMock()
    embedding_service.embed_text.return_value = [0.0] * 1536

    retriever = Retriever(session=session, embedding_service=embedding_service)
    query = RetrievalQuery(query_text="What is SMAF?", min_score=0.4)
    retriever._chunks_to_evidence = MagicMock(return_value=[
        MagicMock(similarity_score=0.39),
        MagicMock(similarity_score=0.4),
        MagicMock(similarity_score=0.8),
    ])

    evidence = await retriever._retrieve_evidence(query, [0.0] * 1536)

    assert [item.similarity_score for item in evidence] == [0.4, 0.8]


def test_search_query_filters_by_document_knowledge_bases():
    retriever = Retriever(
        session=MagicMock(spec=AsyncSession),
        embedding_service=MagicMock()
    )
    query = RetrievalQuery(
        query_text="What is SMAF?",
        knowledge_base_filters=["SMAF Framework", "Governance Framework"],
        scope=RetrievalScope(
            include_global=True,
            include_shared=True,
            include_persona=False
        )
    )

    statement = retriever._build_search_query(query, [0.0] * 1536)
    compiled = statement.compile(dialect=postgresql.dialect())

    assert "JOIN documents" in str(compiled)
    assert "documents.knowledge_base IN" in str(compiled)
    assert compiled.params["knowledge_base_1"] == [
        "SMAF Framework",
        "Governance Framework"
    ]


@pytest.mark.asyncio
async def test_catalog_lists_available_knowledge_bases():
    session = AsyncMock(spec=AsyncSession)
    result = MagicMock()
    result.scalars.return_value.all.return_value = ["Company", "SMAF Framework"]
    session.execute.return_value = result

    catalog = await DocumentRepository(session).list_knowledge_bases()

    assert catalog == ["Company", "SMAF Framework"]
    statement = session.execute.await_args.args[0]
    compiled = statement.compile(dialect=postgresql.dialect())
    assert "FROM documents" in str(compiled)
    assert "ORDER BY documents.knowledge_base" in str(compiled)
