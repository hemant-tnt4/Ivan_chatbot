from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope
from app.db.repositories.documents import DocumentRepository


@pytest.mark.asyncio
async def test_retrieval_falls_back_when_selected_bases_have_no_evidence():
    session = AsyncMock(spec=AsyncSession)
    empty_result = MagicMock()
    empty_result.scalars.return_value.all.return_value = []
    session.execute.side_effect = [MagicMock(), empty_result, empty_result]
    embedding_service = AsyncMock()
    embedding_service.embed_text.return_value = [0.0] * 1536

    retriever = Retriever(session=session, embedding_service=embedding_service)
    query = RetrievalQuery(
        query_text="What is SMAF?",
        knowledge_base_filters=["SMAF Framework"],
        scope=RetrievalScope(include_global=True, include_shared=True, include_persona=False)
    )

    result = await retriever.retrieve(query)

    assert session.execute.await_count == 3
    assert result.retrieval_metadata["knowledge_base_filters"] == ["SMAF Framework"]
    assert result.retrieval_metadata["knowledge_base_fallback_used"] is True
    assert result.retrieval_metadata["knowledge_base_fallback_reason"] == (
        "no_usable_evidence_in_selected_knowledge_bases"
    )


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
