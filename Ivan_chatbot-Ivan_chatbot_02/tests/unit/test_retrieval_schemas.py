import pytest
from app.retrieval.schemas import RetrievalQuery, RetrievalScope, RetrievedEvidence, RetrievalResult


def test_retrieval_scope_default():
    """Verify default retrieval scope includes all knowledge types."""
    scope = RetrievalScope()
    assert scope.include_global is True
    assert scope.include_shared is True
    assert scope.include_persona is True
    assert scope.persona_id == "nav"


def test_retrieval_scope_custom():
    """Verify custom retrieval scope configuration."""
    scope = RetrievalScope(
        include_global=False,
        include_shared=True,
        include_persona=True,
        persona_id="nav"
    )
    assert scope.include_global is False
    assert scope.include_shared is True
    assert scope.include_persona is True
    assert scope.persona_id == "nav"


def test_retrieval_query_default():
    """Verify default retrieval query configuration."""
    query = RetrievalQuery(query_text="test query")
    assert query.query_text == "test query"
    assert query.top_k == 5
    assert query.scope.include_global is True
    assert query.scope.include_shared is True
    assert query.scope.include_persona is True
    assert query.source_type_filters is None
    assert query.min_score is None
    assert query.rerank is False


def test_retrieval_query_custom():
    """Verify custom retrieval query configuration."""
    query = RetrievalQuery(
        query_text="test query",
        top_k=10,
        scope=RetrievalScope(include_global=False),
        source_type_filters=["FACTUAL", "FRAMEWORK"],
        min_score=0.7,
        rerank=True
    )
    assert query.top_k == 10
    assert query.scope.include_global is False
    assert query.source_type_filters == ["FACTUAL", "FRAMEWORK"]
    assert query.min_score == 0.7
    assert query.rerank is True


def test_retrieved_evidence_schema():
    """Verify RetrievedEvidence schema validation."""
    evidence = RetrievedEvidence(
        chunk_id="123",
        document_id="456",
        document_name="Test Doc.md",
        content="Test content",
        source_type="FACTUAL",
        scope_type="shared",
        persona_id=None,
        token_count=10,
        similarity_score=0.85
    )
    assert evidence.chunk_id == "123"
    assert evidence.similarity_score == 0.85
    assert evidence.scope_type == "shared"


def test_retrieval_result_schema():
    """Verify RetrievalResult schema validation."""
    evidence1 = RetrievedEvidence(
        chunk_id="1",
        document_id="1",
        document_name="Doc1.md",
        content="Content 1",
        source_type="FACTUAL",
        scope_type="shared",
        persona_id=None,
        token_count=10,
        similarity_score=0.9
    )
    evidence2 = RetrievedEvidence(
        chunk_id="2",
        document_id="2",
        document_name="Doc2.md",
        content="Content 2",
        source_type="FRAMEWORK",
        scope_type="global",
        persona_id=None,
        token_count=15,
        similarity_score=0.8
    )

    result = RetrievalResult(
        query="test query",
        evidence=[evidence1, evidence2],
        total_found=2
    )
    assert result.query == "test query"
    assert len(result.evidence) == 2
    assert result.total_found == 2
