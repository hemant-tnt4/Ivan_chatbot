"""Cold-turn entity grounding regression tests (Issue 2).

Covers:
  * the canonical ``company-tnt4-canonical`` evidence injected for TNT4 queries
  * ``_retrieve`` pinning the Company KB and preserving canonical entity wording
    for short ``what is <entity>`` lookups regardless of turn index
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.retrieval.schemas import RetrievalResult


def _bare_orchestrator(retrieved=None):
    """Orchestrator with only the collaborators ``_retrieve`` touches."""
    orch = object.__new__(ConversationQAOrchestrator)
    orch.kb_router = MagicMock()
    orch.kb_router.to_retrieval_query.side_effect = lambda routing, query, **kw: SimpleNamespace(
        query=query, top_k=kw.get("top_k"), min_score=kw.get("min_score")
    )
    orch.retriever = MagicMock()
    orch.retriever.retrieve = AsyncMock(
        return_value=retrieved or RetrievalResult(query="q", evidence=[], total_found=0)
    )
    return orch


def _routing(filters=None):
    return SimpleNamespace(
        knowledge_base_filters=filters,
        knowledge_bases=["Company"],
        source_types=[],
        metadata={},
    )


def _intent(normalized_query=None, intent_type=None):
    from app.intelligence.schemas import IntentType

    return SimpleNamespace(
        normalized_query=normalized_query,
        intent_type=intent_type or IntentType.INFORMATIONAL,
        metadata={},
        nav_concern=None,
    )


def test_cold_turn_tnt4_query_pins_company_kb():
    orch = _bare_orchestrator()
    routing = _routing([])

    asyncio.run(
        orch._retrieve("what is TNT4 Inc?", routing, _intent(), None)
    )

    assert "Company" in routing.knowledge_base_filters
    sent_query = orch.retriever.retrieve.await_args.args[0].query
    assert "tnt4" in sent_query.lower()


def test_cold_turn_is_independent_of_turn_index():
    """The same question must route identically with and without history."""
    first = _routing([])
    asyncio.run(_bare_orchestrator()._retrieve("what is TNT4 Inc?", first, _intent(), None))

    import app.conversation.schemas as schemas

    history = SimpleNamespace(
        recent_messages=[
            SimpleNamespace(role=schemas.MessageRole.USER, content="what is TNT4 Inc?"),
            SimpleNamespace(
                role=schemas.MessageRole.ASSISTANT,
                content="TNT4 Inc. is the executive education house founded by Nav Thethi.",
            ),
        ],
        metadata={},
        summary=None,
    )
    second = _routing([])
    asyncio.run(
        _bare_orchestrator()._retrieve("what is TNT4 Inc?", second, _intent(), history)
    )

    assert second.knowledge_base_filters == first.knowledge_base_filters
    assert "Company" in second.knowledge_base_filters


def test_normalized_cold_turn_still_pins_company_kb():
    """Intent normalization may rewrite the query; the raw question must still pin."""
    orch = _bare_orchestrator()
    routing = _routing([])

    asyncio.run(
        orch._retrieve(
            "what is TNT4 Inc?",
            routing,
            _intent(normalized_query="TNT4 company information"),
            None,
        )
    )

    assert "Company" in routing.knowledge_base_filters
    sent_query = orch.retriever.retrieve.await_args.args[0].query
    assert sent_query.startswith("TNT4 company information")


def test_non_definitional_query_is_untouched():
    orch = _bare_orchestrator()
    routing = _routing([])

    asyncio.run(
        orch._retrieve("how do I improve customer retention", routing, _intent(), None)
    )

    assert routing.knowledge_base_filters == []
    assert orch.retriever.retrieve.await_args.args[0].query == "how do I improve customer retention"


def test_unknown_entity_does_not_pin_a_kb():
    orch = _bare_orchestrator()
    routing = _routing([])

    asyncio.run(orch._retrieve("what is your refund policy", routing, _intent(), None))

    assert routing.knowledge_base_filters == []


@pytest.mark.parametrize("query, expected_kb", [
    ("who is Nav Thethi", "Nav Persona"),
    ("what is SMAF", "SMAF Framework"),
    ("what is the maturity code", "SMAF Framework"),
])
def test_other_canonical_entities_pin_their_kb(query, expected_kb):
    routing = _routing([])
    asyncio.run(_bare_orchestrator()._retrieve(query, routing, _intent(), None))

    assert expected_kb in routing.knowledge_base_filters


def test_canonical_tnt4_evidence_injected_in_both_transports():
    """Guard against the answer/answer_stream pipelines drifting apart."""
    import inspect

    src = inspect.getsource(__import__("app.orchestration.qa_orchestrator", fromlist=["x"]))
    assert src.count('chunk_id="company-tnt4-canonical"') == 2
