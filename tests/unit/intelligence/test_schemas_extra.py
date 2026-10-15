from app.intelligence.schemas import RoutingDecision

def test_routing_decision_source_types_none_yields_empty_list():
    decision = RoutingDecision(knowledge_bases=None, source_types=None)
    assert decision.source_types == []
    assert decision.knowledge_bases == []
