from app.intelligence.schemas import RoutingDecision

r = RoutingDecision.model_validate({"knowledge_bases": None, "source_types": None})
print(r.source_types)
