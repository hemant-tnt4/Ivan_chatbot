"""Diagnose why routing_decision.knowledge_base_filters is null."""

from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentResult, IntentType

router = KBRouter()

# Simulate the scenario from the user's context
intent = IntentResult(
    query="What services does Nav Thethi provide?",
    intent_type=IntentType.UNKNOWN,
    topics=[],
    selected_knowledge_bases=[],
    confidence=0.4,
    requires_knowledge=True
)

# Get available KBs (simulating what would be returned from database)
available_knowledge_bases = [
    "Nav Persona",
    "Governance Framework",
    "SMAF Framework",
    "Company",
    "Digital Transformation",
    "Media",
    "Podcasts",
    "Website Export",
    "Global Rules"
]

routing = router.route(intent, available_knowledge_bases=available_knowledge_bases)

print("=" * 80)
print("ROUTING DECISION ANALYSIS")
print("=" * 80)
print(f"Intent Type: {intent.intent_type.value}")
print(f"Confidence: {intent.confidence}")
print(f"Requires Knowledge: {intent.requires_knowledge}")
print(f"Selected Knowledge Bases from Intent: {intent.selected_knowledge_bases}")
print()
print("Routing Decision:")
print(f"  knowledge_bases: {routing.knowledge_bases}")
print(f"  knowledge_base_filters: {routing.knowledge_base_filters}")
print(f"  persona_id: {routing.persona_id}")
print(f"  source_types: {routing.source_types}")
print()
print("Routing Metadata:")
for key, value in routing.metadata.items():
    print(f"  {key}: {value}")
print()

# Now test with higher confidence
print("=" * 80)
print("TEST WITH HIGHER CONFIDENCE (0.8)")
print("=" * 80)
intent_high_conf = IntentResult(
    query="What services does Nav Thethi provide?",
    intent_type=IntentType.PERSONA,
    topics=["nav_persona"],
    selected_knowledge_bases=["Nav Persona"],
    confidence=0.8,
    requires_knowledge=True
)

routing_high = router.route(intent_high_conf, available_knowledge_bases=available_knowledge_bases)

print("Routing Decision:")
print(f"  knowledge_bases: {routing_high.knowledge_bases}")
print(f"  knowledge_base_filters: {routing_high.knowledge_base_filters}")
print(f"  persona_id: {routing_high.persona_id}")
print(f"  source_types: {routing_high.source_types}")
print()
print("Routing Metadata:")
for key, value in routing_high.metadata.items():
    print(f"  {key}: {value}")
print()

# Test to_retrieval_query
print("=" * 80)
print("TO_RETRIEVAL_QUERY CONVERSION")
print("=" * 80)
retrieval_query = router.to_retrieval_query(routing, "What services does Nav Thethi provide?")
print(f"query_text: {retrieval_query.query_text}")
print(f"top_k: {retrieval_query.top_k}")
print(f"scope:")
print(f"  include_global: {retrieval_query.scope.include_global}")
print(f"  include_shared: {retrieval_query.scope.include_shared}")
print(f"  include_persona: {retrieval_query.scope.include_persona}")
print(f"  persona_id: {retrieval_query.scope.persona_id}")
print(f"knowledge_base_filters: {retrieval_query.knowledge_base_filters}")
print(f"source_type_filters: {retrieval_query.source_type_filters}")
