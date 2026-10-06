from typing import List, Optional, Set, Dict
import sys
import os

# Add ingestion to path for KnowledgeSourceType import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'ingestion'))

from app.intelligence.schemas import (
    IntentResult,
    RoutingDecision,
    IntentType,
    KnownTopic
)
from app.retrieval.schemas import RetrievalQuery, RetrievalScope, ScopeType
from schemas import KnowledgeSourceType


class KBRouter:
    """
    Routes intent to appropriate knowledge bases.

    Responsibilities:
    - Map IntentResult to RetrievalQuery
    - Use controlled deterministic mappings
    - Reject unknown KB identifiers
    - Support multiple KB routing
    - No direct database access
    - No LLM calls
    - Deterministic after intent analysis
    """

    # Canonical KB mappings (controlled vocabulary)
    TOPIC_TO_SOURCE_TYPES: Dict[KnownTopic, List[KnowledgeSourceType]] = {
        KnownTopic.SMAF: [KnowledgeSourceType.FRAMEWORK],
        KnownTopic.MATURITY_CODE: [KnowledgeSourceType.FRAMEWORK],
        KnownTopic.AI_GOVERNANCE: [KnowledgeSourceType.FRAMEWORK],
        KnownTopic.TNT4: [KnowledgeSourceType.FACTUAL],
        KnownTopic.DIGITAL_TRANSFORMATION: [KnowledgeSourceType.FACTUAL],
        KnownTopic.NAV_PERSONA: [
            KnowledgeSourceType.BEHAVIOR,
            KnowledgeSourceType.REASONING,
            KnowledgeSourceType.FACTUAL,
            KnowledgeSourceType.SPECIAL_CONTEXT
        ],
        KnownTopic.MEDIA_CONTENT: [KnowledgeSourceType.PUBLISHED_CONTENT],
        KnownTopic.PODCASTS: [KnowledgeSourceType.PUBLISHED_CONTENT],
        KnownTopic.WEBSITE: [KnowledgeSourceType.PUBLISHED_CONTENT],
        KnownTopic.GLOBAL_RULES: [KnowledgeSourceType.GLOBAL_RULES],
        KnownTopic.ASSESSMENT: [KnowledgeSourceType.FRAMEWORK],
    }

    # Intent type to scope mappings
    INTENT_TO_SCOPES: Dict[IntentType, List[ScopeType]] = {
        IntentType.PERSONA: [ScopeType.PERSONA],
        IntentType.COMPANY: [ScopeType.SHARED],
        IntentType.FRAMEWORK: [ScopeType.SHARED],
        IntentType.STRATEGIC: [ScopeType.SHARED, ScopeType.GLOBAL],
        IntentType.INFORMATIONAL: [ScopeType.SHARED, ScopeType.GLOBAL, ScopeType.PERSONA],
        IntentType.EXPLANATORY: [ScopeType.SHARED, ScopeType.GLOBAL, ScopeType.PERSONA],
        IntentType.COMPARATIVE: [ScopeType.SHARED, ScopeType.GLOBAL, ScopeType.PERSONA],
        IntentType.DIAGNOSTIC: [ScopeType.SHARED, ScopeType.GLOBAL, ScopeType.PERSONA],
        IntentType.CONVERSATIONAL: [],  # No retrieval needed
        IntentType.PERSONAL_ASSESSMENT: [],  # Handled by Assessment API
        IntentType.ASSESSMENT_BENCHMARK: [],  # Handled by Assessment API
        IntentType.ASSESSMENT_METHODOLOGY: [ScopeType.SHARED, ScopeType.GLOBAL],
        IntentType.UNKNOWN: [ScopeType.SHARED, ScopeType.GLOBAL, ScopeType.PERSONA],  # Broad fallback
    }

    def __init__(self, default_persona_id: Optional[str] = "nav"):
        self.default_persona_id = default_persona_id

    def route(self, intent: IntentResult, persona_id: Optional[str] = None) -> RoutingDecision:
        """
        Route intent to knowledge bases.

        Args:
            intent: Analyzed intent result
            persona_id: Optional persona ID (uses default if not specified)

        Returns:
            RoutingDecision with KB selection
        """
        persona_id = persona_id or self.default_persona_id

        # If conversational and no knowledge needed, return empty routing
        if intent.intent_type == IntentType.CONVERSATIONAL and not intent.requires_knowledge:
            return RoutingDecision(
                knowledge_bases=[],
                source_types=[],
                persona_id=None,  # No persona needed for conversational
                confidence=intent.confidence,
                fallback_used=False,
                metadata={"reason": "conversational_no_knowledge"}
            )
            
        # If personal assessment or benchmark, never retrieve from pgvector
        if intent.intent_type in (IntentType.PERSONAL_ASSESSMENT, IntentType.ASSESSMENT_BENCHMARK):
            return RoutingDecision(
                knowledge_bases=[],
                source_types=[],
                persona_id=None,
                confidence=intent.confidence,
                fallback_used=False,
                metadata={"reason": "assessment_api_backend"}
            )

        # Determine source types from topics
        source_types: Set[str] = set()
        known_topics: Set[KnownTopic] = set()

        for topic_str in intent.topics:
            try:
                topic = KnownTopic(topic_str.lower())
                known_topics.add(topic)
                if topic in self.TOPIC_TO_SOURCE_TYPES:
                    for st in self.TOPIC_TO_SOURCE_TYPES[topic]:
                        source_types.add(st.value)
            except ValueError:
                # Unknown topic - ignore
                pass

        # If no source types identified, use intent-based fallback
        if not source_types and intent.requires_knowledge:
            source_types = self._get_fallback_source_types(intent.intent_type)

        # Determine scopes based on intent type
        scopes = self.INTENT_TO_SCOPES.get(intent.intent_type, [ScopeType.SHARED, ScopeType.GLOBAL])

        # Build scope configuration
        include_global = ScopeType.GLOBAL in scopes
        include_shared = ScopeType.SHARED in scopes
        include_persona = ScopeType.PERSONA in scopes

        # Convert to list for Pydantic
        source_types_list = list(source_types) if source_types else []

        # Check if fallback was used
        fallback_used = not known_topics and intent.requires_knowledge

        return RoutingDecision(
            knowledge_bases=[persona_id] if include_persona else [],
            source_types=source_types_list,
            persona_id=persona_id if include_persona else None,
            confidence=intent.confidence,
            fallback_used=fallback_used,
            metadata={
                "intent_type": intent.intent_type.value,
                "known_topics": [t.value for t in known_topics],
                "scopes": [s.value for s in scopes],
                "reason": "fallback" if fallback_used else "topic_based"
            }
        )

    def to_retrieval_query(
        self,
        routing: RoutingDecision,
        original_query: str,
        top_k: int = 5,
        min_score: Optional[float] = None
    ) -> RetrievalQuery:
        """
        Convert routing decision to RetrievalQuery.

        Args:
            routing: Routing decision from route()
            original_query: Original user query
            top_k: Number of results to retrieve
            min_score: Minimum similarity score

        Returns:
            RetrievalQuery for Phase 3 retriever
        """
        # Build scope from routing decision
        scope = RetrievalScope(
            include_global=True,  # Always include global if source_types allows
            include_shared=True,
            include_persona=routing.persona_id is not None,
            persona_id=routing.persona_id
        )

        # Use normalized query if available, otherwise original
        query_text = original_query  # Could use routing.metadata.get("normalized_query") if added

        return RetrievalQuery(
            query_text=query_text,
            top_k=top_k,
            scope=scope,
            source_type_filters=routing.source_types,
            min_score=min_score,
            rerank=False
        )

    def _get_fallback_source_types(self, intent_type: IntentType) -> Set[str]:
        """Get fallback source types based on intent type."""
        # Default to shared and global for most intents
        fallback_map = {
            IntentType.PERSONA: {KnowledgeSourceType.BEHAVIOR.value, KnowledgeSourceType.FACTUAL.value},
            IntentType.COMPANY: {KnowledgeSourceType.FACTUAL.value},
            IntentType.FRAMEWORK: {KnowledgeSourceType.FRAMEWORK.value},
            IntentType.STRATEGIC: {KnowledgeSourceType.FRAMEWORK.value, KnowledgeSourceType.FACTUAL.value},
        }

        return fallback_map.get(intent_type, {
            KnowledgeSourceType.FACTUAL.value,
            KnowledgeSourceType.FRAMEWORK.value
        })
