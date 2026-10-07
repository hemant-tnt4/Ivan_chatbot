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
    DYNAMIC_ROUTING_MIN_CONFIDENCE = 0.65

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
    }

    TOPIC_TO_KNOWLEDGE_BASES: Dict[KnownTopic, List[str]] = {
        KnownTopic.SMAF: ["SMAF Framework"],
        KnownTopic.MATURITY_CODE: ["Governance Framework"],
        KnownTopic.AI_GOVERNANCE: ["Governance Framework"],
        KnownTopic.TNT4: ["Company"],
        KnownTopic.DIGITAL_TRANSFORMATION: ["Digital Transformation"],
        KnownTopic.NAV_PERSONA: ["Nav Persona"],
        KnownTopic.MEDIA_CONTENT: ["Media"],
        KnownTopic.PODCASTS: ["Podcasts"],
        KnownTopic.WEBSITE: ["Website Export"],
        KnownTopic.GLOBAL_RULES: ["Global Rules"],
        KnownTopic.ASSESSMENT: ["SMAF Framework", "Governance Framework"],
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
        IntentType.UNKNOWN: [ScopeType.SHARED, ScopeType.GLOBAL, ScopeType.PERSONA],  # Broad fallback
    }

    def __init__(self, default_persona_id: Optional[str] = "nav"):
        self.default_persona_id = default_persona_id

    def route(
        self,
        intent: IntentResult,
        persona_id: Optional[str] = None,
        available_knowledge_bases: Optional[List[str]] = None
    ) -> RoutingDecision:
        """
        Route intent to knowledge bases.

        Args:
            intent: Analyzed intent result
            persona_id: Optional persona ID (uses default if not specified)

        Returns:
            RoutingDecision with KB selection
        """
        persona_id = persona_id or self.default_persona_id
        available_bases = set(available_knowledge_bases or [])
        selected_bases = list(dict.fromkeys(
            name for name in intent.selected_knowledge_bases
            if name in available_bases
        ))
        if intent.confidence < self.DYNAMIC_ROUTING_MIN_CONFIDENCE:
            selected_bases = []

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

        # Determine source types from topics
        source_types: Set[str] = set()
        known_topics: Set[KnownTopic] = set()
        knowledge_base_filters: List[str] = list(selected_bases)

        for topic_str in intent.topics:
            try:
                topic = KnownTopic(topic_str.lower())
                known_topics.add(topic)
                if topic in self.TOPIC_TO_SOURCE_TYPES:
                    for st in self.TOPIC_TO_SOURCE_TYPES[topic]:
                        source_types.add(st.value)
                if not selected_bases:
                    knowledge_base_filters.extend(
                        self.TOPIC_TO_KNOWLEDGE_BASES.get(topic, [])
                    )
            except ValueError:
                # Unknown topic - ignore
                pass

        # Preserve topic order while avoiding duplicate base filters.
        knowledge_base_filters = list(dict.fromkeys(knowledge_base_filters))

        # If no source types identified, use intent-based fallback
        if not selected_bases and not source_types and intent.requires_knowledge:
            source_types = self._get_fallback_source_types(intent.intent_type)

        # Determine scopes based on intent type
        scopes = self.INTENT_TO_SCOPES.get(intent.intent_type, [ScopeType.SHARED, ScopeType.GLOBAL])

        # Build scope configuration
        include_global = ScopeType.GLOBAL in scopes
        include_shared = ScopeType.SHARED in scopes
        include_persona = ScopeType.PERSONA in scopes

        # Convert to list for Pydantic
        source_types_list = list(source_types) if source_types else None

        # Check if fallback was used
        fallback_used = (
            (not selected_bases and not known_topics and intent.requires_knowledge)
            or (
                bool(intent.selected_knowledge_bases)
                and not selected_bases
            )
        )

        return RoutingDecision(
            knowledge_bases=[persona_id] if include_persona else [],
            knowledge_base_filters=knowledge_base_filters or None,
            source_types=[] if selected_bases else source_types_list,
            persona_id=persona_id if include_persona else None,
            confidence=intent.confidence,
            fallback_used=fallback_used,
            metadata={
                "intent_type": intent.intent_type.value,
                "known_topics": [t.value for t in known_topics],
                "dynamic_selection_used": bool(selected_bases),
                "knowledge_base_filters": knowledge_base_filters,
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
            knowledge_base_filters=routing.knowledge_base_filters,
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
