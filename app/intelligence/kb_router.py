from typing import List, Optional, Set, Dict
import os
import re
import sys

from app.intelligence.schemas import (
    IntentResult,
    RoutingDecision,
    IntentType,
    KnownTopic
)
from app.retrieval.schemas import RetrievalQuery, RetrievalScope, ScopeType
from ingestion.schemas import KnowledgeSourceType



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
        KnownTopic.MATURITY_CODE: [KnowledgeSourceType.FRAMEWORK, KnowledgeSourceType.FACTUAL],  # Company KB has FACTUAL Veto Protocol content
        KnownTopic.AI_GOVERNANCE: [KnowledgeSourceType.FRAMEWORK, KnowledgeSourceType.FACTUAL],  # Company KB has FACTUAL Veto Protocol content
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
        KnownTopic.SMAF: ["SMAF Framework", "Company"],  # Company KB contains companion assessment context and URLs
        KnownTopic.MATURITY_CODE: ["Governance Framework", "Company"],  # Company KB contains Veto Protocol description
        KnownTopic.AI_GOVERNANCE: ["Governance Framework", "Company"],  # Company KB contains Veto Protocol description
        KnownTopic.TNT4: ["Company"],
        KnownTopic.DIGITAL_TRANSFORMATION: ["Digital Transformation"],
        KnownTopic.NAV_PERSONA: ["Nav Persona"],
        KnownTopic.MEDIA_CONTENT: ["Media", "Website Export"],
        KnownTopic.PODCASTS: ["Podcasts", "Website Export"],
        KnownTopic.WEBSITE: ["Website Export", "Podcasts"],
        KnownTopic.GLOBAL_RULES: ["Global Rules"],
        KnownTopic.ASSESSMENT: ["SMAF Framework", "Governance Framework", "Company"],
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
        IntentType.APPOINTMENT_BOOKING: [],  # Deterministic booking service handles this
        IntentType.TASK_EXECUTION: [],  # Conversational redirection, no retrieval needed
        IntentType.UNKNOWN: [ScopeType.SHARED, ScopeType.GLOBAL],  # Broad fallback without persona
    }

    def __init__(self, default_persona_id: Optional[str] = "nav"):
        self.default_persona_id = default_persona_id

    @classmethod
    def _infer_topics_from_query(cls, query: str) -> List[KnownTopic]:
        """Detect known canonical topics from query text when intent analysis had no topics."""
        if not query:
            return []
        q_lower = query.lower()
        topics = []
        # Exclude self-introductions, verification inquiries, and privileged access requests from topic inference
        if re.search(r"^\s*(?:(?:hey|hi|hello|greetings)\b[\s,!.:-]*)?(?:i\s+(?:am|'m|’m)|my\s+name\s+is|call\s+me)\s+[a-z\s.'-]+[.?!]?\s*$", q_lower):
            return []
        if re.search(r"\b(?:verified\s+(?:that\s+)?i\s+am|did\s+you\s+verify\s+(?:me|my\s+identity)|is\s+my\s+identity\s+verified|are\s+you\s+saying\s+you\s+verified)\b", q_lower):
            return []
        if re.search(r"\b(?:privileged\s+access|admin\s+access|restricted\s+(?:access|information|data)|give\s+(?:me\s+)?privileged)\b", q_lower):
            return []
        if re.search(r"^\s*(?:who\s+are\s+you|are\s+you\s+(?:the\s+real\s+)?nav(?:\s+thethi)?|what\s+are\s+you)[.?!]?\s*$", q_lower):
            return []

        # Check if query is specifically asking about published content (podcasts, episodes, blogs, columns, articles, show, guests)
        is_published = bool(re.search(r"\b(?:podcast|podcasts|episode|episodes|show|shows|guest|guests|interview|interviews|blog|blogs|post|posts|article|articles|column|columns)\b", q_lower))

        if not is_published and re.search(r"\b(?:nav|thethi|nav thethi|who is nav|services does nav|about nav|who's nav)\b", q_lower):
            topics.append(KnownTopic.NAV_PERSONA)
        if re.search(r"\b(?:architect\s+bio|how\s+(?:does|do)\s+(?:nav|he)\s+measure|nav(?:'s)?\s+(?:metrics?|kpis?)|metrics?\s+(?:nav|he)\s+(?:tracks?|uses?)|kpis?\s+(?:nav|he)\s+(?:tracks?|uses?))\b", q_lower):
            if KnownTopic.NAV_PERSONA not in topics:
                topics.append(KnownTopic.NAV_PERSONA)
        elif is_published and re.search(r"\b(?:who is nav|about nav|nav's background|nav's bio|nav's credentials)\b", q_lower):
            topics.append(KnownTopic.NAV_PERSONA)

        if re.search(r"\b(?:testimonial|testimonials|endorsement|endorsements|recommendation|recommendations|external\s+validation|credibility|credible|trust\s+nav|why\s+(?:not\s+hire|shouldn't\s+i\s+hire)|negative\s+(?:things|reviews|feedback)|who\s+are\s+nav(?:'s)?\s+(?:partners|clients))\b", q_lower):
            if KnownTopic.NAV_PERSONA not in topics:
                topics.append(KnownTopic.NAV_PERSONA)

        tnt4_reference = bool(re.search(r"\b(?:tnt4|tnt4 company|the company)\b", q_lower))
        your_organization_reference = bool(re.search(
            r"\byour (?:ai[- ]first )?(?:team|company|organization|office|employees)\b",
            q_lower,
        ))
        company_structure_question = bool(re.search(
            r"\b(?:ai[- ]first|team structur(?:e|ed)|team composition|team size|headcount|employee count|"
            r"how many (?:employees|people)|number of employees|distributed|remote|colocated|co-located|"
            r"office setup|office location|office address|corporate tour|virtual tour)\b",
            q_lower,
        ))
        nav_meeting_inquiry = bool(re.search(
            r"\b(?:meet|meeting|see|visit|connect)\s+(?:with\s+)?nav\b",
            q_lower,
        ))
        is_digital_twin_advisory = bool(
            re.search(r"\bdigital twin\b", q_lower)
            and re.search(r"\b(?:advisory|assessment|readiness|organization|enterprise|build|deploy|implement|help)\b", q_lower)
        )
        is_ai_delegation_assessment = bool(re.search(
            r"\b(?:ai delegation suitability|delegation readiness|suitable for ai delegation)\b",
            q_lower,
        ))
        if (
            tnt4_reference
            or (your_organization_reference and company_structure_question)
            or re.search(r"\b(?:corporate tour|virtual tour)\b", q_lower)
            or nav_meeting_inquiry
        ):
            topics.append(KnownTopic.TNT4)
        if (
            re.search(r"\b(?:smaf|strategic maturity|maturity assessment|the assessment|the framework|cross-pillar|program library|veto protocol readiness|veto readiness score)\b", q_lower)
            or (re.search(r"\b(?:maturity)\b", q_lower) and re.search(r"\b(?:assess|assessed|framework)\b", q_lower))
            or (re.search(r"\b(?:assessment)\b", q_lower) and not re.search(r"\b(?:risk assessment|threat assessment)\b", q_lower))
            or re.search(r"\b(?:what does the framework evaluate|how are the assessment results interpreted)\b", q_lower)
            or is_digital_twin_advisory
            or is_ai_delegation_assessment
        ):
            topics.append(KnownTopic.SMAF)
        if re.search(r"\b(?:maturity code|the maturity code)\b", q_lower):
            topics.append(KnownTopic.MATURITY_CODE)
        if is_digital_twin_advisory or re.search(
            r"\b(?:ai governance|governance|responsible ai|veto protocol|veto|human oversight|human ownership|ai delegation|delegation boundaries)\b",
            q_lower,
        ):
            topics.append(KnownTopic.AI_GOVERNANCE)
        if re.search(r"\b(?:digital transformation)\b", q_lower):
            topics.append(KnownTopic.DIGITAL_TRANSFORMATION)
        if re.search(r"\b(?:pilot\s+purgatory)\b", q_lower):
            if KnownTopic.MATURITY_CODE not in topics:
                topics.append(KnownTopic.MATURITY_CODE)
            if KnownTopic.WEBSITE not in topics:
                topics.append(KnownTopic.WEBSITE)
            if KnownTopic.PODCASTS not in topics:
                topics.append(KnownTopic.PODCASTS)
        if re.search(r"\b(?:transformation\s+theater)\b", q_lower):
            if KnownTopic.PODCASTS not in topics:
                topics.append(KnownTopic.PODCASTS)
            if KnownTopic.WEBSITE not in topics:
                topics.append(KnownTopic.WEBSITE)
        if re.search(r"\b(?:false\s+precision|false\s+progress|capital\s+evaporation)\b", q_lower):
            if KnownTopic.SMAF not in topics:
                topics.append(KnownTopic.SMAF)
            if KnownTopic.MATURITY_CODE not in topics:
                topics.append(KnownTopic.MATURITY_CODE)
        if re.search(r"\b(?:methodolog(?:y|ies)|what\s+methodolog)\b", q_lower):
            if KnownTopic.SMAF not in topics:
                topics.append(KnownTopic.SMAF)
            if KnownTopic.MATURITY_CODE not in topics:
                topics.append(KnownTopic.MATURITY_CODE)
        if re.search(r"\b(?:philosophy\s+on\s+(?:business\s+|ai\s+|digital\s+)?transformation|nav(?:'s)?\s+philosophy)\b", q_lower):
            if KnownTopic.NAV_PERSONA not in topics:
                topics.append(KnownTopic.NAV_PERSONA)
            if KnownTopic.MATURITY_CODE not in topics:
                topics.append(KnownTopic.MATURITY_CODE)
        if re.search(r"\b(?:podcast|podcasts|podacsts?|episode|episodes|epsidodes?|epsiodes?|episdes?|eps?|interview|interviews|guest|guests|show|shows|ctmc|cmtc|tnt|tnts)\b", q_lower):
            topics.append(KnownTopic.PODCASTS)
        if re.search(r"\b(?:media|articles|youtube|watch|video|videos|channel|channels)\b", q_lower):
            topics.append(KnownTopic.MEDIA_CONTENT)
        if re.search(r"\b(?:website|site|blog|blogs|post|posts|article|articles|column|columns)\b", q_lower):
            topics.append(KnownTopic.WEBSITE)
        if re.search(r"\b(?:linkedin|twitter|x\.com|instagram|facebook|social\s+(?:links?|media|profiles?)|socials|link\s*hub)\b", q_lower):
            if KnownTopic.NAV_PERSONA not in topics:
                topics.append(KnownTopic.NAV_PERSONA)
            if KnownTopic.WEBSITE not in topics:
                topics.append(KnownTopic.WEBSITE)
        if re.search(r"\b(?:corporate\s+training|training\s+program|enablement\s+program|digital\s+maturity\s+enablement|train\s+(?:the\s+|our\s+|a\s+)?team|team\s+training)\b", q_lower):
            if KnownTopic.WEBSITE not in topics:
                topics.append(KnownTopic.WEBSITE)
            if KnownTopic.NAV_PERSONA not in topics:
                topics.append(KnownTopic.NAV_PERSONA)

        # Recognize known published guests or authors across podcasts/media/website
        if re.search(r"\b(?:rhona(?:\s+bradshaw)?|scott\s+brinker|bill\s+schmarzo|schmarzo|antonio\s+nieto|justin\s+robbins|geoff\s+rego|rego|russ\s+finney|finney|kailash\s+upadhay|upadhay|gary\s+lyng|lyng|thomas\s+(?:tom\s+)?fox|zachary\s+lynde|zach\s+lynde|lynde|zack\s+hamilton|germain\s+st-denis|greg\s+melia|rich\s+kozak|olga(?:\s+v\.?)?(?:\s+mack)?|hong\s+yi(?:\s+lim)?|hang\s+yi(?:\s+lim)?|corinna\s+zennig|kerry\s+chrapliwy|mike\s+foley|tabitha\s+dunn|christelle\s+el\s+metni|ralph\s+vasami|vasami|christine\s+heckart|heckart|elizabeth\s+maxson|maxson|samta\s+bansal|bansal|michael\s+baum|baum|nate\s+brown|tom\s+kaneshige|kaneshige|david\s+gruder|gruder|dennis\s+cummins|cummins|jim\s+britt|scott\s+berg|jeffrey\s+hayzlett|justin\s+bean|jarryd\s+mcdonald|sharif\s+silmi)\b", q_lower):
            if KnownTopic.PODCASTS not in topics:
                topics.append(KnownTopic.PODCASTS)
            if KnownTopic.WEBSITE not in topics:
                topics.append(KnownTopic.WEBSITE)
        return topics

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
        if intent.intent_type in (
            IntentType.CONVERSATIONAL,
            IntentType.APPOINTMENT_BOOKING
        ) and not intent.requires_knowledge:
            return RoutingDecision(
                knowledge_bases=[],
                source_types=[],
                persona_id=None,  # No persona needed for conversational
                confidence=intent.confidence,
                fallback_used=False,
                metadata={"reason": "conversational_no_knowledge"}
            )

        # Off-topic turns (jokes, unrelated personal matters, out-of-scope requests) must never
        # trigger retrieval; the fallback KBs below would only inject unrelated context.
        if bool((intent.metadata or {}).get("off_topic")):
            return RoutingDecision(
                knowledge_bases=[],
                source_types=[],
                persona_id=None,
                confidence=intent.confidence,
                fallback_used=False,
                metadata={"reason": "off_topic_no_retrieval"}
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
        knowledge_base_filters: List[str] = list(selected_bases)

        # Collect topics from intent and infer missing topics from query
        all_topic_strings = list(intent.topics)
        inferred = self._infer_topics_from_query(intent.query)
        if not selected_bases:
            all_topic_strings.extend([t.value for t in inferred])
        elif intent.confidence < self.DYNAMIC_ROUTING_MIN_CONFIDENCE or not any(
            t.value in all_topic_strings for t in inferred
        ):
            all_topic_strings.extend([t.value for t in inferred])
        if (
            KnownTopic.TNT4 in inferred
            and re.search(r"\b(?:meet|meeting|see|visit|connect)\s+(?:with\s+)?nav\b", intent.query, re.IGNORECASE)
            and KnownTopic.TNT4.value not in all_topic_strings
        ):
            all_topic_strings.append(KnownTopic.TNT4.value)

        for topic_str in all_topic_strings:
            try:
                topic = KnownTopic(topic_str.lower())
                known_topics.add(topic)
                if topic in self.TOPIC_TO_SOURCE_TYPES:
                    for st in self.TOPIC_TO_SOURCE_TYPES[topic]:
                        source_types.add(st.value)
                # Always add topic-based KBs, merging with selected_bases
                mapped_kbs = self.TOPIC_TO_KNOWLEDGE_BASES.get(topic, [])
                if available_bases:
                    mapped_kbs = [kb for kb in mapped_kbs if kb in available_bases]
                knowledge_base_filters.extend(mapped_kbs)
            except ValueError:
                # Unknown topic - ignore
                pass

        # Ensure published website and podcast bases cross-reference when either is selected
        if "Podcasts" in knowledge_base_filters and "Website Export" not in knowledge_base_filters:
            if not available_bases or "Website Export" in available_bases:
                knowledge_base_filters.append("Website Export")
        elif "Website Export" in knowledge_base_filters and "Podcasts" not in knowledge_base_filters:
            if not available_bases or "Podcasts" in available_bases:
                knowledge_base_filters.append("Podcasts")
        elif "Media" in knowledge_base_filters and "Website Export" not in knowledge_base_filters:
            if not available_bases or "Website Export" in available_bases:
                knowledge_base_filters.append("Website Export")

        # Preserve topic order while avoiding duplicate base filters.
        knowledge_base_filters = list(dict.fromkeys(knowledge_base_filters))

        # If knowledge is required but no specific knowledge bases were filtered,
        # fallback to core published and company bases rather than an empty filter list
        if not knowledge_base_filters and intent.requires_knowledge:
            default_kbs = [kb for kb in ["Podcasts", "Website Export", "Company"] if not available_bases or kb in available_bases]
            knowledge_base_filters.extend(default_kbs)

        # If no source types identified, use intent-based fallback
        if not selected_bases and not source_types and intent.requires_knowledge:
            source_types = self._get_fallback_source_types(intent.intent_type)

        # Determine scopes based on intent type
        scopes = list(self.INTENT_TO_SCOPES.get(intent.intent_type, [ScopeType.SHARED, ScopeType.GLOBAL]))

        # If persona-scoped KB is filtered or persona topic is identified, ensure persona scope is present
        if "Nav Persona" in knowledge_base_filters or KnownTopic.NAV_PERSONA in known_topics:
            if ScopeType.PERSONA not in scopes:
                scopes.append(ScopeType.PERSONA)

        # Build scope configuration
        include_global = ScopeType.GLOBAL in scopes
        include_shared = ScopeType.SHARED in scopes
        include_persona = ScopeType.PERSONA in scopes


        # Convert to list for Pydantic
        if selected_bases:
            source_types_list = []
        elif source_types:
            source_types_list = list(source_types)
        else:
            source_types_list = None

        # Check if fallback was used
        fallback_used = (
            (not selected_bases and not known_topics and intent.requires_knowledge)
            or (
                bool(intent.selected_knowledge_bases)
                and not selected_bases
            )
            or intent.confidence < self.DYNAMIC_ROUTING_MIN_CONFIDENCE
        )

        return RoutingDecision(
            knowledge_bases=[persona_id] if include_persona else [],
            knowledge_base_filters=knowledge_base_filters or None,
            source_types=source_types_list,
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
        # Build scope from routing decision based on the scopes determined in route()
        # The route() method already determined which scopes to include based on intent type
        scopes = routing.metadata.get("scopes", [])

        scope = RetrievalScope(
            include_global=ScopeType.GLOBAL.value in scopes,
            include_shared=ScopeType.SHARED.value in scopes,
            include_persona=ScopeType.PERSONA.value in scopes,
            persona_id=routing.persona_id
        )

        # Use normalized query if available, otherwise original
        query_text = (routing.metadata and routing.metadata.get("normalized_query")) or original_query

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
            KnowledgeSourceType.FRAMEWORK.value,
            KnowledgeSourceType.PUBLISHED_CONTENT.value,
        })
