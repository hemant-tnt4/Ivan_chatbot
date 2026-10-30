import asyncio
import re
import uuid
from datetime import datetime, timezone
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType
from app.intelligence.kb_router import KBRouter
from app.retrieval.schemas import RetrievedEvidence
from app.response.schemas import ResponseGenerationResult
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import ValidationRequest

def test_proposed_logic():
    now = datetime.now(timezone.utc)
    messages = [
        Message(
            id=str(uuid.uuid4()),
            conversation_id="conv-1",
            role=MessageRole.USER,
            content="We are already late in Q4, we have to show the AI implementation to the board on a large scale. How can you help?",
            created_at=now
        ),
        Message(
            id=str(uuid.uuid4()),
            conversation_id="conv-1",
            role=MessageRole.ASSISTANT,
            content="To tailor this for your board presentation, which business outcome will they judge most heavily—operational cost reduction, revenue growth, or risk governance?",
            created_at=now
        ),
        Message(
            id=str(uuid.uuid4()),
            conversation_id="conv-1",
            role=MessageRole.USER,
            content="Leads through AI automation. Mainly marketing.",
            created_at=now
        ),
        Message(
            id=str(uuid.uuid4()),
            conversation_id="conv-1",
            role=MessageRole.ASSISTANT,
            content="For marketing lead automation under a tight Q4 deadline, focus on measuring qualified leads that convert to pipeline rather than raw lead volume. A 30-day yield plan can benchmark your baseline conversion, align marketing and sales handoffs, and deliver an auditable progress report for the board.",
            created_at=now
        ),
        Message(
            id=str(uuid.uuid4()),
            conversation_id="conv-1",
            role=MessageRole.USER,
            content="What is SMA?",
            created_at=now
        ),
        Message(
            id=str(uuid.uuid4()),
            conversation_id="conv-1",
            role=MessageRole.ASSISTANT,
            content="The Strategic Maturity Assessment Framework (SMAF) 5x5 is a diagnostic model created by Nav Thethi and TNT4 that evaluates organizational maturity across five capability pillars and five stages from Awareness to Transformation.",
            created_at=now
        ),
    ]
    conv_ctx = ConversationContext(
        conversation_id="conv-1",
        session_id="sess-1",
        recent_messages=messages,
        metadata={}
    )
    
    q7 = "How exactly can Nav help?"
    
    # 1. Test IntentAnalyzer with context extraction
    context_text = " ".join(m.content for m in messages[-6:]).lower()
    
    topics = ["ai_strategy", "consulting", "nav_persona"]
    context_keywords = []

    if any(kw in context_text for kw in ["marketing", "lead", "leads", "pipeline", "gtm", "customer experience", "cx"]):
        topics.append("website")
        context_keywords.append("AI marketing lead automation qualified pipeline")

    if any(kw in context_text for kw in ["sma", "smaf", "maturity", "yield plan", "assessment", "board", "q4"]):
        topics.extend(["smaf", "maturity_code"])
        context_keywords.append("SMAF 5x5 strategic maturity assessment 30-day yield plan board reporting")

    candidate_kbs = ["Nav Persona", "Website Export", "Company"]
    if any(t in ["smaf", "maturity_code"] for t in topics):
        # We can select up to 3 most relevant KBs for the primary catalog:
        candidate_kbs = ["Nav Persona", "Website Export", "Company"]

    available_kbs = ["Company", "Governance Framework", "Nav Persona", "SMAF Framework", "Website Export", "Podcasts", "Media"]
    matched_kbs = [kb for kb in candidate_kbs if kb in available_kbs][:3]
    normalized_query = f"{q7} Nav TNT4 {' '.join(context_keywords)}"
    
    intent_res = IntentResult(
        intent_type=IntentType.STRATEGIC,
        query=q7,
        topics=list(dict.fromkeys(topics)),
        selected_knowledge_bases=matched_kbs,
        confidence=0.95,
        requires_knowledge=True,
        requires_conversation_context=True,
        normalized_query=normalized_query,
        metadata={"classification": "consulting_engagement_inquiry"}
    )
    print("1. Intent Result:")
    print("   topics:", intent_res.topics)
    print("   selected_kbs:", intent_res.selected_knowledge_bases)
    print("   normalized_query:", intent_res.normalized_query)
    
    # 2. Test KBRouter
    router = KBRouter()
    routing = router.route(intent_res, available_knowledge_bases=available_kbs)
    print("\n2. Routing Decision:")
    print("   filters:", routing.knowledge_base_filters)
    print("   scopes:", routing.metadata.get("scopes"))
    
    # 3. Test _retrieve query expansion
    effective_query = q7
    if intent_res.normalized_query:
        effective_query = intent_res.normalized_query
    print("\n3. Effective Query for Retriever:")
    print("   ", effective_query)
    
    # 4. Test Evidence & Grounding Validation
    evidence = [
        RetrievedEvidence(
            chunk_id=str(uuid.uuid4()),
            document_id=str(uuid.uuid4()),
            document_name="Nav Thethi Profile.md",
            content="Nav Thethi is a Digital Economist, Chief Maturity Architect, Strategic Architect, and founder of TNT4 Inc. His work focuses on diagnosing why AI and digital spend fails to become P&L yield and sequencing the operating reform required to recover value. Core expertise includes digital/AI maturity measurement; SMAF 5×5; MATURITY Code™; B2B customer experience and digital journeys; marketing technology/GTM alignment and Digital Closet; P&L attribution; and corporate transformation. Public website positioning describes Nav as a trusted advisor and corporate trainer specializing in digital transformation, customer experience, and marketing technology, helping business leaders align strategy, technology, and customer outcomes through digital governance, data strategy, CX innovation, and measurable impact.",
            source_type="FACTUAL",
            scope_type="persona",
            persona_id="nav",
            token_count=120,
            similarity_score=0.90
        ),
        RetrievedEvidence(
            chunk_id=str(uuid.uuid4()),
            document_id=str(uuid.uuid4()),
            document_name="TNT4 Company.md",
            content="TNT4 Inc. is an executive strategy house founded by Digital Economist Nav Thethi. It benchmarks organizational performance through The MATURITY Code™ and the SMAF 5×5 matrix, and governs agentic systems with Veto Protocol — so Digital, AI, CX, and GTM investments produce yield instead of Pilot Purgatory. The MATURITY Code is built on eight principles: Measure, Align, Translate, Upskill, Refine, Integrate, Track, and Yield. Track deploys real-time, auditable performance measurement against institutional KPIs with lineage that a board can trust. Yield ruthlessly prioritizes only initiatives with clear, measurable ROI.",
            source_type="FACTUAL",
            scope_type="shared",
            persona_id=None,
            token_count=110,
            similarity_score=0.88
        ),
        RetrievedEvidence(
            chunk_id=str(uuid.uuid4()),
            document_id=str(uuid.uuid4()),
            document_name="SMAF 5x5 With Piller.md",
            content="Unified knowledge for the Strategic Maturity Assessment Framework (SMAF) 5×5. Five pillars: Technology & Infrastructure, Data & Analytics, Customer Experience, Talent & Culture, Leadership & Strategy. Five stages: Awareness, Experimentation, Integration, Optimization, Transformation. Organizations that measure first avoid capital misallocation and position themselves as leaders in AI-driven productivity.",
            source_type="FRAMEWORK",
            scope_type="shared",
            persona_id=None,
            token_count=90,
            similarity_score=0.86
        ),
        RetrievedEvidence(
            chunk_id=str(uuid.uuid4()),
            document_id=str(uuid.uuid4()),
            document_name="Nav Behaviour & Voice.md",
            content="Complex — marketing, data, and sales all broken. How I would think: Digital Closet / shared metrics / data pillar often binds. How I would respond: That is one system, not three departments. If CDP and CRM cannot hand off a qualified account, you do not have a content problem. Binding constraint is usually data plus split CMO/CFO scorecards. First 30 days: one shared pipeline definition, one owner, a stop-list for disconnected tools. We do not 'fix CX, data, and culture' in one pass. Say what will be true in 30 days vs what will not. Offer the 30-day measurement, not a fake complete plan.",
            source_type="BEHAVIOR",
            scope_type="persona",
            persona_id="nav",
            token_count=120,
            similarity_score=0.84
        )
    ]
    
    grounded_response = (
        "Nav Thethi and TNT4 can help by conducting a rapid diagnostic using the Strategic Maturity "
        "Assessment Framework (SMAF) 5×5, focusing on your marketing technology, data lineage, and GTM alignment. "
        "Applying The MATURITY Code™ principles (Measure, Align, Track, Yield), Nav helps leadership shift from "
        "raw automated lead volume to qualified pipeline by establishing shared marketing-to-sales handoffs "
        "and clear P&L attribution. For your Q4 board deadline, he can structure an auditable 30-day yield plan "
        "that baselines current conversion, defunds disconnected tooling, and delivers an executive dashboard "
        "demonstrating measurable progress. While Nav provides executive advisory, operating architecture, and "
        "enablement, specific technical implementations for particular third-party marketing software are not "
        "detailed in available records. The recommended next step is to initiate a Strategic Maturity Assessment "
        "or schedule an executive consultation with Nav."
    )
    
    validator = GroundingValidator()
    gen = ResponseGenerationResult(response=grounded_response, model="gpt-4o-mini", finish_reason="stop")
    val_req = ValidationRequest(
        generated_response=grounded_response,
        generation_result=gen,
        current_user_message=q7,
        conversation_context=conv_ctx,
        intent_result=intent_res,
        routing_decision=routing,
        retrieved_evidence=evidence
    )
    res = validator.validate(val_req)
    print("\n4. Validation Result:")
    print("   status:", res.status.value)
    print("   violations:", [v.message for v in res.violations])
    print("   warnings:", [w.message for w in res.warnings])

test_proposed_logic()
