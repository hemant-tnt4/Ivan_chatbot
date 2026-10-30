import asyncio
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

def test_grounding():
    validator = GroundingValidator()
    
    # 6 previous messages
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
    intent_res = IntentResult(
        intent_type=IntentType.STRATEGIC,
        query=q7,
        topics=["ai_strategy", "consulting", "nav_persona"],
        selected_knowledge_bases=["Nav Persona", "Website Export", "Company"],
        confidence=0.95,
        requires_knowledge=True,
        requires_conversation_context=True,
        normalized_query=None
    )
    router = KBRouter()
    routing = router.route(intent_res, available_knowledge_bases=["Nav Persona", "Website Export", "Company", "SMAF Framework"])
    
    drafts = [
        "Nav Thethi can help by diagnosing your marketing automation and lead pipeline through a focused assessment, establishing a 30-day yield plan to align marketing and sales handoffs, and packaging measurable conversion metrics for your Q4 board presentation.",
        "Nav can help by conducting a Strategic Maturity Assessment Framework (SMAF) 5x5 diagnostic of your marketing tech and lead automation, helping align your marketing and sales handoffs into qualified pipeline, and preparing an executive progress report for the board.",
        "Nav Thethi provides strategic advisory and executive guidance to convert AI investments into measurable P&L yield. For your Q4 board initiative, he can help benchmark your marketing lead automation, align your teams, and establish an auditable 30-day yield plan.",
        "Nav Thethi and TNT4 specialize in digital marketing, customer experience, and marketing technology/GTM alignment. Nav helps enterprises move from pilot activity to measurable pipeline yield by evaluating maturity, establishing clear handoffs between marketing and sales, and creating executive dashboards suitable for board reporting.",
    ]
    
    print("--- CASE 1: 0 EVIDENCE RETRIEVED ---")
    for i, d in enumerate(drafts):
        gen = ResponseGenerationResult(response=d, model="mock", finish_reason="stop")
        req = ValidationRequest(
            generated_response=d,
            generation_result=gen,
            current_user_message=q7,
            conversation_context=conv_ctx,
            intent_result=intent_res,
            routing_decision=routing,
            retrieved_evidence=[]
        )
        res = validator.validate(req)
        print(f"Draft {i+1}: status={res.status.value}, violations={[v.code for v in res.violations]}")
        
    print("\n--- CASE 2: EVIDENCE ABOUT NAV & TNT4 RETRIEVED ---")
    evidence = [
        RetrievedEvidence(
            chunk_id=str(uuid.uuid4()),
            document_id=str(uuid.uuid4()),
            document_name="Nav Thethi Profile.md",
            content="Nav Thethi is a Digital Economist, Chief Maturity Architect, Strategic Architect, and founder of TNT4 Inc. His work focuses on diagnosing why AI and digital spend fails to become P&L yield. Core expertise includes digital/AI maturity measurement, SMAF 5x5, marketing technology/GTM alignment and Digital Closet, P&L attribution, and corporate transformation. Public website positioning describes Nav as a trusted advisor and corporate trainer specializing in digital transformation, customer experience, and marketing technology, helping business leaders align strategy, technology, and customer outcomes.",
            source_type="FACTUAL",
            scope_type="persona",
            persona_id="nav",
            token_count=100,
            similarity_score=0.85
        ),
        RetrievedEvidence(
            chunk_id=str(uuid.uuid4()),
            document_id=str(uuid.uuid4()),
            document_name="TNT4 Company.md",
            content="TNT4 is an executive education and strategic architecture house focused on frameworks that separate functional enterprises from world-class ones: Digital, AI, CX, and GTM. The MATURITY Code focuses on Measure, Align, Translate, Upskill, Refine, Integrate, Track, and Yield. We navigate the complexity so leadership can convert technology spend into measurable yield.",
            source_type="FACTUAL",
            scope_type="shared",
            persona_id=None,
            token_count=80,
            similarity_score=0.82
        )
    ]
    for i, d in enumerate(drafts):
        gen = ResponseGenerationResult(response=d, model="mock", finish_reason="stop")
        req = ValidationRequest(
            generated_response=d,
            generation_result=gen,
            current_user_message=q7,
            conversation_context=conv_ctx,
            intent_result=intent_res,
            routing_decision=routing,
            retrieved_evidence=evidence
        )
        res = validator.validate(req)
        print(f"Draft {i+1}: status={res.status.value}, violations={[v.code for v in res.violations]}")

test_grounding()
