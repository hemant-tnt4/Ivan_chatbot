import asyncio
from datetime import datetime, timezone
import uuid
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisInput
from app.intelligence.kb_router import KBRouter
from app.retrieval.schemas import RetrievedEvidence, RetrievalResult
from app.response.schemas import ResponseGenerationResult
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.schemas import ValidationRequest
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest

async def trace_conversation():
    print("=== TRACING MULTI-TURN CONVERSATION ===")
    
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
    
    # 1. Intent Analysis
    intent_analyzer = IntentAnalyzer()
    input_data = IntentAnalysisInput(
        current_message=q7,
        recent_context=[
            {"role": m.role.value if hasattr(m.role, "value") else m.role, "content": m.content}
            for m in messages
        ],
        available_knowledge_bases=["Company", "Governance Framework", "Nav Persona", "SMAF Framework", "Website Export", "Podcasts", "Media", "Digital Transformation", "Global Rules"]
    )
    intent_res = await intent_analyzer.analyze(input_data)
    print("1. Intent analysis result:")
    print("   intent_type:", intent_res.intent_type)
    print("   topics:", intent_res.topics)
    print("   selected_kbs:", intent_res.selected_knowledge_bases)
    print("   requires_knowledge:", intent_res.requires_knowledge)
    print("   requires_conversation_context:", intent_res.requires_conversation_context)
    print("   normalized_query:", intent_res.normalized_query)
    print("   metadata:", intent_res.metadata)
    
    # 2. KB Routing
    kb_router = KBRouter()
    routing = kb_router.route(intent_res, available_knowledge_bases=input_data.available_knowledge_bases)
    print("\n2. Routing decision:")
    print("   kbs:", routing.knowledge_bases)
    print("   filters:", routing.knowledge_base_filters)
    print("   source_types:", routing.source_types)
    print("   scopes:", routing.metadata.get("scopes"))
    
    # 3. Contextual Retrieval Query in QAOrchestrator._retrieve
    effective_query = q7
    if intent_res.normalized_query:
        effective_query = intent_res.normalized_query
    print("\n3. Retrieval query construction:")
    print("   Initial effective_query:", effective_query)
    
    import re
    has_pronoun_or_relative = bool(re.search(
        r"\b(?:she|her|he|him|his|they|them|it|this\s+episode|full\s+episode|the\s+episode|the\s+podcast|watch\s+it|the\s+interview)\b",
        effective_query,
        re.IGNORECASE
    ))
    print("   has_pronoun_or_relative:", has_pronoun_or_relative)
    print("   Final effective_query for retriever:", effective_query)
    
    # 4. Check what happens if retrieval returns evidence vs no evidence
    print("\n4A. Testing Validation when retrieval returns 0 evidence:")
    validator_orchestrator = ResponseValidationOrchestrator()
    sample_response_a = (
        "Nav Thethi and TNT4 can help by conducting a rapid diagnostic assessment of your marketing "
        "and lead automation processes, establishing a 30-day yield plan, and aligning marketing with sales "
        "to deliver qualified pipeline for board reporting."
    )
    gen_res_a = ResponseGenerationResult(response=sample_response_a, model="mock-model", finish_reason="stop")
    val_req_a = ValidationRequest(
        generated_response=sample_response_a,
        generation_result=gen_res_a,
        current_user_message=q7,
        conversation_context=conv_ctx,
        intent_result=intent_res,
        routing_decision=routing,
        retrieved_evidence=[]
    )
    val_res_a = validator_orchestrator.validate(val_req_a)
    print("   Validation status with 0 evidence:", val_res_a.status)
    for v in val_res_a.violations:
        print("   Violation:", v.code, v.message)
        
    print("\n4B. Testing Validation when retrieval returns evidence:")
    evidence = [
        RetrievedEvidence(
            chunk_id=str(uuid.uuid4()),
            document_id=str(uuid.uuid4()),
            document_name="TNT4 Company.md",
            content="TNT4 is an executive education and strategic architecture house founded by Digital Economist Nav Thethi. TNT4 applies The MATURITY Code™, SMAF 5x5, and Veto Protocol to move enterprises from functional operations to world-class, yield-bearing maturity across Digital, AI, Customer Experience, and Go-to-Market. The MATURITY Code focuses on Measure, Align, Translate, Upskill, Refine, Integrate, Track, and Yield.",
            heading_path="About TNT4",
            section="About TNT4",
            subsection=None,
            source_type="FACTUAL",
            scope_type="shared",
            persona_id=None,
            token_count=80,
            similarity_score=0.82
        ),
        RetrievedEvidence(
            chunk_id=str(uuid.uuid4()),
            document_id=str(uuid.uuid4()),
            document_name="Website.md",
            content="Nav Thethi is a digital strategist and thought leader in digital marketing, known for a distinct focus on customer experience and digital optimization. With a passion for crafting superior B2B digital experiences, Nav ensures that every customer's digital journey is relevant, reliable, and strategically aligned with overarching business objectives. Transforming enterprise digital strategy with proven results.",
            heading_path="About Nav Thethi",
            section="About Nav",
            subsection=None,
            source_type="PUBLISHED_CONTENT",
            scope_type="persona",
            persona_id="nav",
            token_count=70,
            similarity_score=0.79
        )
    ]
    gen_res_b = ResponseGenerationResult(response=sample_response_a, model="mock-model", finish_reason="stop")
    val_req_b = ValidationRequest(
        generated_response=sample_response_a,
        generation_result=gen_res_b,
        current_user_message=q7,
        conversation_context=conv_ctx,
        intent_result=intent_res,
        routing_decision=routing,
        retrieved_evidence=evidence
    )
    val_res_b = validator_orchestrator.validate(val_req_b)
    print("   Validation status with evidence:", val_res_b.status)
    for v in val_res_b.violations:
        print("   Violation:", v.code, v.message)
    for w in val_res_b.warnings:
        print("   Warning:", w.code, w.message)

if __name__ == "__main__":
    asyncio.run(trace_conversation())
