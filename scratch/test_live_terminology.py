import sys
import os
import asyncio
import json
sys.path.insert(0, os.path.abspath("."))
from datetime import datetime, timezone

from app.core.config import Settings
from app.llm.gateway import LLMGateway
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.retrieval.retriever import Retriever

async def test_live_terminology():
    settings = Settings()
    print(f"Active Model: {settings.DEFAULT_LLM_MODEL}")
    print(f"OpenRouter Base URL: {settings.OPENROUTER_BASE_URL}")

    gateway = LLMGateway()
    prompt = PromptLoader().load()
    builder = ResponsePromptBuilder(ivan_prompt=prompt)
    retriever = Retriever(session=None, embedding_service=None)

    # Authoritative assessment/framework evidence from retriever
    evidence = await retriever._lookup_assessment("Where can I complete the Strategic Maturity Assessment?")

    # Scenario 1: "What is the Strategic Maturity Framework?"
    q1 = "What is the Strategic Maturity Framework?"
    req1 = ResponseGenerationRequest(
        current_user_message=q1,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.FRAMEWORK, requires_knowledge=True, query=q1),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[evidence] if evidence else []
    )
    resp1 = await gateway.generate(
        messages=builder.build(req1),
        model=settings.DEFAULT_LLM_MODEL,
        temperature=0.2,
        max_tokens=600
    )
    ans1 = resp1.content
    print("\n" + "="*80)
    print(f"Q1: {q1}")
    print("="*80)
    print(ans1)

    # Scenario 2: "How do I assess my company's maturity?"
    q2 = "How do I assess my company's maturity?"
    req2 = ResponseGenerationRequest(
        current_user_message=q2,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.FRAMEWORK, requires_knowledge=True, query=q2),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[evidence] if evidence else []
    )
    resp2 = await gateway.generate(
        messages=builder.build(req2),
        model=settings.DEFAULT_LLM_MODEL,
        temperature=0.2,
        max_tokens=600
    )
    ans2 = resp2.content
    print("\n" + "="*80)
    print(f"Q2: {q2}")
    print("="*80)
    print(ans2)

    # Scenario 3: "Where can I complete the Strategic Maturity Assessment?"
    q3 = "Where can I complete the Strategic Maturity Assessment?"
    req3 = ResponseGenerationRequest(
        current_user_message=q3,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.FRAMEWORK, requires_knowledge=True, query=q3),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[evidence] if evidence else []
    )
    resp3 = await gateway.generate(
        messages=builder.build(req3),
        model=settings.DEFAULT_LLM_MODEL,
        temperature=0.2,
        max_tokens=600
    )
    ans3 = resp3.content
    print("\n" + "="*80)
    print(f"Q3: {q3}")
    print("="*80)
    print(ans3)

    # Scenario 4: "What does the assessment evaluate?"
    q4 = "What does the assessment evaluate?"
    req4 = ResponseGenerationRequest(
        current_user_message=q4,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.ASSESSMENT_METHODOLOGY, requires_knowledge=True, query=q4),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[evidence] if evidence else []
    )
    resp4 = await gateway.generate(
        messages=builder.build(req4),
        model=settings.DEFAULT_LLM_MODEL,
        temperature=0.2,
        max_tokens=600
    )
    ans4 = resp4.content
    print("\n" + "="*80)
    print(f"Q4: {q4}")
    print("="*80)
    print(ans4)

    # Scenario 5: "Tell me more about the framework's leadership pillar." (Multi-turn follow-up on Q4)
    q5 = "Tell me more about the framework's leadership pillar."
    now = datetime.now(timezone.utc)
    ctx5 = ConversationContext(
        session_id="live-session-1",
        conversation_id="live-conv-1",
        recent_messages=[
            Message(id="m1", conversation_id="live-conv-1", role=MessageRole.USER, content=q4, created_at=now),
            Message(id="m2", conversation_id="live-conv-1", role=MessageRole.ASSISTANT, content=ans4, created_at=now)
        ]
    )
    req5 = ResponseGenerationRequest(
        current_user_message=q5,
        conversation_context=ctx5,
        intent_result=IntentResult(intent_type=IntentType.FRAMEWORK, requires_knowledge=True, query=q5),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[evidence] if evidence else []
    )
    resp5 = await gateway.generate(
        messages=builder.build(req5),
        model=settings.DEFAULT_LLM_MODEL,
        temperature=0.2,
        max_tokens=600
    )
    ans5 = resp5.content
    print("\n" + "="*80)
    print(f"Q5 (Follow-up): {q5}")
    print("="*80)
    print(ans5)

    results = {
        "Q1": {"query": q1, "answer": ans1},
        "Q2": {"query": q2, "answer": ans2},
        "Q3": {"query": q3, "answer": ans3},
        "Q4": {"query": q4, "answer": ans4},
        "Q5": {"query": q5, "answer": ans5},
    }
    with open("scratch/live_terminology_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nSaved live terminology results to scratch/live_terminology_results.json")

if __name__ == "__main__":
    asyncio.run(test_live_terminology())
