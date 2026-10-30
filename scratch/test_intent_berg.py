import asyncio
from app.db.session import AsyncSessionLocal
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator

async def test():
    async with AsyncSessionLocal() as session:
        orchestrator = ConversationQAOrchestrator(session)
        intent_res = await orchestrator._analyze_intent(
            "What were Scott Berg's main takeaways?",
            None,
            ["Podcasts", "Nav Persona", "Website Export"]
        )
        print('normalized_query:', intent_res.normalized_query)
        print('intent_type:', intent_res.intent_type)
        print('requires_knowledge:', intent_res.requires_knowledge)
        routing = orchestrator.kb_router.route(intent_res, ["Podcasts", "Nav Persona", "Website Export"])
        print('routing knowledge_bases:', routing.knowledge_bases)
        print('routing knowledge_base_filters:', routing.knowledge_base_filters)

asyncio.run(test())
