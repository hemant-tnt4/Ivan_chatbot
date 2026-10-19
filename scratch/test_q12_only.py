import asyncio
import sys
import os
sys.path.insert(0, os.path.abspath("."))
from app.db.session import AsyncSessionLocal
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest

async def test_nonexistent_episodes():
    questions = [
        "Tell me about a podcast episode that does not exist.",
        "Tell me about Episode 99 of The Nav Thethi Show.",
        "Tell me about the episode featuring Elon Musk.",
        "Can you summarize the podcast episode about quantum computing with John Doe?"
    ]
    async with AsyncSessionLocal() as session:
        orchestrator = ConversationQAOrchestrator(session=session)
        for q in questions:
            print("=" * 60)
            print("Q:", q)
            req = QARequest(question=q)
            res = await orchestrator.answer(req)
            print("STATUS:", res.status)
            print("ANSWER:", res.answer)

if __name__ == "__main__":
    asyncio.run(test_nonexistent_episodes())
