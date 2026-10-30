import sys
import os
sys.path.insert(0, os.path.abspath("."))

import asyncio
import json
from app.db.session import AsyncSessionLocal
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest

QUESTIONS = [
    # Episode / Podcast queries
    ("Q1", "What is the latest episode of The Nav Thethi Show?", False),
    ("Q2", "Who is the latest guest?", True),
    ("Q3", "Tell me about Episode 27 of The Nav Thethi Show.", False),
    ("Q4", "Who was the guest in Episode 27?", False),
    ("Q5", "Episode 16.", False),
    ("Q6", "What did the guest discuss in Episode 16?", True),
    ("Q7", "Where can I watch that episode?", True),
    # Blog queries
    ("Q8", "What is Nav's latest blog post?", False),
    ("Q9", "Summarize that blog.", True),
    ("Q10", "Give me the direct link to the blog.", True),
    # Published content & Fallback queries
    ("Q11", "What was the Rhona Bradshaw podcast about?", False),
    ("Q12", "Tell me about a podcast episode that does not exist.", False),
]

async def run_tests():
    conversation_id = None
    session_id = None
    results = []

    async with AsyncSessionLocal() as session:
        orchestrator = ConversationQAOrchestrator(session=session)

        for q_id, q_text, is_followup in QUESTIONS:
            print(f"\n=======================================================")
            print(f"[{q_id}] QUESTION: {q_text} (followup={is_followup})")
            
            # Start fresh conversation if not a followup
            curr_conv_id = conversation_id if is_followup else None
            curr_sess_id = session_id if is_followup else None

            req = QARequest(
                question=q_text,
                conversation_id=curr_conv_id,
                session_id=curr_sess_id
            )

            try:
                res = await orchestrator.answer(req)
                conversation_id = res.conversation_id
                session_id = res.session_id

                print(f"STATUS: {res.status.value}")
                print(f"ANSWER:\n{res.answer}")

                # Extract debug metadata if present
                pipe_meta = res.metadata.get("pipeline_metadata", {})
                ret_meta = pipe_meta.get("retrieval_metadata", {})
                routing = pipe_meta.get("routing_decision", {})
                docs = ret_meta.get("matched_document_names", [])

                rec = {
                    "id": q_id,
                    "question": q_text,
                    "is_followup": is_followup,
                    "status": res.status.value,
                    "answer": res.answer,
                    "matched_documents": docs,
                    "routing": routing
                }
                results.append(rec)
            except Exception as e:
                print(f"ERROR: {e}")
                results.append({
                    "id": q_id,
                    "question": q_text,
                    "error": str(e)
                })

    with open("scratch/live_acceptance_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n\nAll 12 live acceptance tests complete! Results saved to scratch/live_acceptance_results.json.")

if __name__ == "__main__":
    asyncio.run(run_tests())
