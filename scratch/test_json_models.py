import asyncio
import sys
sys.path.insert(0, ".")
from app.context.schemas import LLMMessage, MessageRole
from app.intelligence.prompts import INTENT_ANALYSIS_SYSTEM_PROMPT, INTENT_ANALYSIS_USER_PROMPT_TEMPLATE
from app.llm.gateway import LLMGateway

async def test_model(model_name):
    gateway = LLMGateway()
    user_prompt = INTENT_ANALYSIS_USER_PROMPT_TEMPLATE.format(
        available_knowledge_bases="[]",
        current_message="What is Nav's LinkedIn?",
        context_section=""
    )
    msgs = [
        LLMMessage(role=MessageRole.SYSTEM, content=INTENT_ANALYSIS_SYSTEM_PROMPT + "\nRespond with ONLY valid JSON. No reasoning or chain of thought."),
        LLMMessage(role=MessageRole.USER, content=user_prompt)
    ]
    try:
        raw = await gateway.generate(messages=msgs, model=model_name, temperature=0.1, max_tokens=400)
        print(f"[{model_name}] SUCCESS:")
        print(raw.content[:200])
    except Exception as e:
        print(f"[{model_name}] ERROR: {e}")

async def main():
    for m in [
        "dots-studio/dots-3-note-preview:free",
        "liquid/lfm-2.5-2.6b:free",
        "poolside/laguna-s-2.1:free",
        "cohere/north-mini-code:free",
    ]:
        await test_model(m)

asyncio.run(main())
