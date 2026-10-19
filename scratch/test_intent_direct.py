import asyncio
import sys
sys.path.insert(0, ".")
from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.schemas import IntentAnalysisInput
from app.llm.gateway import LLMGateway
from app.core.config import settings

async def main():
    print("Testing IntentAnalyzer with model:", settings.DEFAULT_LLM_MODEL)
    gateway = LLMGateway()
    analyzer = IntentAnalyzer(gateway)
    
    # Call gateway directly first to see raw output
    from app.context.schemas import LLMMessage, MessageRole
    from app.intelligence.prompts import INTENT_ANALYSIS_SYSTEM_PROMPT, INTENT_ANALYSIS_USER_PROMPT_TEMPLATE
    user_prompt = INTENT_ANALYSIS_USER_PROMPT_TEMPLATE.format(
        available_knowledge_bases="[]",
        current_message="What is Nav's LinkedIn?",
        context_section=""
    )
    msgs = [
        LLMMessage(role=MessageRole.SYSTEM, content=INTENT_ANALYSIS_SYSTEM_PROMPT),
        LLMMessage(role=MessageRole.USER, content=user_prompt)
    ]
    raw = await gateway.generate(messages=msgs, model=settings.DEFAULT_LLM_MODEL, temperature=0.3, max_tokens=500)
    print("RAW OUTPUT:", repr(raw.content))

asyncio.run(main())
