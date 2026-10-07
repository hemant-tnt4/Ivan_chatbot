import json
from typing import Optional

from app.llm.gateway import LLMGateway
from app.llm.schemas import LLMRequest, LLMResponse
from app.context.schemas import LLMMessage, MessageRole
from app.intelligence.schemas import (
    IntentResult,
    IntentAnalysisInput,
    IntentType
)
from app.intelligence.prompts import (
    INTENT_ANALYSIS_SYSTEM_PROMPT,
    INTENT_ANALYSIS_USER_PROMPT_TEMPLATE
)
from app.core.exceptions import AIEngineException


class IntentAnalysisError(AIEngineException):
    """Raised when intent analysis fails."""
    pass


class IntentAnalyzer:
    """
    Analyzes user intent using the LLM Gateway.

    Responsibilities:
    - Transform user message + context into structured intent
    - Use existing LLMGateway for LLM calls
    - Validate LLM output with Pydantic
    - Handle malformed output gracefully
    - No direct database access
    - No direct OpenRouter calls
    """

    def __init__(self, llm_gateway: Optional[LLMGateway] = None):
        self.llm_gateway = llm_gateway or LLMGateway()

    async def analyze(self, input_data: IntentAnalysisInput) -> IntentResult:
        """
        Analyze user intent.

        Args:
            input_data: Intent analysis input with message and context

        Returns:
            IntentResult with structured intent information

        Raises:
            IntentAnalysisError: If analysis fails
        """
        # Build context section for prompt
        context_section = ""
        if input_data.recent_context:
            context_section += "\nRecent Conversation:\n"
            for msg in input_data.recent_context[-3:]:  # Last 3 messages
                role = msg.get("role", "unknown")
                content = msg.get("content", "")
                context_section += f"{role}: {content}\n"

        if input_data.conversation_summary:
            context_section += f"\nConversation Summary:\n{input_data.conversation_summary}\n"

        # Build user prompt
        user_prompt = INTENT_ANALYSIS_USER_PROMPT_TEMPLATE.format(
            available_knowledge_bases=json.dumps(input_data.available_knowledge_bases),
            current_message=input_data.current_message,
            context_section=context_section if context_section else ""
        )

        # Build LLM request
        messages = [
            LLMMessage(role=MessageRole.SYSTEM, content=INTENT_ANALYSIS_SYSTEM_PROMPT),
            LLMMessage(role=MessageRole.USER, content=user_prompt)
        ]

        request = LLMRequest(
            messages=messages,
            model="openai/gpt-4o-mini",  # Use fast model for intent analysis
            temperature=0.3,  # Low temperature for consistent classification
            max_tokens=500
        )

        try:
            response = await self.llm_gateway.generate(
                messages=messages,
                model="openai/gpt-4o-mini",
                temperature=0.3,
                max_tokens=500
            )

            # Parse JSON response
            intent_data = self._parse_intent_response(response.content)

            # Validate with Pydantic
            return IntentResult(**intent_data)

        except Exception as e:
            # Return safe fallback on any error
            return self._fallback_intent(input_data.current_message, str(e))

    def _parse_intent_response(self, content: str) -> dict:
        """Parse and validate LLM response."""
        try:
            # Try to extract JSON from response
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

            data = json.loads(content)

            # Validate required fields
            if "intent_type" not in data:
                data["intent_type"] = IntentType.UNKNOWN.value
            if "query" not in data:
                data["query"] = ""
            if "confidence" not in data:
                data["confidence"] = 0.5
            if "requires_knowledge" not in data:
                data["requires_knowledge"] = True
            if "requires_conversation_context" not in data:
                data["requires_conversation_context"] = False
            if "topics" not in data:
                data["topics"] = []
            if "knowledge_bases" not in data:
                data["knowledge_bases"] = []
            data["selected_knowledge_bases"] = data.pop(
                "knowledge_bases",
                data.get("selected_knowledge_bases", [])
            )
            if "entities" not in data:
                data["entities"] = {}

            # Validate confidence range
            data["confidence"] = max(0.0, min(1.0, float(data["confidence"])))

            return data

        except json.JSONDecodeError as e:
            raise IntentAnalysisError(f"Failed to parse JSON from LLM response: {e}")
        except Exception as e:
            raise IntentAnalysisError(f"Failed to parse intent response: {e}")

    def _fallback_intent(self, query: str, error: str) -> IntentResult:
        """Return safe fallback intent on failure."""
        return IntentResult(
            intent_type=IntentType.UNKNOWN,
            query=query,
            topics=[],
            entities={},
            confidence=0.0,
            requires_knowledge=True,  # Conservative: assume knowledge needed
            requires_conversation_context=False,
            normalized_query=query,
            metadata={"fallback": True, "error": error}
        )
