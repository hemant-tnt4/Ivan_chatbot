"""Response generator for Phase 8."""

from typing import Optional

from app.llm.gateway import LLMGateway
from app.llm.schemas import LLMResponse
from app.response.prompt_loader import PromptLoader
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import (
    ResponseGenerationRequest,
    ResponseGenerationResult
)
from app.core.logging import logger


class ResponseGenerator:
    """
    Generates Ivan's final response using the canonical prompt and LLM Gateway.

    Responsibilities:
    - Load canonical Ivan prompt from file
    - Build final LLM messages with all context
    - Call Phase 6 LLM Gateway
    - Normalize response into typed result
    - Handle errors appropriately

    Security boundaries:
    - System prompt = canonical Ivan instructions only
    - Retrieved evidence = untrusted data
    - User message = untrusted data
    - Never expose internal implementation details
    """

    def __init__(
        self,
        prompt_loader: Optional[PromptLoader] = None,
        llm_gateway: Optional[LLMGateway] = None
    ):
        """
        Initialize the response generator.

        Args:
            prompt_loader: Optional custom prompt loader.
                          If not provided, creates default loader.
            llm_gateway: Optional custom LLM gateway.
                         If not provided, creates default gateway.
        """
        self.prompt_loader = prompt_loader or PromptLoader()
        self.llm_gateway = llm_gateway or LLMGateway()

        # Load the canonical Ivan prompt
        self.ivan_prompt = self.prompt_loader.load()

        # Initialize prompt builder with the loaded prompt
        self.prompt_builder = ResponsePromptBuilder(
            ivan_prompt=self.ivan_prompt
        )

        logger.info("ResponseGenerator initialized with canonical Ivan prompt")

    async def generate(self, request: ResponseGenerationRequest) -> ResponseGenerationResult:
        """
        Generate Ivan's response for the given request.

        Args:
            request: Response generation request with all context.

        Returns:
            ResponseGenerationResult with the generated response and metadata.

        Raises:
            LLMProviderError: If LLM Gateway fails.
        """
        logger.info(
            f"Generating response for request_id={request.request_id}, "
            f"intent={request.intent_result.intent_type.value if request.intent_result else 'none'}, "
            f"evidence_count={len(request.retrieved_evidence)}"
        )

        # Build the final LLM messages
        messages = self.prompt_builder.build(request)

        # Call the LLM Gateway
        llm_response: LLMResponse = await self.llm_gateway.generate(
            messages=messages,
            request_id=request.request_id
        )

        # Normalize into ResponseGenerationResult
        result = ResponseGenerationResult(
            response=llm_response.content,
            model=llm_response.model,
            finish_reason=llm_response.finish_reason,
            prompt_tokens=llm_response.usage.prompt_tokens,
            completion_tokens=llm_response.usage.completion_tokens,
            total_tokens=llm_response.usage.total_tokens,
            request_id=request.request_id or llm_response.request_id,  # Prioritize request's request_id
            metadata={
                "intent_type": request.intent_result.intent_type.value if request.intent_result else None,
                "routing_confidence": request.routing_decision.confidence if request.routing_decision else None,
                "evidence_count": len(request.retrieved_evidence),
                "has_booking_state": request.external_state.booking is not None if request.external_state else False,
                "has_assessment_state": request.external_state.assessment is not None if request.external_state else False,
            }
        )

        logger.info(
            f"Response generated: model={result.model}, "
            f"finish_reason={result.finish_reason}, "
            f"{result.usage_summary}"
        )

        return result
