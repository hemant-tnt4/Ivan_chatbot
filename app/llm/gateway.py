from typing import Optional, List

from app.llm.provider import LLMProvider
from app.llm.schemas import LLMRequest, LLMResponse
from app.llm.providers.openrouter import OpenRouterProvider
from app.context.schemas import LLMMessage
from app.core.config import settings
from app.core.logging import logger


class LLMGateway:
    """
    Gateway for LLM provider interaction.

    Responsibilities:
    - Provider selection
    - Request validation
    - Provider invocation
    - Response normalization
    - Error handling
    """

    def __init__(
        self,
        provider: Optional[LLMProvider] = None,
        default_model: Optional[str] = None,
        default_temperature: Optional[float] = None,
        default_max_tokens: Optional[int] = None
    ):
        self.provider = provider or OpenRouterProvider()
        self.default_model = default_model or settings.DEFAULT_LLM_MODEL
        self.default_temperature = default_temperature or 0.7
        self.default_max_tokens = default_max_tokens

    async def generate(
        self,
        messages: List[LLMMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        request_id: Optional[str] = None
    ) -> LLMResponse:
        """
        Generate LLM response through the configured provider.

        Args:
            messages: List of LLMMessage objects
            model: Model name (uses default if not specified)
            temperature: Temperature (uses default if not specified)
            max_tokens: Max output tokens
            top_p: Top-p sampling
            frequency_penalty: Frequency penalty
            presence_penalty: Presence penalty
            request_id: Optional correlation/request ID

        Returns:
            LLMResponse with generated content and metadata
        """
        # Build request with defaults
        request = LLMRequest(
            messages=messages,
            model=model or self.default_model,
            temperature=temperature if temperature is not None else self.default_temperature,
            max_tokens=max_tokens or self.default_max_tokens,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            request_id=request_id
        )

        logger.info(
            f"LLM request: model={request.model}, "
            f"messages={len(request.messages)}, "
            f"request_id={request.request_id}"
        )

        # Invoke provider
        response = await self.provider.generate(request)

        logger.info(
            f"LLM response: model={response.model}, "
            f"finish_reason={response.finish_reason}, "
            f"tokens={response.usage.total_tokens}, "
            f"request_id={response.request_id}"
        )

        return response
