from typing import Any, Optional, List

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
        self.default_temperature = default_temperature if default_temperature is not None else settings.LLM_DEFAULT_TEMPERATURE
        self.default_max_tokens = default_max_tokens if default_max_tokens is not None else settings.LLM_DEFAULT_MAX_TOKENS

    async def generate(
        self,
        messages: List[LLMMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        request_id: Optional[str] = None,
        tools: Optional[List[dict]] = None,
        tool_choice: Optional[Any] = None,
        parallel_tool_calls: bool = False,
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
        effective_max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens
        req_kwargs: dict[str, Any] = {
            "messages": messages,
            "model": model or self.default_model,
            "temperature": temperature if temperature is not None else self.default_temperature,
            "max_tokens": effective_max_tokens,
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "seed": seed,
            "request_id": request_id,
        }
        if tools:
            req_kwargs["tools"] = tools
            req_kwargs["parallel_tool_calls"] = parallel_tool_calls
            if tool_choice is not None:
                req_kwargs["tool_choice"] = tool_choice
        request = LLMRequest(**req_kwargs)

        logger.info(
            f"LLM request: model={request.model}, "
            f"messages={len(request.messages)}, "
            f"max_tokens={request.max_tokens}, "
            f"request_id={request.request_id}"
        )

        # Invoke provider
        response = await self.provider.generate(request)

        usage_log = f"tokens={response.usage.total_tokens}"
        if response.usage.reasoning_tokens is not None:
            usage_log += (
                f" (prompt={response.usage.prompt_tokens}, "
                f"completion={response.usage.completion_tokens}, "
                f"reasoning={response.usage.reasoning_tokens}, "
                f"visible={response.usage.visible_tokens})"
            )
        else:
            usage_log += (
                f" (prompt={response.usage.prompt_tokens}, "
                f"completion={response.usage.completion_tokens})"
            )

        logger.info(
            f"LLM response: model={response.model}, "
            f"finish_reason={response.finish_reason}, "
            f"{usage_log}, "
            f"request_id={response.request_id}"
        )

        return response

    async def stream(
        self,
        messages: List[LLMMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        request_id: Optional[str] = None
    ):
        """
        Stream LLM response tokens through the configured provider.

        Args:
            messages: List of LLMMessage objects
            model: Model name (uses default if not specified)
            temperature: Temperature (uses default if not specified)
            max_tokens: Max output tokens
            top_p: Top-p sampling
            frequency_penalty: Frequency penalty
            presence_penalty: Presence penalty
            request_id: Optional correlation/request ID

        Yields:
            Token text chunks
        """
        effective_max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens
        request = LLMRequest(
            messages=messages,
            model=model or self.default_model,
            temperature=temperature if temperature is not None else self.default_temperature,
            max_tokens=effective_max_tokens,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            seed=seed,
            request_id=request_id
        )

        logger.info(
            f"LLM stream request: model={request.model}, "
            f"messages={len(request.messages)}, "
            f"max_tokens={request.max_tokens}, "
            f"request_id={request.request_id}"
        )

        if hasattr(self.provider, "stream"):
            async for token in self.provider.stream(request):
                yield token
        else:
            response = await self.provider.generate(request)
            yield response.content

