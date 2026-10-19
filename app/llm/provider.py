from abc import ABC, abstractmethod

from app.llm.schemas import LLMRequest, LLMResponse


class LLMProvider(ABC):
    """Abstract interface for LLM providers (provider-independent)."""

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Generate a response from the LLM provider.

        Args:
            request: Generic LLM request

        Returns:
            Generic LLM response

        Raises:
            LLMTimeoutError: Request timed out
            LLMAuthenticationError: Authentication failed
            LLMRateLimitError: Rate limit exceeded
            LLMProviderError: Provider error
            LLMInvalidRequestError: Invalid request
            LLMUnavailableError: Provider unavailable
        """
        pass

    async def stream(self, request: LLMRequest):
        """
        Stream response tokens from the LLM provider.

        Default fallback yields the complete content from generate().
        """
        response = await self.generate(request)
        yield response.content

