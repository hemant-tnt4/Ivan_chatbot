from abc import ABC, abstractmethod
import tiktoken
from app.core.config import settings
from app.core.logging import logger


class TokenCounter(ABC):
    """Abstract interface for model token counting."""
    
    @abstractmethod
    def count_tokens(self, text: str, model_name: str | None = None) -> int:
        """Counts tokens for a given string input."""
        pass


class TiktokenCounter(TokenCounter):
    """Tiktoken implementation for OpenAI compatible tokenizers."""

    def count_tokens(self, text: str, model_name: str | None = None) -> int:
        if not text:
            return 0
        model = model_name or settings.DEFAULT_LLM_MODEL
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            # Fallback to cl100k_base encoding if specific model mapping isn't found
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))


class ApproximateTokenCounter(TokenCounter):
    """Fallback heuristic token counter (approx. 4 characters per token)."""

    def count_tokens(self, text: str, model_name: str | None = None) -> int:
        if not text:
            return 0
        return max(1, len(text) // 4)


def get_token_counter() -> TokenCounter:
    """Factory function returning the configured TokenCounter backend."""
    if settings.TOKENIZER_BACKEND == "tiktoken":
        return TiktokenCounter()
    return ApproximateTokenCounter()
