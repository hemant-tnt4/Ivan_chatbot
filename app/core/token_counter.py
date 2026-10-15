from abc import ABC, abstractmethod
try:
    import tiktoken
except ImportError:
    tiktoken = None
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
        if tiktoken is None:
            return max(1, len(text) // 4)
        model = model_name or settings.DEFAULT_LLM_MODEL
        try:
            encoding = tiktoken.encoding_for_model(model)
        except (KeyError, Exception):
            # Fallback to cl100k_base encoding if specific model mapping isn't found
            try:
                encoding = tiktoken.get_encoding("cl100k_base")
            except Exception:
                return max(1, len(text) // 4)
        return len(encoding.encode(text))



class ApproximateTokenCounter(TokenCounter):
    """Fallback heuristic token counter (approx. 4 characters per token)."""

    def count_tokens(self, text: str, model_name: str | None = None) -> int:
        if not text:
            return 0
        import math
        return max(1, math.ceil(len(text) / 4))



def get_token_counter() -> TokenCounter:
    """Factory function returning the configured TokenCounter backend."""
    if settings.TOKENIZER_BACKEND == "tiktoken" and tiktoken is not None:
        return TiktokenCounter()
    return ApproximateTokenCounter()

