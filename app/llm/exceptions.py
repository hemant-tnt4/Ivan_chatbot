from app.core.exceptions import AIEngineException


class LLMTimeoutError(AIEngineException):
    """Raised when LLM request times out."""
    pass


class LLMAuthenticationError(AIEngineException):
    """Raised when LLM provider authentication fails."""
    pass


class LLMRateLimitError(AIEngineException):
    """Raised when LLM provider rate limit is exceeded."""
    pass


class LLMProviderError(AIEngineException):
    """Raised when LLM provider returns an error."""
    pass


class LLMInvalidRequestError(AIEngineException):
    """Raised when LLM request is invalid."""
    pass


class LLMUnavailableError(AIEngineException):
    """Raised when LLM provider is unavailable."""
    pass
