class AIEngineException(Exception):
    """Base exception class for AI Engine domain errors."""
    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class DatabaseException(AIEngineException):
    """Raised when a database query or connection fails."""
    pass


class LLMGatewayException(AIEngineException):
    """Raised when an external LLM call fails or times out."""
    pass


class RetrievalException(AIEngineException):
    """Raised when vector or metadata search encounters errors."""
    pass


class ValidationException(AIEngineException):
    """Raised when output guardrails or safety validation fails."""
    pass
