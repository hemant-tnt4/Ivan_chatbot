class AssessmentError(Exception):
    """Base class for Assessment API exceptions."""
    def __init__(self, message: str, details: dict = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class AssessmentTimeoutError(AssessmentError):
    """Raised when request times out."""
    pass


class AssessmentAuthenticationError(AssessmentError):
    """Raised when authentication fails."""
    pass


class AssessmentNotFoundError(AssessmentError):
    """Raised when report is not found."""
    pass


class AssessmentUnavailableError(AssessmentError):
    """Raised when the assessment service is unavailable."""
    pass


class AssessmentInvalidRequestError(AssessmentError):
    """Raised when request is invalid."""
    pass
