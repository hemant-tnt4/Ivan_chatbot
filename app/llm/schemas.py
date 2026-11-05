from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field

from app.context.schemas import LLMMessage


class LLMUsage(BaseModel):
    """Token usage information from LLM provider."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    visible_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    cost_usd: Optional[float] = None

    def model_post_init(self, __context: Any) -> None:
        if self.total_tokens is None:
            self.total_tokens = self.prompt_tokens + self.completion_tokens
        if self.reasoning_tokens is not None and self.visible_tokens is None:
            self.visible_tokens = max(0, self.completion_tokens - self.reasoning_tokens)



class LLMRequest(BaseModel):
    """Generic LLM request (provider-independent)."""
    messages: List[LLMMessage]
    model: str
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    frequency_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    seed: Optional[int] = Field(default=None)
    request_id: Optional[str] = None


class LLMResponse(BaseModel):
    """Generic LLM response (provider-independent)."""
    content: str
    model: str
    finish_reason: Literal["stop", "length", "tool_call", "content_filter", "unknown"] = "unknown"
    usage: LLMUsage = Field(default_factory=LLMUsage)
    provider_metadata: Dict[str, Any] = Field(default_factory=dict)
    cost_usd: Optional[float] = None
    request_id: Optional[str] = None
