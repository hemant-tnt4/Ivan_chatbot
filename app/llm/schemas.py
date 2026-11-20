from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field
from app.context.schemas import LLMMessage, LLMToolCall
class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    visible_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    def model_post_init(self, __context: Any) -> None:
        if self.total_tokens is None: self.total_tokens = self.prompt_tokens + self.completion_tokens
        if self.reasoning_tokens is not None and self.visible_tokens is None: self.visible_tokens = max(0, self.completion_tokens - self.reasoning_tokens)
class LLMRequest(BaseModel):
    messages: List[LLMMessage]
    model: str
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)
    frequency_penalty: Optional[float] = Field(default=None, ge=-2, le=2)
    presence_penalty: Optional[float] = Field(default=None, ge=-2, le=2)
    seed: Optional[int] = None
    request_id: Optional[str] = None
    tools: List[Dict[str, Any]] = Field(default_factory=list)
    tool_choice: Optional[Any] = None
    parallel_tool_calls: bool = False
class LLMResponse(BaseModel):
    content: str = ""
    model: str
    finish_reason: Literal["stop", "length", "tool_call", "content_filter", "unknown"] = "unknown"
    tool_calls: List[LLMToolCall] = Field(default_factory=list)
    usage: LLMUsage = Field(default_factory=LLMUsage)
    provider_metadata: Dict[str, Any] = Field(default_factory=dict)
    cost_usd: Optional[float] = None
    request_id: Optional[str] = None
