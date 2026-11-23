"""Provider-independent LLM request and response schemas."""

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field

from app.context.schemas import LLMMessage, LLMToolCall


ToolChoice = Union[
    Literal["auto", "none", "required"],
    Dict[str, Any],
]


class LLMUsage(BaseModel):
    """Token usage and optional provider cost information."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: Optional[int] = Field(default=None, ge=0)

    reasoning_tokens: Optional[int] = Field(default=None, ge=0)
    visible_tokens: Optional[int] = Field(default=None, ge=0)
    cached_tokens: Optional[int] = Field(default=None, ge=0)

    cost_usd: Optional[float] = Field(default=None, ge=0)

    def model_post_init(self, __context: Any) -> None:
        """Derive totals when the provider does not return them."""

        if self.total_tokens is None:
            self.total_tokens = (
                self.prompt_tokens + self.completion_tokens
            )

        if (
            self.reasoning_tokens is not None
            and self.visible_tokens is None
        ):
            self.visible_tokens = max(
                0,
                self.completion_tokens - self.reasoning_tokens,
            )


class LLMRequest(BaseModel):
    """
    Provider-independent LLM request.

    Provider adapters are responsible for translating these fields into
    the provider-specific API payload.
    """

    messages: List[LLMMessage]
    model: str

    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    frequency_penalty: Optional[float] = Field(
        default=None,
        ge=-2.0,
        le=2.0,
    )
    presence_penalty: Optional[float] = Field(
        default=None,
        ge=-2.0,
        le=2.0,
    )
    seed: Optional[int] = None
    request_id: Optional[str] = None

    # OpenAI-compatible function-tool definitions.
    tools: List[Dict[str, Any]] = Field(default_factory=list)

    # "auto", "none", "required", or a provider-compatible forced-tool
    # object such as:
    # {
    #     "type": "function",
    #     "function": {"name": "save_details"},
    # }
    tool_choice: Optional[ToolChoice] = None

    # Phase 2 executes calls sequentially and rechecks persisted state
    # after every action. Parallel calls must therefore remain disabled.
    parallel_tool_calls: bool = False


class LLMResponse(BaseModel):
    """
    Provider-independent normalized LLM response.

    A valid tool-call response may have empty visible content, so
    `content` defaults to an empty string.
    """

    content: str = ""
    model: str

    finish_reason: Literal[
        "stop",
        "length",
        "tool_call",
        "content_filter",
        "unknown",
    ] = "unknown"

    tool_calls: List[LLMToolCall] = Field(default_factory=list)

    usage: LLMUsage = Field(default_factory=LLMUsage)
    provider_metadata: Dict[str, Any] = Field(default_factory=dict)

    cost_usd: Optional[float] = Field(default=None, ge=0)
    request_id: Optional[str] = None

    @property
    def has_tool_calls(self) -> bool:
        """Return whether the assistant requested at least one tool."""

        return bool(self.tool_calls)