import asyncio
import json
import re
import httpx
from typing import Any, Dict, Optional

from app.context.schemas import LLMMessage, LLMToolCall
from app.llm.provider import LLMProvider
from app.llm.schemas import LLMRequest, LLMResponse, LLMUsage
from app.llm.exceptions import (
    LLMTimeoutError,
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMProviderError,
    LLMInvalidRequestError,
    LLMUnavailableError
)
from app.core.config import settings
from app.core.logging import logger
from app.llm.pricing import calculate_llm_cost
from app.services.availability import availability_manager


async def _safe_mark_unavailable(reason_code: str) -> None:
    """Safely record an OpenRouter failure without disrupting the caller."""
    try:
        await availability_manager.mark_unavailable(reason_code=reason_code)
    except Exception:
        logger.exception("Failed to update Ivan availability state; chat behavior preserved")


def _fire_mark_unavailable(reason_code: str) -> None:
    """Schedule an availability update from a synchronous context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            loop.create_task(availability_manager.mark_unavailable(reason_code=reason_code))
    except Exception:
        pass


def _classify_http_error_reason(status_code: int) -> str:
    """Map an HTTP status code to a sanitized availability reason code."""
    if status_code in (401, 403):
        return "openrouter_authentication_error"
    if status_code == 402:
        return "openrouter_billing_error"
    if status_code == 429:
        return "openrouter_rate_limit"
    if status_code >= 500:
        return "openrouter_server_error"
    return "openrouter_http_error"


class OpenRouterProvider(LLMProvider):
    """OpenRouter LLM provider adapter."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
        max_retries: int = 3
    ):
        self.api_key = api_key or settings.OPENROUTER_API_KEY.get_secret_value()
        self.base_url = (base_url or "https://openrouter.ai/api/v1").rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Generate response via OpenRouter API with retry logic.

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
        last_error = None

        for attempt in range(self.max_retries):
            try:
                return await self._attempt_request(request)
            except (LLMRateLimitError, LLMUnavailableError, LLMTimeoutError) as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    # Exponential backoff
                    delay = min(4 * (attempt + 1), 12)  # 4s, 8s, 12s
                    logger.warning(
                        f"OpenRouter request failed (attempt {attempt + 1}/{self.max_retries}), "
                        f"retrying in {delay}s: {e.message}"
                    )
                    await asyncio.sleep(delay)
                else:
                    raise
            except (LLMAuthenticationError, LLMInvalidRequestError):
                # Non-retryable errors
                raise

        # Should not reach here, but just in case
        if last_error:
            raise last_error
        raise LLMProviderError("Max retries exceeded without success")

    async def stream(self, request: LLMRequest):
        """
        Stream response tokens via OpenRouter API with SSE.

        Args:
            request: Generic LLM request

        Yields:
            Token text chunks dynamically as they arrive from OpenRouter.
        """
        payload = self._build_openrouter_payload(request)
        payload["stream"] = True

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://ai-engine.local",
            "X-Title": "AI Conversation Engine"
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload
                ) as response:
                    if response.status_code != 200:
                        error_body = await response.aread()
                        logger.error(
                            f"OpenRouter streaming request failed with status {response.status_code}"
                        )
                        await _safe_mark_unavailable("openrouter_stream_error")
                        fallback = await self.generate(request)
                        yield fallback.content
                        return

                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            choices = chunk.get("choices")
                            if choices and isinstance(choices, list):
                                delta = choices[0].get("delta", {})
                                content = delta.get("content")
                                if content:
                                    yield content
                        except Exception:
                            continue

            except Exception as e:
                logger.warning(
                    "OpenRouter streaming failed, falling back to non-streaming generate"
                )
                await _safe_mark_unavailable("openrouter_stream_error")
                fallback = await self.generate(request)
                yield fallback.content

    async def _attempt_request(self, request: LLMRequest) -> LLMResponse:
        """Single attempt to make the request."""
        # Build OpenRouter-specific payload
        payload = self._build_openrouter_payload(request)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://ai-engine.local",  # Required by OpenRouter
            "X-Title": "AI Conversation Engine"
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload
                )
                response.raise_for_status()
                data = response.json()
                return self._parse_openrouter_response(data, request.request_id, request.model)

            except httpx.TimeoutException:
                await _safe_mark_unavailable("openrouter_timeout")
                raise LLMTimeoutError(
                    "OpenRouter request timed out",
                    details={"timeout": self.timeout}
                )
            except httpx.HTTPStatusError as e:
                status_code = e.response.status_code
                if status_code in (401, 402, 403, 429) or status_code >= 500:
                    await _safe_mark_unavailable(_classify_http_error_reason(status_code))
                self._handle_http_error(e)
            except httpx.RequestError as e:
                await _safe_mark_unavailable(
                    "openrouter_network_error"
                )
                raise LLMUnavailableError(
                    f"OpenRouter connection error: {str(e)}",
                    details={"error_type": type(e).__name__},
                ) from e

            except LLMProviderError:
                await _safe_mark_unavailable(
                    "openrouter_invalid_response"
                )
                raise

            except Exception as e:
                await _safe_mark_unavailable(
                    "openrouter_invalid_response"
                )
                raise LLMProviderError(
                    f"Unexpected OpenRouter error: {str(e)}",
                    details={"error_type": type(e).__name__},
                ) from e
    def _serialize_message(
            self,
            message: LLMMessage,
        ) -> Dict[str, Any]:
            """
            Convert a provider-independent message to OpenRouter format.

            Supports:
            - ordinary system, user, and assistant messages
            - assistant tool-call messages
            - tool-result messages
            """

            serialized: Dict[str, Any] = {
                "role": message.role.value,
            }

            if message.role.value == "assistant" and message.tool_calls:
                serialized["content"] = message.content

                serialized["tool_calls"] = [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.name,
                            "arguments": json.dumps(
                                tool_call.arguments,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                        },
                    }
                    for tool_call in message.tool_calls
                ]

                return serialized

            if message.role.value == "tool":
                if not message.tool_call_id:
                    raise LLMInvalidRequestError(
                        "Tool-result message is missing tool_call_id"
                    )

                serialized["tool_call_id"] = message.tool_call_id
                serialized["content"] = message.content or ""

                if message.name:
                    serialized["name"] = message.name

                return serialized

            serialized["content"] = message.content or ""

            if message.name:
                serialized["name"] = message.name

            return serialized

    def _build_openrouter_payload(
        self,
        request: LLMRequest,
    ) -> Dict[str, Any]:
        """Convert a provider-independent request to OpenRouter format."""

        payload: Dict[str, Any] = {
            "model": request.model,
            "messages": [
                self._serialize_message(message)
                for message in request.messages
            ],
            "temperature": request.temperature,
        }

        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        if request.top_p is not None:
            payload["top_p"] = request.top_p

        if request.frequency_penalty is not None:
            payload["frequency_penalty"] = request.frequency_penalty

        if request.presence_penalty is not None:
            payload["presence_penalty"] = request.presence_penalty

        if request.seed is not None:
            payload["seed"] = request.seed

        if request.tools:
            payload["tools"] = request.tools
            payload["parallel_tool_calls"] = (
                request.parallel_tool_calls
            )

            if request.tool_choice is not None:
                payload["tool_choice"] = request.tool_choice

        return payload
    
    def _parse_tool_calls(
        self,
        message: Dict[str, Any],
    ) -> list[LLMToolCall]:
        """
        Parse OpenRouter function tool calls.

        Malformed calls fail closed and are never passed to the booking
        executor.
        """

        raw_tool_calls = message.get("tool_calls")

        if raw_tool_calls is None:
            return []

        if not isinstance(raw_tool_calls, list):
            raise LLMProviderError(
                "OpenRouter response contained invalid tool_calls"
            )

        parsed_tool_calls: list[LLMToolCall] = []

        for raw_tool_call in raw_tool_calls:
            if not isinstance(raw_tool_call, dict):
                raise LLMProviderError(
                    "OpenRouter response contained an invalid tool call"
                )

            tool_call_id = raw_tool_call.get("id")
            tool_type = raw_tool_call.get("type", "function")
            function = raw_tool_call.get("function")

            if (
                not isinstance(tool_call_id, str)
                or not tool_call_id.strip()
            ):
                raise LLMProviderError(
                    "OpenRouter tool call is missing an id"
                )

            if tool_type != "function":
                raise LLMProviderError(
                    "OpenRouter returned an unsupported tool-call type"
                )

            if not isinstance(function, dict):
                raise LLMProviderError(
                    "OpenRouter tool call is missing function data"
                )

            tool_name = function.get("name")
            raw_arguments = function.get("arguments")

            if not isinstance(tool_name, str) or not tool_name.strip():
                raise LLMProviderError(
                    "OpenRouter tool call is missing a function name"
                )

            if raw_arguments is None or (isinstance(raw_arguments, str) and not raw_arguments.strip()):
                arguments = {}
            elif isinstance(raw_arguments, str):
                try:
                    arguments = json.loads(raw_arguments)
                except json.JSONDecodeError as exc:
                    raise LLMProviderError(
                        (
                            "OpenRouter tool call contained invalid "
                            "JSON arguments"
                        ),
                        details={
                            "tool_name": tool_name,
                            "error_type": type(exc).__name__,
                        },
                    ) from exc

            elif isinstance(raw_arguments, dict):
                arguments = raw_arguments

            else:
                raise LLMProviderError(
                    (
                        "OpenRouter tool-call arguments had an "
                        "invalid type"
                    ),
                    details={"tool_name": tool_name},
                )

            if not isinstance(arguments, dict):
                raise LLMProviderError(
                    "OpenRouter tool-call arguments must be an object",
                    details={"tool_name": tool_name},
                )

            parsed_tool_calls.append(
                LLMToolCall(
                    id=tool_call_id.strip(),
                    name=tool_name.strip(),
                    arguments=arguments,
                )
            )

        return parsed_tool_calls

    def _parse_openrouter_response(self, data: dict, request_id: Optional[str] = None, model: Optional[str] = None) -> LLMResponse:
        """Parse OpenRouter response to generic format."""
        try:
            choices = data.get("choices")
            if not choices or not isinstance(choices, list):
                raise LLMProviderError("OpenRouter response contained no choices")

            choice = choices[0]
            message = choice.get("message")
            if not message or not isinstance(message, dict):
                raise LLMProviderError("OpenRouter response contained no valid message")

            # Extract user-facing content only. Never fall back to reasoning fields.
            raw_content = message.get("content")
            if isinstance(raw_content, list):
                text_parts = []
                for part in raw_content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                    elif isinstance(part, str):
                        text_parts.append(part)
                content = "".join(text_parts)
            elif isinstance(raw_content, str):
                content = raw_content
            else:
                content = ""

            # Strip any embedded thinking tags (e.g. <think>...</think>, <thought>...</thought>)
            if content:
                content = re.sub(r"<(?:think|thought)>[\s\S]*?</(?:think|thought)>", "", content)
                content = re.sub(r"```(?:thought|thinking)[\s\S]*?```", "", content)

            content = content.strip()
            finish_reason = choice.get("finish_reason", "unknown")

            tool_calls = self._parse_tool_calls(message)

            # Empty visible content is valid when the response contains valid,
            # structured tool calls.
            if not content and not tool_calls:
                has_reasoning = bool(
                    message.get("reasoning")
                    or message.get("reasoning_content")
                )

                _fire_mark_unavailable("openrouter_invalid_response")

                raise LLMProviderError(
                    (
                        "OpenRouter response contained no visible content "
                        "or tool calls"
                    ),
                    details={
                        "finish_reason": finish_reason,
                        "has_reasoning": has_reasoning,
                    },
                )

            # Normalize finish reason
            finish_reason_map = {
                "stop": "stop",
                "length": "length",
                "tool_calls": "tool_call",
                "content_filter": "content_filter"
            }
            normalized_finish = finish_reason_map.get(finish_reason, "unknown")

            # Parse usage safely
            usage_data = data.get("usage", {}) if isinstance(data.get("usage"), dict) else {}
            try:
                prompt_tokens = int(usage_data.get("prompt_tokens") or 0)
            except (ValueError, TypeError):
                prompt_tokens = 0

            try:
                completion_tokens = int(usage_data.get("completion_tokens") or 0)
            except (ValueError, TypeError):
                completion_tokens = 0

            total_tokens = None
            if usage_data.get("total_tokens") is not None:
                try:
                    total_tokens = int(usage_data["total_tokens"])
                except (ValueError, TypeError):
                    total_tokens = None

            # Parse optional reasoning-tokens accounting when returned by provider
            reasoning_tokens = None
            details = usage_data.get("completion_tokens_details")
            if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
                try:
                    reasoning_tokens = int(details["reasoning_tokens"])
                except (ValueError, TypeError):
                    reasoning_tokens = None
            elif usage_data.get("reasoning_tokens") is not None:
                try:
                    reasoning_tokens = int(usage_data["reasoning_tokens"])
                except (ValueError, TypeError):
                    reasoning_tokens = None

            # Parse optional cached tokens reported by OpenRouter / OpenAI
            cached_tokens = None
            prompt_details = usage_data.get("prompt_tokens_details")
            if isinstance(prompt_details, dict) and prompt_details.get("cached_tokens") is not None:
                try:
                    cached_tokens = int(prompt_details["cached_tokens"])
                except (ValueError, TypeError):
                    cached_tokens = None
            elif usage_data.get("cached_tokens") is not None:
                try:
                    cached_tokens = int(usage_data["cached_tokens"])
                except (ValueError, TypeError):
                    cached_tokens = None

            resolved_model = data.get("model", model or "unknown")
            cost_usd = calculate_llm_cost(
                model=resolved_model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                reasoning_tokens=reasoning_tokens
            )

            usage = LLMUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                reasoning_tokens=reasoning_tokens,
                cached_tokens=cached_tokens,
                cost_usd=cost_usd
            )

            # Extract provider metadata
            provider_metadata = {
                "provider": data.get("model", model or "unknown"),
                "id": data.get("id"),
                "created": data.get("created"),
                "object": data.get("object")
            }
            if message.get("reasoning") or message.get("reasoning_content"):
                provider_metadata["has_internal_reasoning"] = True

            return LLMResponse(
                content=content,
                model=data.get("model", model or "unknown"),
                finish_reason=normalized_finish,
                tool_calls=tool_calls,
                usage=usage,
                provider_metadata=provider_metadata,
                request_id=request_id,
            )

        except LLMProviderError:
            raise
        except (KeyError, IndexError, TypeError) as e:
            raise LLMProviderError(
                f"Failed to parse OpenRouter response: {str(e)}",
                details={"response_data": str(data)[:500]}  # Truncate for safety
            )

    def _handle_http_error(self, error: httpx.HTTPStatusError):
        """Classify HTTP errors into appropriate exceptions."""
        status_code = error.response.status_code

        if status_code >= 400:
            err_msg = None
            try:
                err_payload = error.response.json()
                if isinstance(err_payload, dict):
                    err_obj = err_payload.get("error")
                    err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
            except Exception:
                err_msg = error.response.text[:300]
            logger.error("OpenRouter HTTP %s: %s", status_code, (err_msg or "")[:300])

        if status_code == 401:
            raise LLMAuthenticationError(
                "OpenRouter authentication failed",
                details={"status_code": status_code}
            )
        elif status_code == 403:
            raise LLMAuthenticationError(
                "OpenRouter authorization failed",
                details={"status_code": status_code}
            )
        elif status_code == 404:
            raise LLMInvalidRequestError(
                "OpenRouter resource not found (invalid model or endpoint)",
                details={"status_code": status_code}
            )
        elif status_code == 429:
            raise LLMRateLimitError(
                "OpenRouter rate limit exceeded",
                details={"status_code": status_code}
            )
        elif status_code >= 500:
            raise LLMUnavailableError(
                f"OpenRouter server error: {status_code}",
                details={"status_code": status_code}
            )
        elif status_code >= 400:
            raise LLMInvalidRequestError(
                f"OpenRouter client error: {status_code}",
                details={"status_code": status_code}
            )
        else:
            raise LLMProviderError(
                f"Unexpected OpenRouter HTTP error: {status_code}",
                details={"status_code": status_code}
            )
