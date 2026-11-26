"""Response generator for Phase 8."""

import inspect
import json

from typing import Optional
from app.context.schemas import LLMMessage, MessageRole
from app.llm.gateway import LLMGateway
from app.llm.schemas import LLMResponse
from app.response.prompt_loader import PromptLoader
from app.response.prompt_builder import ResponsePromptBuilder
from app.intelligence.schemas import IntentType
from app.response.schemas import (
    ResponseGenerationRequest,
    ResponseGenerationResult
)
from app.core.logging import logger


class ResponseGenerator:
    """
    Generates Ivan's final response using the canonical prompt and LLM Gateway.

    Responsibilities:
    - Load canonical Ivan prompt from file
    - Build final LLM messages with all context
    - Call Phase 6 LLM Gateway
    - Normalize response into typed result
    - Handle errors appropriately

    Security boundaries:
    - System prompt = canonical Ivan instructions only
    - Retrieved evidence = untrusted data
    - User message = untrusted data
    - Never expose internal implementation details
    """

    def __init__(
        self,
        prompt_loader: Optional[PromptLoader] = None,
        llm_gateway: Optional[LLMGateway] = None,
        default_max_tokens: Optional[int] = None
    ):
        """
        Initialize the response generator.

        Args:
            prompt_loader: Optional custom prompt loader.
                          If not provided, creates default loader.
            llm_gateway: Optional custom LLM gateway.
                         If not provided, creates default gateway.
            default_max_tokens: Optional default token limit override.
        """
        self.prompt_loader = prompt_loader or PromptLoader()
        self.llm_gateway = llm_gateway or LLMGateway(default_max_tokens=default_max_tokens)

        # Load the canonical Ivan prompt
        self.ivan_prompt = self.prompt_loader.load()

        # Initialize prompt builder with the loaded prompt
        self.prompt_builder = ResponsePromptBuilder(
            ivan_prompt=self.ivan_prompt
        )

        logger.info("ResponseGenerator initialized with canonical Ivan prompt")

    def _resolve_generation_parameters(self, request: ResponseGenerationRequest) -> tuple[float, Optional[int]]:
        """
        Determines temperature and seed based on query characteristics.
        For factual/persona/company/framework/credibility/metrics queries, uses low temperature (0.1)
        and deterministic seed (42) to guarantee consistent responses across conversations.
        """
        if isinstance(request.metadata, dict) and request.metadata.get("booking_action_mode"):
            return 0.0, 42

        if request.temperature is not None:
            return request.temperature, (request.seed if request.seed is not None else 42)

        if isinstance(request.metadata, dict) and "temperature" in request.metadata:
            try:
                temp = float(request.metadata["temperature"])
                seed = int(request.metadata.get("seed", 42)) if request.metadata.get("seed") is not None else 42
                return temp, seed
            except (ValueError, TypeError):
                pass

        q_lower = (request.current_user_message or "").lower()
        intent_type = getattr(request.intent_result, "intent_type", None)

        has_credibility_meta = bool(
            request.intent_result
            and getattr(request.intent_result, "metadata", None)
            and request.intent_result.metadata.get("credibility_inquiry")
        )
        is_factual = (
            intent_type in (
                IntentType.PERSONA,
                IntentType.COMPANY,
                IntentType.FRAMEWORK,
                IntentType.ASSESSMENT_BENCHMARK,
                IntentType.ASSESSMENT_METHODOLOGY,
            )
            or has_credibility_meta
            or any(kw in q_lower for kw in [
                "background", "who is nav", "who are you", "what is tnt4",
                "what is the maturity code", "maturity code", "tnt4",
                "what makes nav credible", "testimonials", "endorsements",
                "what does nav say about ai transformation", "ai transformation",
                "ai yield crisis", "assessment metrics", "explain assessment metrics",
                "veto readiness", "veto protocol", "smaf", "philosophy", "methodology",
                "methodologies", "pilot purgatory", "transformation theater",
                "false precision", "false progress", "capital evaporation",
                "personally experienced", "nav's approach", "documented knowledge"
            ])
        )
        target_temp = 0.1 if is_factual else 0.7
        target_seed = request.seed if request.seed is not None else 42
        return target_temp, target_seed

    async def generate(self, request: ResponseGenerationRequest) -> ResponseGenerationResult:
        """
        Generate Ivan's response for the given request.

        Args:
            request: Response generation request with all context.

        Returns:
            ResponseGenerationResult with the generated response and metadata.

        Raises:
            LLMProviderError: If LLM Gateway fails.
        """
        logger.info(
            f"Generating response for request_id={request.request_id}, "
            f"intent={request.intent_result.intent_type.value if request.intent_result else 'none'}, "
            f"evidence_count={len(request.retrieved_evidence)}"
        )

        # Build the final LLM messages
        messages = self.prompt_builder.build(request)

        # Resolve max_tokens from request or gateway defaults
        req_max_tokens = request.max_tokens if getattr(request, "max_tokens", None) is not None else (
            request.metadata.get("max_tokens") if isinstance(request.metadata, dict) else None
        )

        # Resolve deterministic temperature and seed for consistency
        eff_temperature, eff_seed = self._resolve_generation_parameters(request)

        # Call the LLM Gateway with signature-safe parameter passing
        gen_kwargs = {
            "messages": messages,
            "max_tokens": req_max_tokens,
            "request_id": request.request_id,
        }
        try:
            sig = inspect.signature(self.llm_gateway.generate)
            if "temperature" in sig.parameters:
                gen_kwargs["temperature"] = eff_temperature
            if "seed" in sig.parameters:
                gen_kwargs["seed"] = eff_seed
        except Exception:
            gen_kwargs["temperature"] = eff_temperature
            gen_kwargs["seed"] = eff_seed

        tool_results_log: list[dict] = []
        active_messages = list(messages)
        is_booking_action_mode = bool(
            isinstance(request.metadata, dict) and request.metadata.get("booking_action_mode")
        )
        if request.tools:
            gen_kwargs["tools"] = request.tools
            gen_kwargs["tool_choice"] = "required" if is_booking_action_mode else "auto"
            gen_kwargs["parallel_tool_calls"] = False

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        total_cost = 0.0

        for _round in range(4):
            gen_kwargs["messages"] = active_messages
            try:
                llm_response: LLMResponse = await self.llm_gateway.generate(**gen_kwargs)
            except Exception as exc:
                if _round == 0 and gen_kwargs.get("tool_choice") == "required":
                    logger.warning(
                        "Provider rejected tool_choice='required' in booking_action_mode; retrying with 'auto': %s",
                        exc,
                    )
                    gen_kwargs["tool_choice"] = "auto"
                    llm_response = await self.llm_gateway.generate(**gen_kwargs)
                else:
                    raise

            total_prompt_tokens += llm_response.usage.prompt_tokens or 0
            total_completion_tokens += llm_response.usage.completion_tokens or 0
            total_tokens += llm_response.usage.total_tokens or 0
            total_cost += float(llm_response.usage.cost_usd or 0.0)

            if not llm_response.tool_calls or request.tool_executor is None:
                break

            active_messages.append(
                LLMMessage(
                    role=MessageRole.ASSISTANT,
                    content=llm_response.content or None,
                    tool_calls=llm_response.tool_calls,
                )
            )
            stop_after_tool = False
            for tc in llm_response.tool_calls:
                tool_res = await request.tool_executor.execute(tc.name, tc.arguments)
                dumped = tool_res.model_dump(mode="json")
                tool_results_log.append({"tool": tc.name, **dumped})
                active_messages.append(
                    LLMMessage(
                        role=MessageRole.TOOL,
                        tool_call_id=tc.id,
                        name=tc.name,
                        content=json.dumps(dumped, ensure_ascii=False),
                    )
                )
                if (
                    (dumped.get("ok") and dumped.get("state") == "SLOTS_SHOWN" and (dumped.get("data") or {}).get("slots"))
                    or (dumped.get("ok") and dumped.get("state") == "EMAIL_VERIFICATION_PENDING" and (dumped.get("data") or {}).get("otp_sent"))
                    or (dumped.get("ok") and dumped.get("state") == "CANCELLED" and tc.name in ("cancel", "decline_offer"))
                ):
                    stop_after_tool = True
            if stop_after_tool:
                break
            # Refresh state-gated tools after state transitions (e.g. start_booking -> save_details)
            if hasattr(request.tool_executor, "get_allowed_tool_schemas"):
                next_tools = await request.tool_executor.get_allowed_tool_schemas()
                if next_tools:
                    gen_kwargs["tools"] = next_tools
                    gen_kwargs["tool_choice"] = "auto"
                else:
                    gen_kwargs.pop("tools", None)
                    gen_kwargs.pop("tool_choice", None)
        else:
            # Final text-only turn if max tool rounds hit
            gen_kwargs.pop("tools", None)
            gen_kwargs.pop("tool_choice", None)
            gen_kwargs["messages"] = active_messages
            llm_response = await self.llm_gateway.generate(**gen_kwargs)
            total_prompt_tokens += llm_response.usage.prompt_tokens or 0
            total_completion_tokens += llm_response.usage.completion_tokens or 0
            total_tokens += llm_response.usage.total_tokens or 0
            total_cost += float(llm_response.usage.cost_usd or 0.0)
        if llm_response.finish_reason == "length":
            logger.warning(
                f"Response generation reached token limit for request_id={request.request_id}: "
                f"tokens={llm_response.usage.total_tokens}, model={llm_response.model}"
            )

        # Normalize into ResponseGenerationResult
        result = ResponseGenerationResult(
            response=llm_response.content or "",
            model=llm_response.model,
            finish_reason=llm_response.finish_reason,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            total_tokens=total_tokens,
            reasoning_tokens=llm_response.usage.reasoning_tokens,
            visible_tokens=llm_response.usage.visible_tokens,
            cached_tokens=llm_response.usage.cached_tokens,
            cost_usd=round(total_cost, 6) if total_cost else llm_response.usage.cost_usd,
            request_id=request.request_id or llm_response.request_id,
            tool_results=tool_results_log,
            metadata={
                "intent_type": request.intent_result.intent_type.value if request.intent_result else None,
                "routing_confidence": (
                    request.routing_decision.get("confidence")
                    if isinstance(request.routing_decision, dict)
                    else getattr(request.routing_decision, "confidence", None)
                ),
                "evidence_count": len(request.retrieved_evidence),
                "has_booking_state": request.external_state.booking is not None if request.external_state else False,
                "has_assessment_state": request.external_state.assessment is not None if request.external_state else False,
                "is_truncated": (llm_response.finish_reason == "length"),
                "tool_calls_executed": len(tool_results_log),
            }
        )

        logger.info(
            f"Response generated: model={result.model}, "
            f"finish_reason={result.finish_reason}, "
            f"{result.usage_summary}"
        )

        return result

    async def stream(self, request: ResponseGenerationRequest):
        """
        Stream Ivan's response for the given request.

        Args:
            request: Response generation request with all context.

        Yields:
            Tokens as they are generated by the LLM.
        """
        logger.info(
            f"Streaming response for request_id={request.request_id}, "
            f"intent={request.intent_result.intent_type.value if request.intent_result else 'none'}, "
            f"evidence_count={len(request.retrieved_evidence)}"
        )

        # Build the final LLM messages
        messages = self.prompt_builder.build(request)

        # Resolve max_tokens from request or gateway defaults
        req_max_tokens = request.max_tokens if getattr(request, "max_tokens", None) is not None else (
            request.metadata.get("max_tokens") if isinstance(request.metadata, dict) else None
        )

        eff_temperature, eff_seed = self._resolve_generation_parameters(request)
        stream_kwargs = {
            "messages": messages,
            "max_tokens": req_max_tokens,
            "request_id": request.request_id,
        }
        try:
            sig = inspect.signature(self.llm_gateway.stream)
            if "temperature" in sig.parameters:
                stream_kwargs["temperature"] = eff_temperature
            if "seed" in sig.parameters:
                stream_kwargs["seed"] = eff_seed
        except Exception:
            stream_kwargs["temperature"] = eff_temperature
            stream_kwargs["seed"] = eff_seed

        async for token in self.llm_gateway.stream(**stream_kwargs):
            yield token

