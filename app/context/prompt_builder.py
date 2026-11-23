from typing import List, Optional

from app.context.schemas import (
    AssembledContext,
    LLMMessage,
    PromptResult,
    AssemblyMetadata
)
from app.conversation.schemas import MessageRole
from app.core.token_counter import TokenCounter, get_token_counter
from app.core.logging import logger


class PromptBuilder:
    """
    Builds LLM-ready message sequences from assembled context.

    Separation of concerns:
    - ContextAssembler: Decides WHAT context is available
    - PromptBuilder: Decides HOW to represent that context for the model
    """

    def __init__(self, token_counter: Optional[TokenCounter] = None):
        self.token_counter = token_counter or get_token_counter()

    def build(self, assembled_context: AssembledContext) -> PromptResult:
        """
        Builds LLM message sequence from assembled context.

        Message structure:
        - SYSTEM: system instructions + evidence use instructions
        - USER: conversation context + evidence + current user message

        Returns:
            PromptResult with messages and metadata
        """
        messages: List[LLMMessage] = []

        # 1. Build system message
        system_content = self._build_system_content(assembled_context)
        if system_content:
            messages.append(LLMMessage(
                role=MessageRole.SYSTEM,
                content=system_content
            ))

        # 2. Build user message with context
        user_content = self._build_user_content(assembled_context)
        if user_content:
            messages.append(LLMMessage(
                role=MessageRole.USER,
                content=user_content
            ))

        # 3. Calculate total tokens
        total_tokens = sum(
            self.token_counter.count_tokens(msg.content)
            for msg in messages
        )

        return PromptResult(
            messages=messages,
            total_tokens=total_tokens,
            metadata=assembled_context.metadata
        )

    def _build_system_content(self, context: AssembledContext) -> Optional[str]:
        """Builds system message content from system context."""
        if not context.has_system():
            return None

        parts = []

        if context.system_context.global_instructions:
            parts.append(f"GLOBAL INSTRUCTIONS:\n{context.system_context.global_instructions}")

        if context.system_context.persona_instructions:
            parts.append(f"PERSONA INSTRUCTIONS:\n{context.system_context.persona_instructions}")

        if context.system_context.runtime_instructions:
            parts.append(f"RUNTIME INSTRUCTIONS:\n{context.system_context.runtime_instructions}")

        if context.system_context.guardrails:
            parts.append(f"GUARDRAILS:\n{context.system_context.guardrails}")

        if context.system_context.evidence_use_instructions:
            parts.append(f"EVIDENCE USE:\n{context.system_context.evidence_use_instructions}")

        return "\n\n".join(parts)

    def _build_user_content(self, context: AssembledContext) -> Optional[str]:
        """Builds user message content from conversation, evidence, and current message."""
        parts = []

        # Add conversation summary if present
        if context.conversation_context and context.conversation_context.summary:
            summary = context.conversation_context.summary
            if summary.summary_text:
                parts.append(f"CONVERSATION SUMMARY:\n{summary.summary_text}")

        # Add recent conversation messages
        if context.conversation_context and context.conversation_context.recent_messages:
            parts.append("CONVERSATION HISTORY:")
            for msg in context.conversation_context.recent_messages:
                role_label = msg.role.value.upper()
                parts.append(f"{role_label}: {msg.content}")

        # Add retrieved evidence (clearly marked as evidence, not instructions)
        if context.retrieved_evidence:
            parts.append("\nRETRIEVED KNOWLEDGE:")
            for i, ev in enumerate(context.retrieved_evidence, 1):
                parts.append(f"[Evidence {i}]")
                parts.append(f"Source: {ev.document_name}")
                if ev.section:
                    parts.append(f"Section: {ev.section}")
                if ev.heading_path:
                    parts.append(f"Path: {ev.heading_path}")
                parts.append(f"Content: {ev.content}")
                parts.append("")  # Spacing

        # Add current user message
        if context.current_user_message:
            parts.append(f"\nCURRENT USER MESSAGE:\n{context.current_user_message}")

        return "\n".join(parts) if parts else None

    def build_simple_user_message(self, user_message: str) -> PromptResult:
        """
        Builds a simple user-only message (for cases with no context).

        Useful for:
        - Empty context scenarios
        - Testing
        - Simple query-only modes
        """
        message = LLMMessage(
            role=MessageRole.USER,
            content=user_message
        )

        total_tokens = self.token_counter.count_tokens(user_message)

        metadata = AssemblyMetadata(
            total_tokens=total_tokens,
            current_message_tokens=total_tokens
        )

        return PromptResult(
            messages=[message],
            total_tokens=total_tokens,
            metadata=metadata
        )
