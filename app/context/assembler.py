from typing import List, Optional

from app.context.schemas import (
    SystemContext,
    AssembledContext,
    AssemblyMetadata,
    RetrievedEvidence
)
from app.conversation.schemas import ConversationContext, Message
from app.conversation.schemas import ContextBudget
from app.core.token_counter import TokenCounter, get_token_counter
from app.core.logging import logger


class ContextAssembler:
    """
    Assembles context from multiple sources into a unified structure.

    Priority order:
    1. System instructions
    2. Persona instructions
    3. Conversation summary
    4. Recent conversation history
    5. Retrieved evidence
    6. Current user message
    """

    def __init__(
        self,
        token_counter: Optional[TokenCounter] = None,
        context_budget: Optional[ContextBudget] = None
    ):
        self.token_counter = token_counter or get_token_counter()
        self.context_budget = context_budget or ContextBudget()

    def assemble(
        self,
        system_context: Optional[SystemContext] = None,
        conversation_context: Optional[ConversationContext] = None,
        retrieved_evidence: Optional[List[RetrievedEvidence]] = None,
        current_user_message: Optional[str] = None
    ) -> AssembledContext:
        """
        Assembles context from all sources respecting token budget.

        Args:
            system_context: System-level instructions
            conversation_context: Conversation history and summary
            retrieved_evidence: Retrieved knowledge base evidence
            current_user_message: Current user message

        Returns:
            AssembledContext with all context sources and metadata
        """
        metadata = AssemblyMetadata(
            response_reserved_tokens=self.context_budget.response_allocation
        )

        # 1. Process system context (highest priority)
        system_tokens = 0
        if system_context and not system_context.is_empty():
            system_tokens = self.token_counter.count_tokens(
                system_context.get_combined_instructions()
            )
            metadata.system_tokens = system_tokens

        # 2. Process conversation context
        conversation_tokens = 0
        messages_included = 0
        messages_truncated = 0
        summary_included = False

        if conversation_context:
            # Include summary if available
            if conversation_context.summary and conversation_context.summary.summary_text:
                summary_tokens = conversation_context.summary.token_count
                conversation_tokens += summary_tokens
                summary_included = True

            # Include recent messages within budget
            available_for_messages = self.context_budget.conversation_allocation - conversation_tokens
            messages, msg_tokens, msgs_inc, msgs_trunc = self._select_messages_within_budget(
                conversation_context.recent_messages,
                available_for_messages
            )
            conversation_tokens += msg_tokens
            messages_included = msgs_inc
            messages_truncated = msgs_trunc

            # Update conversation context with selected messages
            conversation_context.recent_messages = messages

        metadata.conversation_tokens = conversation_tokens
        metadata.messages_included = messages_included
        metadata.messages_truncated = messages_truncated
        metadata.summary_included = summary_included

        # 3. Process retrieved evidence
        evidence_tokens = 0
        evidence_included = 0
        evidence_truncated = 0

        if retrieved_evidence:
            available_for_evidence = self.context_budget.evidence_allocation
            selected_evidence, ev_tokens, ev_inc, ev_trunc = self._select_evidence_within_budget(
                retrieved_evidence,
                available_for_evidence
            )
            evidence_tokens = ev_tokens
            evidence_included = ev_inc
            evidence_truncated = ev_trunc
            retrieved_evidence = selected_evidence

        metadata.evidence_tokens = evidence_tokens
        metadata.evidence_items_included = evidence_included
        metadata.evidence_items_truncated = evidence_truncated

        # 4. Process current user message
        current_message_tokens = 0
        if current_user_message:
            current_message_tokens = self.token_counter.count_tokens(current_user_message)

        metadata.current_message_tokens = current_message_tokens

        # 5. Calculate totals
        total_tokens = (
            system_tokens +
            conversation_tokens +
            evidence_tokens +
            current_message_tokens
        )
        metadata.total_tokens = total_tokens

        # 6. Check budget compliance
        total_budget = (
            self.context_budget.system_allocation +
            self.context_budget.conversation_allocation +
            self.context_budget.evidence_allocation
        )
        metadata.remaining_tokens = total_budget - total_tokens
        metadata.budget_exceeded = total_tokens > total_budget

        if metadata.budget_exceeded:
            logger.warning(
                f"Context assembly exceeded budget: {total_tokens} / {total_budget} tokens"
            )

        return AssembledContext(
            system_context=system_context,
            conversation_context=conversation_context,
            retrieved_evidence=retrieved_evidence or [],
            current_user_message=current_user_message,
            metadata=metadata
        )

    def _select_messages_within_budget(
        self,
        messages: List[Message],
        budget: int
    ) -> tuple[List[Message], int, int, int]:
        """
        Select messages within token budget, preserving most recent.

        Returns:
            (selected_messages, total_tokens, included_count, truncated_count)
        """
        if not messages or budget <= 0:
            return [], 0, 0, len(messages)

        selected = []
        total_tokens = 0
        included = 0
        truncated = 0

        # Process from most recent to oldest
        for msg in reversed(messages):
            msg_tokens = self.token_counter.count_tokens(msg.content)
            if total_tokens + msg_tokens <= budget:
                selected.insert(0, msg)  # Maintain chronological order
                total_tokens += msg_tokens
                included += 1
            else:
                truncated += 1

        return selected, total_tokens, included, truncated

    def _select_evidence_within_budget(
        self,
        evidence: List[RetrievedEvidence],
        budget: int
    ) -> tuple[List[RetrievedEvidence], int, int, int]:
        """
        Select evidence within token budget, preserving ranking order.

        Returns:
            (selected_evidence, total_tokens, included_count, truncated_count)
        """
        if not evidence or budget <= 0:
            return [], 0, 0, len(evidence)

        selected = []
        total_tokens = 0
        included = 0
        truncated = 0

        # Process in ranking order (highest similarity first)
        for ev in evidence:
            ev_tokens = ev.token_count
            if total_tokens + ev_tokens <= budget:
                selected.append(ev)
                total_tokens += ev_tokens
                included += 1
            else:
                truncated += 1

        return selected, total_tokens, included, truncated
