"""Conversation Context Manager for Ivan Chatbot.

Integrates the four core conversation context components:
1. Recent-message window (token-budgeted, chronological)
2. Rolling conversation summary (incremental, objective-preserving)
3. Exact-fact ledger (persistent, conversation-scoped, correction-aware)
4. Knowledge retrieval coordination
"""
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversation.fact_ledger import ConversationFact, ConversationFactLedgerService
from app.conversation.guest_sessions import ConversationAccessError, GuestSession
from app.conversation.rolling_summary import RollingSummaryService
from app.conversation.schemas import (
    ContextBudget,
    ConversationContext,
    ConversationSummary,
    Message,
    MessageRole,
)
from app.conversation.service import ConversationContextService
from app.conversation.user_memory import UserMemoryService
from app.core.logging import logger
from app.core.token_counter import TokenCounter, get_token_counter
from app.db.models import ConversationModel, MessageModel
from app.db.repositories.conversations import ConversationRepository


class ConversationContextManager:
    """Production context-management system coordinating window, summary, and ledger."""

    def __init__(
        self,
        session: AsyncSession,
        token_counter: Optional[TokenCounter] = None,
        context_budget: Optional[ContextBudget] = None,
        fact_ledger: Optional[ConversationFactLedgerService] = None,
        rolling_summary: Optional[RollingSummaryService] = None,
        user_memory: Optional[UserMemoryService] = None,
        conversation_service: Optional[ConversationContextService] = None
    ):
        self.session = session
        self.token_counter = token_counter or get_token_counter()
        self.context_budget = context_budget or ContextBudget()
        self.repo = ConversationRepository(session)
        self.conversation_service = conversation_service or ConversationContextService(session)
        self.fact_ledger = fact_ledger or ConversationFactLedgerService(session)
        self.rolling_summary = rolling_summary or RollingSummaryService(session)
        self.user_memory = user_memory or UserMemoryService(session)

    async def load_context(
        self,
        conversation_id: Optional[str],
        guest_session: GuestSession,
        request_contact_id: Optional[str] = None,
        session_id_was_supplied: bool = False
    ) -> ConversationContext:
        """
        Load or create conversation context while strictly enforcing ownership and token budgets.
        Assembles recent messages, rolling summary, and exact-fact ledger.
        """
        if guest_session is None:
            raise RuntimeError("Guest session must be resolved before loading context")

        # 1. Resolve base context via conversation_service (handles both DB and MockDatabaseSession)
        if conversation_id:
            try:
                base_ctx = await self.conversation_service.get_conversation_context(conversation_id)
            except (ValueError, TypeError):
                if session_id_was_supplied:
                    raise ConversationAccessError(guest_session.session_id)
                raise
            if base_ctx is None:
                if session_id_was_supplied:
                    raise ConversationAccessError(guest_session.session_id)
                raise ValueError(f"Conversation {conversation_id} not found")
            if base_ctx.owner_session_hash != guest_session.token_hash:
                raise ConversationAccessError(guest_session.session_id)
        else:
            base_ctx = await self.conversation_service.get_or_create_conversation_context(
                session_id=guest_session.session_id,
                contact_id=request_contact_id,
                owner_session_hash=guest_session.token_hash
            )

        if request_contact_id and base_ctx.contact_id and base_ctx.contact_id != request_contact_id:
            raise ConversationAccessError(guest_session.session_id)

        actual_conv_id = str(base_ctx.conversation_id)
        all_messages = list(base_ctx.recent_messages or [])

        # 2. Token-aware message window selection
        # Allocate budget: conversation_allocation (default 2000) minus summary tokens
        available_budget = self.context_budget.conversation_allocation
        summary_obj: Optional[ConversationSummary] = None

        # Check if summary is present on base_ctx
        summary_text: Optional[str] = None
        if base_ctx.summary and isinstance(getattr(base_ctx.summary, "summary_text", None), str):
            summary_text = base_ctx.summary.summary_text
        elif isinstance(getattr(base_ctx, "summary", None), str):
            summary_text = base_ctx.summary

        if summary_text and summary_text.strip():
            sum_tokens = self.token_counter.count_tokens(summary_text)
            if sum_tokens <= available_budget:
                summary_obj = ConversationSummary(
                    summary_text=summary_text,
                    token_count=sum_tokens,
                    created_at=getattr(base_ctx.summary, "created_at", None),
                    updated_at=getattr(base_ctx.summary, "updated_at", None)
                )
                available_budget -= sum_tokens

        # Select messages from newest to oldest within available budget
        recent_messages: List[Message] = []
        msg_token_sum = 0
        for msg in reversed(all_messages):
            msg_content = msg.content if isinstance(msg.content, str) else str(msg.content)
            t_count = self.token_counter.count_tokens(msg_content)
            if msg_token_sum + t_count <= available_budget:
                recent_messages.insert(0, msg)
                msg_token_sum += t_count
            else:
                break

        # 3. Load active facts from the exact-fact ledger
        facts = await self.fact_ledger.get_facts_for_conversation(actual_conv_id, active_only=True)

        meta = dict(base_ctx.metadata or {})
        meta["fact_ledger"] = [f.model_dump(mode="json") for f in facts]
        if not meta.get("first_user_message") and all_messages:
            for m in all_messages:
                if getattr(m, "role", None) in (MessageRole.USER, "user"):
                    meta["first_user_message"] = m.content
                    break

        context = ConversationContext(
            conversation_id=actual_conv_id,
            session_id=base_ctx.session_id,
            user_id=base_ctx.user_id,
            contact_id=base_ctx.contact_id,
            owner_session_hash=base_ctx.owner_session_hash,
            recent_messages=recent_messages,
            summary=summary_obj,
            token_count=msg_token_sum + (summary_obj.token_count if summary_obj else 0),
            available_budget=available_budget - msg_token_sum,
            metadata=meta
        )

        logger.info(
            f"ContextManager: Loaded context for conversation_id={actual_conv_id} "
            f"with {len(recent_messages)}/{len(all_messages)} messages, "
            f"{len(facts)} active exact facts, has_summary={summary_obj is not None}"
        )
        return context

    async def process_user_turn(
        self,
        conversation_id: str,
        message: str,
        guest_session_token_hash: str,
        user_id: Optional[str] = None,
        turn: Optional[int] = None,
        messages: Optional[List[Message]] = None
    ) -> List[ConversationFact]:
        """
        Process incoming user message: extract exact facts and update rolling summary.
        Maintains idempotence and keeps user memory in sync.
        """
        # 1. Extract and record facts in exact-fact ledger
        recorded_facts = await self.fact_ledger.extract_and_record_facts(
            conversation_id=conversation_id,
            message=message,
            turn=turn
        )

        # 2. Sync facts to session-level user memory
        if recorded_facts:
            structured_data = [f.model_dump(mode="json") for f in recorded_facts]
            flat_dict: Dict[str, Any] = {"structured_facts": structured_data}
            for f in recorded_facts:
                if getattr(f, "status", "active") == "active":
                    flat_dict[f.key] = f.original_value
            try:
                await self.user_memory.remember_facts(
                    guest_session_token_hash,
                    flat_dict,
                    user_id
                )
            except Exception as e:
                logger.warning(f"ContextManager: user_memory sync warning: {e}")

        # 3. Update rolling summary incrementally if message history warrants it
        try:
            msgs_to_summarize = messages
            if msgs_to_summarize is None:
                conv_ctx = await self.conversation_service.get_conversation_context(conversation_id)
                if conv_ctx and conv_ctx.recent_messages:
                    msgs_to_summarize = conv_ctx.recent_messages
            if msgs_to_summarize:
                await self.rolling_summary.update_summary_if_needed(conversation_id, msgs_to_summarize)
        except Exception as e:
            logger.warning(f"ContextManager: rolling summary update failed safely: {e}")

        return recorded_facts
