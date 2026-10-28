import uuid
from typing import List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.conversation.schemas import (
    ContextBudget,
    ConversationContext,
    ConversationSummary,
    Message,
    MessageRole,
)
from app.core.token_counter import TokenCounter, get_token_counter
from app.db.repositories.conversations import ConversationRepository


class ConversationContextService:
    """Service for managing conversation context and history."""

    def __init__(
        self,
        session: AsyncSession,
        token_counter: Optional[TokenCounter] = None,
        context_budget: Optional[ContextBudget] = None
    ):
        self.session = session
        self.token_counter = token_counter or get_token_counter()
        self.context_budget = context_budget or ContextBudget()
        self.repo = ConversationRepository(session)

    async def create_conversation(
        self,
        session_id: str,
        user_id: Optional[str] = None,
        contact_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        owner_session_hash: Optional[str] = None
    ) -> ConversationContext:
        """Creates a new conversation and returns its context."""
        conv = await self.repo.create_conversation(
            session_id=session_id,
            user_id=user_id,
            contact_id=contact_id,
            conv_metadata=metadata or {},
            owner_session_hash=owner_session_hash
        )

        return ConversationContext(
            conversation_id=str(conv.id),
            session_id=str(conv.session_id) if conv.session_id and isinstance(conv.session_id, str) else session_id,
            user_id=str(conv.user_id) if conv.user_id and isinstance(conv.user_id, (str, uuid.UUID)) else None,
            contact_id=str(conv.contact_id) if conv.contact_id and isinstance(conv.contact_id, (str, uuid.UUID)) else None,
            owner_session_hash=str(conv.owner_session_hash) if conv.owner_session_hash and isinstance(conv.owner_session_hash, str) else None,
            recent_messages=[],
            summary=None,
            token_count=0,
            available_budget=self.context_budget.get_available_for_conversation(),
            metadata=conv.conv_metadata if isinstance(getattr(conv, 'conv_metadata', None), dict) else (metadata or {})
        )

    async def get_conversation_context(
        self,
        conversation_id: str,
        message_limit: int = 25
    ) -> Optional[ConversationContext]:
        """Retrieves conversation context with recent messages."""
        conv_id = uuid.UUID(conversation_id)
        conv = await self.repo.get_by_id(conv_id)

        if not conv:
            return None

        # Get recent messages (most recent first)
        recent_msgs = await self.repo.get_recent_messages(conv_id, limit=message_limit)
        messages = [
            Message(
                id=str(msg.id),
                conversation_id=str(msg.conversation_id),
                role=MessageRole(msg.role),
                content=msg.content,
                metadata=msg.msg_metadata if isinstance(getattr(msg, "msg_metadata", None), dict) else {},
                created_at=msg.created_at
            )
            for msg in reversed(recent_msgs)
        ]

        # Calculate token count
        token_count = self._calculate_token_count(messages)

        # Build summary if exists
        summary = None
        if conv.summary and isinstance(conv.summary, str):
            summary = ConversationSummary(
                summary_text=conv.summary,
                token_count=self.token_counter.count_tokens(conv.summary),
                created_at=conv.created_at,
                updated_at=conv.updated_at
            )

        return ConversationContext(
            conversation_id=str(conv.id),
            session_id=str(conv.session_id) if conv.session_id and isinstance(conv.session_id, str) else str(uuid.uuid4()),
            user_id=str(conv.user_id) if conv.user_id and isinstance(conv.user_id, (str, uuid.UUID)) else None,
            contact_id=str(conv.contact_id) if conv.contact_id and isinstance(conv.contact_id, (str, uuid.UUID)) else None,
            owner_session_hash=str(conv.owner_session_hash) if conv.owner_session_hash and isinstance(conv.owner_session_hash, str) else None,
            recent_messages=messages,
            summary=summary,
            token_count=token_count,
            available_budget=self.context_budget.get_available_for_conversation() - token_count,
            metadata=conv.conv_metadata if isinstance(getattr(conv, 'conv_metadata', None), dict) else {}
        )

    async def get_or_create_conversation_context(
        self,
        session_id: str,
        contact_id: Optional[str] = None,
        owner_session_hash: Optional[str] = None
    ) -> ConversationContext:
        """Load a conversation by session ID or create it when it does not exist."""
        conv = await self.repo.get_by_session_id(session_id)
        if conv:
            context = await self.get_conversation_context(str(conv.id))
            if context is None:
                raise RuntimeError(
                    f"Conversation for session {session_id} disappeared while loading"
                )
            return context

        return await self.create_conversation(
            session_id=session_id,
            contact_id=contact_id,
            owner_session_hash=owner_session_hash
        )

    async def append_message(
        self,
        conversation_id: str,
        role: MessageRole,
        content: str,
        metadata: Optional[dict] = None
    ) -> Message:
        """Appends a message to a conversation."""
        conv_id = uuid.UUID(conversation_id)
        msg = await self.repo.add_message(
            conversation_id=conv_id,
            role=role.value,
            content=content,
            msg_metadata=metadata or {}
        )

        return Message(
            id=str(msg.id),
            conversation_id=str(msg.conversation_id),
            role=MessageRole(msg.role),
            content=msg.content,
            metadata=msg.msg_metadata,
            created_at=msg.created_at
        )

    async def get_conversation_history_within_budget(
        self,
        conversation_id: str,
        include_summary: bool = True
    ) -> ConversationContext:
        """
        Retrieves conversation history that fits within the token budget.

        Strategy:
        1. Include summary if available
        2. Include recent messages until budget exceeded
        3. Preserve most recent context
        """
        conv_id = uuid.UUID(conversation_id)
        conv = await self.repo.get_by_id(conv_id)

        if not conv:
            raise ValueError(f"Conversation {conversation_id} not found")

        budget = self.context_budget.get_available_for_conversation()
        messages = []
        token_count = 0
        summary = None

        # Add summary first if available
        if include_summary and conv.summary:
            summary_tokens = self.token_counter.count_tokens(conv.summary)
            if summary_tokens <= budget:
                summary = ConversationSummary(
                    summary_text=conv.summary,
                    token_count=summary_tokens,
                    created_at=conv.created_at,
                    updated_at=conv.updated_at
                )
                token_count += summary_tokens
                budget -= summary_tokens

        # Get all messages chronologically (oldest first)
        all_msgs = await self.repo.get_messages_by_conversation(conv_id, order_desc=False)

        # Add messages from most recent until budget exceeded
        for msg in reversed(all_msgs):
            msg_tokens = self.token_counter.count_tokens(msg.content)
            if token_count + msg_tokens <= budget:
                messages.insert(0, Message(
                    id=str(msg.id),
                    conversation_id=str(msg.conversation_id),
                    role=MessageRole(msg.role),
                    content=msg.content,
                    metadata=msg.msg_metadata,
                    created_at=msg.created_at
                ))
                token_count += msg_tokens
            else:
                break

        return ConversationContext(
            conversation_id=str(conv.id),
            session_id=conv.session_id,
            user_id=conv.user_id,
            contact_id=conv.contact_id,
            owner_session_hash=conv.owner_session_hash,
            recent_messages=messages,
            summary=summary,
            token_count=token_count,
            available_budget=budget - token_count,
            metadata=conv.conv_metadata
        )

    async def update_conversation_summary(
        self,
        conversation_id: str,
        summary_text: str
    ) -> None:
        """Updates the conversation summary."""
        conv_id = uuid.UUID(conversation_id)
        conv = await self.repo.get_by_id(conv_id)

        if not conv:
            raise ValueError(f"Conversation {conversation_id} not found")

        await self.repo.update_conversation(
            conv,
            summary=summary_text
        )

    async def update_conversation_metadata(
        self,
        conversation_id: str,
        metadata: dict,
        current_state: Optional[str] = None,
        current_topic: Optional[str] = None,
        for_update: bool = True
    ) -> None:
        """Updates conversation metadata and topic state with row-level concurrency protection."""
        conv_id = uuid.UUID(conversation_id)
        conv = await self.repo.get_by_id(conv_id, for_update=for_update)

        if not conv:
            raise ValueError(f"Conversation {conversation_id} not found")

        # Merge updates into existing metadata so unrelated conversation metadata is preserved.
        # Explicitly remove keys whose update value is None.
        merged_metadata = dict(conv.conv_metadata or {})
        for k, v in metadata.items():
            if v is None:
                merged_metadata.pop(k, None)
            else:
                merged_metadata[k] = v

        await self.repo.update_conversation(
            conv,
            conv_metadata=merged_metadata,
            current_state=current_state,
            current_topic=current_topic
        )

    async def delete_conversation(self, conversation_id: str) -> None:
        """Deletes a conversation and all its messages."""
        conv_id = uuid.UUID(conversation_id)
        await self.repo.delete_conversation(conv_id)

    def _calculate_token_count(self, messages: List[Message]) -> int:
        """Calculates total token count for a list of messages."""
        total = 0
        for msg in messages:
            total += self.token_counter.count_tokens(msg.content)
        return total
