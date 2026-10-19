import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import ConversationModel, MessageModel


class ConversationRepository:
    """Async database repository for Conversation and Message management."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_conversation(
        self,
        session_id: str,
        user_id: Optional[str] = None,
        contact_id: Optional[str] = None,
        summary: Optional[str] = None,
        current_state: Optional[str] = None,
        current_topic: Optional[str] = None,
        conv_metadata: Optional[dict] = None,
        owner_session_hash: Optional[str] = None
    ) -> ConversationModel:
        """Creates a new conversation."""
        conv = ConversationModel(
            session_id=session_id,
            user_id=user_id,
            contact_id=contact_id,
            owner_session_hash=owner_session_hash,
            summary=summary,
            current_state=current_state or "IDLE",
            current_topic=current_topic,
            conv_metadata=conv_metadata or {}
        )
        self.session.add(conv)
        await self.session.flush()
        return conv

    async def get_by_session_id(self, session_id: str) -> Optional[ConversationModel]:
        """Fetch conversation by session_id."""
        stmt = select(ConversationModel).where(ConversationModel.session_id == session_id)
        res = await self.session.execute(stmt)
        return res.scalar_one_or_none()

    async def get_by_id(
        self,
        conversation_id: uuid.UUID,
        for_update: bool = False
    ) -> Optional[ConversationModel]:
        """Fetch conversation by ID, optionally acquiring an exclusive row-level lock."""
        stmt = select(ConversationModel).where(ConversationModel.id == conversation_id)
        if for_update:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        res = await self.session.execute(stmt)
        return res.scalar_one_or_none()

    async def get_by_id_with_messages(self, conversation_id: uuid.UUID) -> Optional[ConversationModel]:
        """Fetch conversation with messages preloaded."""
        stmt = select(ConversationModel).options(
            selectinload(ConversationModel.messages)
        ).where(ConversationModel.id == conversation_id)
        res = await self.session.execute(stmt)
        return res.scalar_one_or_none()

    async def update_conversation(
        self,
        conversation: ConversationModel,
        summary: Optional[str] = None,
        current_state: Optional[str] = None,
        current_topic: Optional[str] = None,
        conv_metadata: Optional[dict] = None
    ) -> ConversationModel:
        """Updates conversation fields."""
        if summary is not None:
            conversation.summary = summary
        if current_state is not None:
            conversation.current_state = current_state
        if current_topic is not None:
            conversation.current_topic = current_topic
        if conv_metadata is not None:
            conversation.conv_metadata = conv_metadata
        await self.session.flush()
        return conversation

    async def add_message(
        self,
        conversation_id: uuid.UUID,
        role: str,
        content: str,
        msg_metadata: Optional[dict] = None
    ) -> MessageModel:
        """Adds a message to a conversation."""
        latest_messages = await self.get_recent_messages(conversation_id, limit=1)
        created_at = datetime.now(timezone.utc)
        if latest_messages and created_at <= latest_messages[0].created_at:
            created_at = latest_messages[0].created_at + timedelta(microseconds=1)

        msg = MessageModel(
            conversation_id=conversation_id,
            role=role,
            content=content,
            created_at=created_at,
            msg_metadata=msg_metadata or {}
        )
        self.session.add(msg)
        await self.session.flush()
        return msg

    async def get_recent_messages(
        self,
        conversation_id: uuid.UUID,
        limit: int = 10
    ) -> Sequence[MessageModel]:
        """Retrieves most recent messages for a conversation (most recent first)."""
        stmt = select(MessageModel).where(
            MessageModel.conversation_id == conversation_id
        ).order_by(
            MessageModel.created_at.desc()
        ).limit(limit)
        res = await self.session.execute(stmt)
        return res.scalars().all()

    async def get_messages_by_conversation(
        self,
        conversation_id: uuid.UUID,
        order_desc: bool = True
    ) -> Sequence[MessageModel]:
        """Retrieves all messages for a conversation."""
        stmt = select(MessageModel).where(
            MessageModel.conversation_id == conversation_id
        )
        if order_desc:
            stmt = stmt.order_by(MessageModel.created_at.desc())
        else:
            stmt = stmt.order_by(MessageModel.created_at.asc())
        res = await self.session.execute(stmt)
        return res.scalars().all()

    async def delete_conversation(self, conversation_id: uuid.UUID) -> None:
        """Deletes a conversation and all its messages (cascade)."""
        await self.session.execute(
            delete(ConversationModel).where(ConversationModel.id == conversation_id)
        )
        await self.session.flush()
