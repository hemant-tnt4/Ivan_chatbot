"""Session-scoped long-term user facts, separate from conversation transcripts."""

import re
from typing import Any, Dict, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import UserMemoryModel


_NAME_PATTERN = re.compile(
    r"\b(?:my name is|call me|i am|i'm)\s+"
    r"([A-Z][A-Za-z'’-]*(?:\s+[A-Z][A-Za-z'’-]*){0,2})",
    re.IGNORECASE
)
_COMPANY_PATTERN = re.compile(
    r"\b(?:i work at|i work for|my company is|i represent)\s+"
    r"([A-Za-z0-9][A-Za-z0-9&'’-]*(?:\s+[A-Za-z0-9][A-Za-z0-9&'’-]*){0,5})",
    re.IGNORECASE
)
_PREFERENCE_PATTERN = re.compile(
    r"\b(?:i prefer|i like|please use|please keep)\s+([^.!?\n]{2,160})",
    re.IGNORECASE
)


def extract_stable_user_facts(message: str) -> Dict[str, Any]:
    """Extract only explicit name, company, and response-style preference statements."""
    facts: Dict[str, Any] = {}

    name = _NAME_PATTERN.search(message)
    if name:
        facts["name"] = name.group(1).strip()

    company = _COMPANY_PATTERN.search(message)
    if company:
        facts["company"] = company.group(1).strip().rstrip(",")

    preference = _PREFERENCE_PATTERN.search(message)
    if preference:
        facts["preference"] = preference.group(1).strip().rstrip(",")

    return facts


class UserMemoryService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_memory(
        self,
        session_token_hash: str,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Read facts only for the owning session and, when present, matching user."""
        statement = select(UserMemoryModel).where(
            UserMemoryModel.session_token_hash == session_token_hash
        )
        if user_id is not None:
            statement = statement.where(UserMemoryModel.user_id == user_id)
        result = await self.session.execute(statement)
        memory = result.scalar_one_or_none()
        if memory is None:
            return {}
        if memory.user_id is not None and memory.user_id != user_id:
            return {}
        return dict(memory.memory_data)

    async def remember_from_message(
        self,
        session_token_hash: str,
        message: str,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Merge explicit stable facts into this session's separate memory record."""
        statement = select(UserMemoryModel).where(
            UserMemoryModel.session_token_hash == session_token_hash
        )
        if user_id is not None:
            statement = statement.where(UserMemoryModel.user_id == user_id)
        result = await self.session.execute(statement)
        memory = result.scalar_one_or_none()

        if memory is None:
            other_identity = await self.session.execute(
                select(UserMemoryModel.session_token_hash).where(
                    UserMemoryModel.session_token_hash == session_token_hash
                )
            )
            if other_identity.scalar_one_or_none() is not None:
                return {}
            memory = UserMemoryModel(
                session_token_hash=session_token_hash,
                user_id=user_id,
                memory_data={}
            )
            self.session.add(memory)
            await self.session.flush()

        if memory.user_id is not None and memory.user_id != user_id:
            return {}

        facts = extract_stable_user_facts(message)
        if facts:
            memory.memory_data = {**memory.memory_data, **facts}
            if user_id is not None:
                memory.user_id = user_id
            await self.session.flush()

        return dict(memory.memory_data)
