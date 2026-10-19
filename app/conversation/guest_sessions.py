"""Guest-session token hashing, expiry, and cleanup."""

import hashlib
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.models import GuestSessionModel


class ConversationAccessError(Exception):
    """Raised when a supplied guest session cannot access a conversation."""

    def __init__(self, session_id: str):
        super().__init__("Conversation not accessible")
        self.session_id = session_id


@dataclass(frozen=True)
class GuestSession:
    session_id: str
    token_hash: str
    was_reissued: bool


def hash_session_token(session_id: str) -> str:
    """Return the database-safe SHA-256 digest for a guest session token."""
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()


class GuestSessionService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def resolve(self, supplied_session_id: Optional[str]) -> GuestSession:
        """Refresh a valid token or issue a new opaque guest-session token."""
        now = datetime.now(timezone.utc)
        if supplied_session_id:
            token_hash = hash_session_token(supplied_session_id)
            guest_session = await self.session.get(GuestSessionModel, token_hash)
            if guest_session and guest_session.expires_at > now:
                guest_session.last_seen_at = now
                guest_session.expires_at = self._expiry_from(now)
                await self.session.commit()
                return GuestSession(
                    session_id=supplied_session_id,
                    token_hash=token_hash,
                    was_reissued=False
                )

        session_id = secrets.token_urlsafe(32)
        token_hash = hash_session_token(session_id)
        self.session.add(GuestSessionModel(
            token_hash=token_hash,
            created_at=now,
            last_seen_at=now,
            expires_at=self._expiry_from(now)
        ))
        await self.session.commit()
        return GuestSession(
            session_id=session_id,
            token_hash=token_hash,
            was_reissued=bool(supplied_session_id)
        )

    @staticmethod
    def _expiry_from(now: datetime) -> datetime:
        return now + timedelta(days=settings.IVAN_GUEST_SESSION_TTL_DAYS)


async def cleanup_expired_guest_sessions(
    session: AsyncSession,
    now: Optional[datetime] = None
) -> int:
    """Delete expired guest sessions; database cascades remove owned history and memory."""
    result = await session.execute(
        delete(GuestSessionModel).where(
            GuestSessionModel.expires_at <= (now or datetime.now(timezone.utc))
        )
    )
    return result.rowcount or 0
