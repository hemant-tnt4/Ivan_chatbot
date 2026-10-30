"""Remove expired guest sessions and their associated conversation memory."""

import asyncio

from app.conversation.guest_sessions import cleanup_expired_guest_sessions
from app.core.logging import setup_logging
from app.db.session import AsyncSessionLocal


async def main() -> None:
    setup_logging()
    async with AsyncSessionLocal() as session:
        async with session.begin():
            deleted = await cleanup_expired_guest_sessions(session)
    print(f"Expired guest sessions removed: {deleted}")


if __name__ == "__main__":
    asyncio.run(main())
