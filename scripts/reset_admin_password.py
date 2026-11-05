"""Reset or create the default admin user password.

Usage:
    python scripts/reset_admin_password.py [username] [new_password]
Defaults:
    username: admin
    password: AdminPass@123
"""

import asyncio
import sys
from sqlalchemy import select

from app.admin.auth import hash_password
from app.db.models import AdminUserModel
from app.db.session import AsyncSessionLocal


async def main():
    username = sys.argv[1] if len(sys.argv) > 1 else "admin"
    password = sys.argv[2] if len(sys.argv) > 2 else "AdminPass@123"

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(AdminUserModel).where(AdminUserModel.username == username)
        )
        user = result.scalar_one_or_none()

        if user:
            user.hashed_password = hash_password(password)
            user.is_active = True
            await session.commit()
            print(f"Updated password for '{username}' to '{password}' successfully.")
        else:
            new_admin = AdminUserModel(
                username=username,
                email=f"{username}@ivan.local",
                hashed_password=hash_password(password),
                role="admin",
                is_active=True,
            )
            session.add(new_admin)
            await session.commit()
            print(f"Created new admin user '{username}' with password '{password}'.")


if __name__ == "__main__":
    asyncio.run(main())

