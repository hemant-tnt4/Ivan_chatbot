#!/usr/bin/env python
"""
Seed the first admin user for the Ivan Admin Panel.

Usage:
    python scripts/seed_admin.py --username admin --email admin@example.com --password secret123

Run once after `alembic upgrade head`.
"""

import argparse
import asyncio
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker

from app.core.config import settings
from app.db.models import AdminUserModel
from app.admin.auth import hash_password
import uuid


async def seed(username: str, email: str, password: str, role: str) -> None:
    engine = create_async_engine(settings.DATABASE_URL, echo=False)
    Session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with Session() as db:
        existing = (
            await db.execute(select(AdminUserModel).where(AdminUserModel.username == username))
        ).scalar_one_or_none()

        if existing:
            print(f"[!] Admin user '{username}' already exists. Skipping.")
        else:
            user = AdminUserModel(
                id=uuid.uuid4(),
                username=username,
                email=email,
                hashed_password=hash_password(password),
                role=role,
            )
            db.add(user)
            await db.commit()
            print(f"[+] Admin user '{username}' created successfully with role '{role}'.")

    await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the first Ivan admin user")
    parser.add_argument("--username", required=True)
    parser.add_argument("--email", required=True)
    parser.add_argument("--password", required=True)
    parser.add_argument("--role", default="admin", choices=["admin", "viewer"])
    args = parser.parse_args()

    if len(args.password) < 8:
        print("[!] Password must be at least 8 characters.", file=sys.stderr)
        sys.exit(1)

    asyncio.run(seed(args.username, args.email, args.password, args.role))


if __name__ == "__main__":
    main()
