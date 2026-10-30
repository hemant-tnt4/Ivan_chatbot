import hashlib
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete, select

from app.conversation.guest_sessions import (
    GuestSessionService,
    cleanup_expired_guest_sessions,
    hash_session_token
)
from app.conversation.user_memory import UserMemoryService, extract_stable_user_facts
from app.db.models import GuestSessionModel, UserMemoryModel


@pytest.mark.asyncio
async def test_guest_token_is_returned_but_only_hash_is_stored(db_session):
    guest_session = await GuestSessionService(db_session).resolve(None)
    expected_hash = hashlib.sha256(guest_session.session_id.encode("utf-8")).hexdigest()

    stored = await db_session.get(GuestSessionModel, expected_hash)
    assert guest_session.token_hash == expected_hash
    assert stored is not None
    assert stored.token_hash != guest_session.session_id
    assert len(stored.token_hash) == 64

    await db_session.delete(stored)
    await db_session.commit()


@pytest.mark.asyncio
async def test_valid_guest_token_refreshes_expiration(db_session):
    service = GuestSessionService(db_session)
    original = await service.resolve(None)
    original_expiry = (
        await db_session.get(GuestSessionModel, original.token_hash)
    ).expires_at

    refreshed = await service.resolve(original.session_id)
    stored = await db_session.get(GuestSessionModel, original.token_hash)

    assert refreshed.session_id == original.session_id
    assert refreshed.was_reissued is False
    assert stored.last_seen_at > stored.created_at or stored.last_seen_at == stored.created_at
    assert stored.expires_at >= original_expiry

    await db_session.delete(stored)
    await db_session.commit()


@pytest.mark.asyncio
async def test_expired_session_is_reissued_without_loading_old_memory(db_session):
    old_token = "expired-token-" + str(uuid.uuid4())
    old_hash = hash_session_token(old_token)
    now = datetime.now(timezone.utc)
    db_session.add(GuestSessionModel(
        token_hash=old_hash,
        created_at=now - timedelta(days=31),
        last_seen_at=now - timedelta(days=31),
        expires_at=now - timedelta(seconds=1)
    ))
    db_session.add(UserMemoryModel(
        session_token_hash=old_hash,
        memory_data={"name": "Old Session User"}
    ))
    await db_session.commit()

    new_session = await GuestSessionService(db_session).resolve(old_token)
    new_memory = await UserMemoryService(db_session).get_memory(new_session.token_hash)

    assert new_session.was_reissued is True
    assert new_session.session_id != old_token
    assert new_memory == {}

    await db_session.execute(
        delete(GuestSessionModel).where(
            GuestSessionModel.token_hash.in_([old_hash, new_session.token_hash])
        )
    )
    await db_session.commit()


@pytest.mark.asyncio
async def test_unknown_session_is_reissued(db_session):
    new_session = await GuestSessionService(db_session).resolve(
        "unknown-token-" + str(uuid.uuid4())
    )
    assert new_session.was_reissued is True
    assert len(new_session.session_id) > 32

    stored = await db_session.get(GuestSessionModel, new_session.token_hash)
    assert stored is not None
    await db_session.delete(stored)
    await db_session.commit()


@pytest.mark.asyncio
async def test_user_memory_is_session_scoped_and_extracts_explicit_facts(db_session):
    first = await GuestSessionService(db_session).resolve(None)
    second = await GuestSessionService(db_session).resolve(None)
    memory_service = UserMemoryService(db_session)

    first_memory = await memory_service.remember_from_message(
        first.token_hash,
        "My name is Riya Patel. I work at Acme Corp. I prefer concise answers."
    )
    other_memory = await memory_service.get_memory(second.token_hash)

    assert first_memory == {
        "name": "Riya Patel",
        "company": "Acme Corp",
        "preference": "concise answers"
    }
    assert other_memory == {}
    assert extract_stable_user_facts("I like short bullet points.") == {
        "preference": "short bullet points"
    }

    rows = (
        await db_session.execute(
            select(UserMemoryModel).where(
                UserMemoryModel.session_token_hash.in_([first.token_hash, second.token_hash])
            )
        )
    ).scalars().all()
    assert len(rows) == 1
    assert rows[0].session_token_hash == first.token_hash

    await db_session.execute(
        delete(GuestSessionModel).where(
            GuestSessionModel.token_hash.in_([first.token_hash, second.token_hash])
        )
    )
    await db_session.commit()


@pytest.mark.asyncio
async def test_expired_guest_cleanup_cascades_session_memory(db_session):
    token_hash = hash_session_token("cleanup-token-" + str(uuid.uuid4()))
    now = datetime.now(timezone.utc)
    db_session.add(GuestSessionModel(
        token_hash=token_hash,
        created_at=now - timedelta(days=31),
        last_seen_at=now - timedelta(days=31),
        expires_at=now - timedelta(seconds=1)
    ))
    db_session.add(UserMemoryModel(
        session_token_hash=token_hash,
        memory_data={"company": "Expired Corp"}
    ))
    await db_session.commit()

    deleted = await cleanup_expired_guest_sessions(db_session, now=now)

    assert deleted >= 1
    assert await db_session.get(GuestSessionModel, token_hash) is None
    assert await db_session.get(UserMemoryModel, token_hash) is None
