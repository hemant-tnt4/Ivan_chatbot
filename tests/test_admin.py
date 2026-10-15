"""
Automated tests for the Ivan Chatbot Admin Panel.

Covers:
- Password hashing & verification
- JWT token generation, expiration & validation
- Authentication endpoints (login, refresh, me)
- Role-based authorization (admin vs viewer)
- Knowledge Base stats & categories
- Document listing, filtering & search
- Audit log recording & retrieval
"""

import uuid
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.admin.auth import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.db.models import (
    AdminAuditLogModel,
    AdminUserModel,
    ConversationModel,
    MessageModel,
)
from app.db.session import get_db_session
from app.main import app


# ---------------------------------------------------------------------------
# Auth Utilities Tests
# ---------------------------------------------------------------------------
def test_password_hashing():
    pw = "SuperSecurePassword@2026"
    hashed = hash_password(pw)
    assert hashed != pw
    assert verify_password(pw, hashed)
    assert not verify_password("WrongPassword!", hashed)


def test_jwt_token_lifecycle():
    user_id = str(uuid.uuid4())
    access = create_access_token(user_id, {"role": "admin"})
    refresh = create_refresh_token(user_id)

    payload_access = decode_token(access, expected_type="access")
    assert payload_access["sub"] == user_id
    assert payload_access["role"] == "admin"
    assert payload_access["type"] == "access"

    payload_refresh = decode_token(refresh, expected_type="refresh")
    assert payload_refresh["sub"] == user_id
    assert payload_refresh["type"] == "refresh"

    from jose import JWTError
    with pytest.raises(JWTError):
        decode_token(access, expected_type="refresh")


# ---------------------------------------------------------------------------
# API Integration Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_admin_login_success_and_fail(db_session):
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        user_id = uuid.uuid4()
        admin_user = AdminUserModel(
            id=user_id,
            username=f"adm_{user_id.hex[:6]}",
            email=f"adm_{user_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("AdminPass@123"),
            role="admin",
        )
        db_session.add(admin_user)
        await db_session.flush()

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Invalid login
            res = await client.post(
                "/api/v1/admin/auth/login",
                json={"username": admin_user.username, "password": "WrongPassword"},
            )
            assert res.status_code == 401

            # 2. Valid login
            res = await client.post(
                "/api/v1/admin/auth/login",
                json={"username": admin_user.username, "password": "AdminPass@123"},
            )
            assert res.status_code == 200
            data = res.json()
            assert "access_token" in data
            assert "refresh_token" in data

            access_token = data["access_token"]
            refresh_token = data["refresh_token"]

            # 3. GET /auth/me
            me_res = await client.get(
                "/api/v1/admin/auth/me",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            assert me_res.status_code == 200
            me_data = me_res.json()
            assert me_data["username"] == admin_user.username
            assert me_data["role"] == "admin"

            # 4. Refresh token
            ref_res = await client.post(
                "/api/v1/admin/auth/refresh",
                json={"refresh_token": refresh_token},
            )
            assert ref_res.status_code == 200
            assert "access_token" in ref_res.json()
    finally:
        app.dependency_overrides.pop(get_db_session, None)


@pytest.mark.asyncio
async def test_admin_kb_stats_and_categories(db_session):
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        user_id = uuid.uuid4()
        user = AdminUserModel(
            id=user_id,
            username=f"user_{user_id.hex[:6]}",
            email=f"u_{user_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("Test@1234"),
            role="admin",
        )
        db_session.add(user)
        await db_session.flush()

        token = create_access_token(str(user.id), {"role": "admin"})

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            headers = {"Authorization": f"Bearer {token}"}

            # Stats
            stats_res = await client.get("/api/v1/admin/kb/stats", headers=headers)
            assert stats_res.status_code == 200
            sdata = stats_res.json()
            assert "total_documents" in sdata
            assert "total_chunks" in sdata
            assert "knowledge_bases" in sdata

            # Categories
            cat_res = await client.get("/api/v1/admin/kb/categories", headers=headers)
            assert cat_res.status_code == 200
            cats = cat_res.json()
            assert isinstance(cats, list)
            assert len(cats) > 0
    finally:
        app.dependency_overrides.pop(get_db_session, None)


@pytest.mark.asyncio
async def test_admin_role_authorization_viewer(db_session):
    """Verify viewer cannot execute mutation operations."""
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        viewer_id = uuid.uuid4()
        viewer = AdminUserModel(
            id=viewer_id,
            username=f"viewer_{viewer_id.hex[:6]}",
            email=f"v_{viewer_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("ViewerPass@123"),
            role="viewer",
        )
        db_session.add(viewer)
        await db_session.flush()

        token = create_access_token(str(viewer.id), {"role": "viewer"})
        headers = {"Authorization": f"Bearer {token}"}

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Viewer CAN read documents
            res_read = await client.get("/api/v1/admin/kb/documents", headers=headers)
            assert res_read.status_code == 200

            # Viewer CANNOT create document (403 Forbidden)
            res_write = await client.post(
                "/api/v1/admin/kb/documents",
                headers=headers,
                json={"name": "Forbidden.md", "content": "# Test content for viewer test", "knowledge_base": "General"},
            )
            assert res_write.status_code == 403
    finally:
        app.dependency_overrides.pop(get_db_session, None)


@pytest.mark.asyncio
async def test_admin_audit_logs(db_session):
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        admin_id = uuid.uuid4()
        admin = AdminUserModel(
            id=admin_id,
            username=f"admin_{admin_id.hex[:6]}",
            email=f"a_{admin_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("AdminPass@123"),
            role="admin",
        )
        db_session.add(admin)

        audit_log = AdminAuditLogModel(
            id=uuid.uuid4(),
            user_id=admin_id,
            username=admin.username,
            action="document.create",
            target_type="document",
            target_id="test_doc.md",
            details={"status": "success"},
        )
        db_session.add(audit_log)
        await db_session.flush()

        token = create_access_token(str(admin.id), {"role": "admin"})
        headers = {"Authorization": f"Bearer {token}"}

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.get("/api/v1/admin/audit-logs", headers=headers)
            assert res.status_code == 200
            data = res.json()
            assert data["total"] >= 1
            assert any(item["action"] == "document.create" for item in data["items"])
    finally:
        app.dependency_overrides.pop(get_db_session, None)


@pytest.mark.asyncio
async def test_admin_conversations_api(db_session):
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        admin_id = uuid.uuid4()
        admin = AdminUserModel(
            id=admin_id,
            username=f"admin_{admin_id.hex[:6]}",
            email=f"a_{admin_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("AdminPass@123"),
            role="admin",
        )
        db_session.add(admin)

        conv_id = uuid.uuid4()
        session_id = f"test_sess_{conv_id.hex[:8]}"
        conv = ConversationModel(
            id=conv_id,
            session_id=session_id,
            contact_id="TEST_CONTACT_123",
            current_state="IDLE",
            current_topic="Services Inquiry",
            summary="User asked about services",
        )
        db_session.add(conv)

        from datetime import datetime, timezone, timedelta
        msg1 = MessageModel(
            id=uuid.uuid4(),
            conversation_id=conv_id,
            role="user",
            content="Hello Ivan, what services do you provide?",
            created_at=datetime.now(timezone.utc) - timedelta(seconds=10),
        )
        msg2 = MessageModel(
            id=uuid.uuid4(),
            conversation_id=conv_id,
            role="assistant",
            content="Hello! Nav Thethi provides executive AI advisory and strategic consulting.",
            created_at=datetime.now(timezone.utc),
        )
        db_session.add_all([msg1, msg2])
        await db_session.flush()

        token = create_access_token(str(admin.id), {"role": "admin"})
        headers = {"Authorization": f"Bearer {token}"}

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. List conversations
            res = await client.get("/api/v1/admin/conversations", headers=headers)
            assert res.status_code == 200
            data = res.json()
            assert data["total"] >= 1
            item = next((c for c in data["items"] if c["session_id"] == session_id), None)
            assert item is not None
            assert item["contact_id"] == "TEST_CONTACT_123"
            assert item["message_count"] == 2
            assert "Hello!" in item["latest_message"]

            # 2. Filter by search
            search_res = await client.get(f"/api/v1/admin/conversations?search={session_id}", headers=headers)
            assert search_res.status_code == 200
            assert search_res.json()["total"] == 1

            # 3. Get single conversation detail
            detail_res = await client.get(f"/api/v1/admin/conversations/{conv_id}", headers=headers)
            assert detail_res.status_code == 200
            detail = detail_res.json()
            assert detail["session_id"] == session_id
            assert len(detail["messages"]) == 2
            assert detail["messages"][0]["role"] == "user"
            assert detail["messages"][1]["role"] == "assistant"

            # 4. Delete conversation
            del_res = await client.delete(f"/api/v1/admin/conversations/{conv_id}", headers=headers)
            assert del_res.status_code == 200
            assert del_res.json()["success"] is True

            # 5. Verify 404 after delete
            get_del_res = await client.get(f"/api/v1/admin/conversations/{conv_id}", headers=headers)
            assert get_del_res.status_code == 404
    finally:
        app.dependency_overrides.pop(get_db_session, None)


@pytest.mark.asyncio
async def test_admin_conversations_deterministic_ordering_with_tied_timestamps(db_session):
    """
    Regression test: When user and assistant messages have the exact same created_at
    timestamp (e.g. persisted within the same database transaction), the admin
    latest_message query deterministically picks the assistant response.
    """
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        admin_id = uuid.uuid4()
        admin = AdminUserModel(
            id=admin_id,
            username=f"adm_tie_{admin_id.hex[:6]}",
            email=f"adm_tie_{admin_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("AdminPass@123"),
            role="admin",
        )
        db_session.add(admin)

        conv_id = uuid.uuid4()
        session_id = f"tie_sess_{conv_id.hex[:8]}"
        conv = ConversationModel(
            id=conv_id,
            session_id=session_id,
            current_state="IDLE",
            current_topic="Tied Timestamp Test",
            summary="Testing deterministic ordering",
        )
        db_session.add(conv)

        from datetime import datetime, timezone
        tied_time = datetime(2026, 10, 15, 12, 0, 0, tzinfo=timezone.utc)

        # Both user and assistant messages have the exact same created_at
        user_msg = MessageModel(
            id=uuid.uuid4(),
            conversation_id=conv_id,
            role="user",
            content="User prompt tied timestamp.",
            created_at=tied_time,
        )
        assistant_msg = MessageModel(
            id=uuid.uuid4(),
            conversation_id=conv_id,
            role="assistant",
            content="Deterministic assistant reply that should be selected as latest.",
            created_at=tied_time,
        )
        db_session.add_all([user_msg, assistant_msg])
        await db_session.flush()

        token = create_access_token(str(admin.id), {"role": "admin"})
        headers = {"Authorization": f"Bearer {token}"}

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.get(f"/api/v1/admin/conversations?search={session_id}", headers=headers)
            assert res.status_code == 200
            data = res.json()
            assert data["total"] == 1
            item = data["items"][0]
            assert item["session_id"] == session_id
            # Assistant reply must be chosen over the user prompt
            assert "Deterministic assistant reply" in item["latest_message"]
    finally:
        app.dependency_overrides.pop(get_db_session, None)


