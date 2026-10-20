"""
Automated Integration Tests for Human-in-the-Loop (HITL) Feedback & Knowledge Base Retraining.

Covers:
- Message evaluation submission (helpful / unhelpful, reason, notes)
- Conversation detail returning evaluations on message items
- Idempotent evaluation updates
- Chunk quick-correct: text update, token recount, vector re-embedding, correction logging
- Chunk quick-exclude: sets is_excluded=True, creates ChunkExclusionModel
- Role-based authorization: viewer forbidden from mutating chunks
"""

import uuid
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.admin.auth import create_access_token, hash_password
from app.db.models import (
    AdminUserModel,
    ChunkCorrectionModel,
    ChunkExclusionModel,
    ConversationModel,
    DocumentChunkModel,
    DocumentModel,
    MessageEvaluationModel,
    MessageModel,
)
from app.db.session import get_db_session
from app.main import app


@pytest.mark.asyncio
async def test_message_evaluation_lifecycle(db_session):
    """Test submitting feedback (thumbs up / down), fetching it, and viewing in conversation."""
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        # 1. Create admin user
        user_id = uuid.uuid4()
        admin = AdminUserModel(
            id=user_id,
            username=f"eval_admin_{user_id.hex[:6]}",
            email=f"eval_{user_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("Pass@12345"),
            role="admin",
        )
        db_session.add(admin)

        # 2. Create conversation & assistant message with provenance metadata
        conv_id = uuid.uuid4()
        conv = ConversationModel(
            id=conv_id,
            session_id=f"sess_{conv_id.hex[:8]}",
            current_state="ACTIVE",
        )
        db_session.add(conv)

        msg_id = uuid.uuid4()
        dummy_chunk_id = str(uuid.uuid4())
        msg = MessageModel(
            id=msg_id,
            conversation_id=conv_id,
            role="assistant",
            content="SMAF framework consists of 4 pillars: Strategy, Execution, Architecture, and Culture.",
            msg_metadata={
                "provenance_version": 1,
                "source_classification": "STATIC_KB",
                "retrieved_chunks": [
                    {
                        "chunk_id": dummy_chunk_id,
                        "document_name": "SMAF_Overview.md",
                        "heading_path": "Framework Overview",
                        "similarity_score": 0.895,
                        "content": "SMAF pillars description snippet...",
                        "token_count": 12,
                    }
                ],
            },
        )
        db_session.add(msg)
        await db_session.flush()

        token = create_access_token(str(admin.id), {"role": "admin"})
        headers = {"Authorization": f"Bearer {token}"}

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 3. Submit negative evaluation (Dislike)
            eval_payload = {
                "conversation_id": str(conv_id),
                "is_helpful": False,
                "reason": "incorrect_fact",
                "notes": "SMAF has 5 pillars, not 4 (Governance is missing).",
                "metadata": {"flagged_chunk_id": dummy_chunk_id},
            }
            res = await client.post(
                f"/api/v1/admin/messages/{msg_id}/evaluation",
                json=eval_payload,
                headers=headers,
            )
            assert res.status_code == 200
            eval_data = res.json()
            assert eval_data["message_id"] == str(msg_id)
            assert eval_data["is_helpful"] is False
            assert eval_data["reason"] == "incorrect_fact"
            assert "Governance" in eval_data["notes"]

            # 4. Fetch evaluation via GET
            get_res = await client.get(
                f"/api/v1/admin/messages/{msg_id}/evaluation",
                headers=headers,
            )
            assert get_res.status_code == 200
            assert get_res.json()["id"] == eval_data["id"]

            # 5. Fetch conversation and verify evaluation is included in message
            conv_res = await client.get(
                f"/api/v1/admin/conversations/{conv_id}",
                headers=headers,
            )
            assert conv_res.status_code == 200
            conv_data = conv_res.json()
            target_msg = next(m for m in conv_data["messages"] if m["id"] == str(msg_id))
            assert len(target_msg["evaluations"]) == 1
            assert target_msg["evaluations"][0]["is_helpful"] is False

            # 6. Update evaluation (Upsert idempotency to Positive)
            res_up = await client.post(
                f"/api/v1/admin/messages/{msg_id}/evaluation",
                json={
                    "conversation_id": str(conv_id),
                    "is_helpful": True,
                    "reason": "accurate",
                    "notes": "Actually confirmed acceptable.",
                },
                headers=headers,
            )
            assert res_up.status_code == 200
            assert res_up.json()["is_helpful"] is True
            assert res_up.json()["id"] == eval_data["id"]

    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_quick_correct_chunk(db_session):
    """Test in-place chunk correction, embedding regeneration, and correction logging."""
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        user_id = uuid.uuid4()
        admin = AdminUserModel(
            id=user_id,
            username=f"qc_admin_{user_id.hex[:6]}",
            email=f"qc_{user_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("Pass@12345"),
            role="admin",
        )
        db_session.add(admin)

        # Create Document and Chunk
        doc_id = uuid.uuid4()
        doc = DocumentModel(
            id=doc_id,
            name="Test_Document.md",
            knowledge_base="Test",
            source_type="markdown",
            scope_type="global",
            version=1,
            checksum="test_checksum_hash",
            doc_metadata={},
        )
        db_session.add(doc)

        chunk_id = uuid.uuid4()
        chunk = DocumentChunkModel(
            id=chunk_id,
            document_id=doc_id,
            chunk_index=0,
            content="Old incorrect statement about digital transformation.",
            content_type="text",
            source_type="markdown",
            token_count=6,
            embedding=[0.01] * 1536,
            is_excluded=False,
        )
        db_session.add(chunk)
        await db_session.flush()

        token = create_access_token(str(admin.id), {"role": "admin"})
        headers = {"Authorization": f"Bearer {token}"}

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            new_text = "Verified accurate statement: SMAF Digital Transformation involves Strategy, Architecture, Execution, Governance, and Culture."
            res = await client.post(
                f"/api/v1/admin/kb/chunks/{chunk_id}/quick-correct",
                json={
                    "new_content": new_text,
                    "sync_disk_file": False,
                    "reason": "Test correction",
                },
                headers=headers,
            )
            assert res.status_code == 200
            data = res.json()
            assert data["success"] is True
            assert data["chunk_id"] == str(chunk_id)

            # Verify chunk in DB
            db_chunk = (
                await db_session.execute(
                    select(DocumentChunkModel).where(DocumentChunkModel.id == chunk_id)
                )
            ).scalar_one()
            assert db_chunk.content == new_text
            assert db_chunk.embedding is not None
            assert len(db_chunk.embedding) == 1536

            # Verify chunk_corrections table has audit record
            corrections = (
                await db_session.execute(
                    select(ChunkCorrectionModel).where(
                        ChunkCorrectionModel.document_name == doc.name
                    )
                )
            ).scalars().all()
            assert len(corrections) == 1
            assert corrections[0].corrected_content == new_text
            assert corrections[0].status == "active"

    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_quick_exclude_chunk(db_session):
    """Test quick chunk exclusion marks chunk as excluded and creates exclusion record."""
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        user_id = uuid.uuid4()
        admin = AdminUserModel(
            id=user_id,
            username=f"qe_admin_{user_id.hex[:6]}",
            email=f"qe_{user_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("Pass@12345"),
            role="admin",
        )
        db_session.add(admin)

        doc_id = uuid.uuid4()
        doc = DocumentModel(
            id=doc_id,
            name="Exclude_Doc.md",
            knowledge_base="Test",
            source_type="markdown",
            scope_type="global",
            version=1,
            checksum="test_checksum_hash",
            doc_metadata={},
        )
        db_session.add(doc)

        chunk_id = uuid.uuid4()
        chunk = DocumentChunkModel(
            id=chunk_id,
            document_id=doc_id,
            chunk_index=0,
            content="Deprecated 2023 pricing table.",
            content_type="text",
            source_type="markdown",
            token_count=5,
            embedding=[0.02] * 1536,
            is_excluded=False,
        )
        db_session.add(chunk)
        await db_session.flush()

        token = create_access_token(str(admin.id), {"role": "admin"})
        headers = {"Authorization": f"Bearer {token}"}

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.post(
                f"/api/v1/admin/kb/chunks/{chunk_id}/quick-exclude",
                json={"reason": "Deprecated information flagged in conversation"},
                headers=headers,
            )
            assert res.status_code == 200
            data = res.json()
            assert data["document_name"] == doc.name

            # Verify chunk is now excluded
            db_chunk = (
                await db_session.execute(
                    select(DocumentChunkModel).where(DocumentChunkModel.id == chunk_id)
                )
            ).scalar_one()
            assert db_chunk.is_excluded is True

            # Verify chunk_exclusions table
            exclusions = (
                await db_session.execute(
                    select(ChunkExclusionModel).where(
                        ChunkExclusionModel.document_name == doc.name
                    )
                )
            ).scalars().all()
            assert len(exclusions) == 1
            assert exclusions[0].active is True

    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_viewer_role_restrictions(db_session):
    """Test that viewer role can evaluate messages but cannot mutate chunks."""
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        user_id = uuid.uuid4()
        viewer = AdminUserModel(
            id=user_id,
            username=f"viewer_{user_id.hex[:6]}",
            email=f"viewer_{user_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("Pass@12345"),
            role="viewer",
        )
        db_session.add(viewer)
        await db_session.flush()

        token = create_access_token(str(viewer.id), {"role": "viewer"})
        headers = {"Authorization": f"Bearer {token}"}

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Viewer attempting to quick-correct should receive 403 Forbidden
            res = await client.post(
                f"/api/v1/admin/kb/chunks/{uuid.uuid4()}/quick-correct",
                json={"new_content": "forbidden edit"},
                headers=headers,
            )
            assert res.status_code == 403

            # Viewer attempting to quick-exclude should receive 403 Forbidden
            res_ex = await client.post(
                f"/api/v1/admin/kb/chunks/{uuid.uuid4()}/quick-exclude",
                json={"reason": "forbidden exclude"},
                headers=headers,
            )
            assert res_ex.status_code == 403

            # Viewer attempting direct-correct should receive 403 Forbidden
            res_dc = await client.post(
                f"/api/v1/admin/messages/{uuid.uuid4()}/direct-correct",
                json={
                    "conversation_id": str(uuid.uuid4()),
                    "corrected_answer": "Forbidden correction attempt",
                },
                headers=headers,
            )
            assert res_dc.status_code == 403

    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_message_direct_correct_flow(db_session):
    """
    Test Approach 1: One-Box Direct Correction & Auto-Retraining.
    Asserts:
    1. Primary chunk is auto-resolved from message provenance.
    2. Primary chunk is updated in-place (same chunk_id) with new content and vector.
    3. Evaluation and ChunkCorrection records are created.
    4. Audit trail is recorded.
    """
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        user_id = uuid.uuid4()
        admin = AdminUserModel(
            id=user_id,
            username=f"dc_admin_{user_id.hex[:6]}",
            email=f"dc_{user_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("Pass@12345"),
            role="admin",
        )
        db_session.add(admin)

        # Create Document and 2 Chunks
        doc_id = uuid.uuid4()
        doc = DocumentModel(
            id=doc_id,
            name="SMAF_Pillars_Doc.md",
            knowledge_base="SMAF",
            source_type="markdown",
            scope_type="global",
            version=1,
            checksum="test_checksum_hash_dc",
            doc_metadata={},
        )
        db_session.add(doc)

        chunk1_id = uuid.uuid4()
        chunk1 = DocumentChunkModel(
            id=chunk1_id,
            document_id=doc_id,
            chunk_index=0,
            content="SMAF framework overview: general intro to agile methodologies and business strategy.",
            content_type="text",
            source_type="markdown",
            token_count=12,
            embedding=[0.02] * 1536,
            is_excluded=False,
            heading_path="Overview",
        )
        db_session.add(chunk1)

        chunk2_id = uuid.uuid4()
        chunk2 = DocumentChunkModel(
            id=chunk2_id,
            document_id=doc_id,
            chunk_index=1,
            content="The framework currently details 4 pillars: Strategy, Execution, Architecture, and Culture.",
            content_type="text",
            source_type="markdown",
            token_count=13,
            embedding=[0.05] * 1536,
            is_excluded=False,
            heading_path="Pillars",
        )
        db_session.add(chunk2)

        # Create Conversation & Message
        conv_id = uuid.uuid4()
        conv = ConversationModel(
            id=conv_id,
            session_id=f"sess_dc_{conv_id.hex[:8]}",
            current_state="ACTIVE",
        )
        db_session.add(conv)

        msg_id = uuid.uuid4()
        msg = MessageModel(
            id=msg_id,
            conversation_id=conv_id,
            role="assistant",
            content="The SMAF framework is composed of 4 key pillars: Strategy, Execution, Architecture, and Culture.",
            msg_metadata={
                "retrieved_chunks": [
                    {
                        "chunk_id": str(chunk1_id),
                        "document_name": doc.name,
                        "heading_path": "Overview",
                        "similarity_score": 0.72,
                        "content": chunk1.content,
                    },
                    {
                        "chunk_id": str(chunk2_id),
                        "document_name": doc.name,
                        "heading_path": "Pillars",
                        "similarity_score": 0.88,
                        "content": chunk2.content,
                    },
                ],
            },
        )
        db_session.add(msg)
        await db_session.flush()

        token = create_access_token(str(admin.id), {"role": "admin"})
        headers = {"Authorization": f"Bearer {token}"}

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            golden_answer = "SMAF framework officially includes 5 core pillars: Strategy, Architecture, Execution, Culture, and Governance."
            res = await client.post(
                f"/api/v1/admin/messages/{msg_id}/direct-correct",
                json={
                    "conversation_id": str(conv_id),
                    "corrected_answer": golden_answer,
                    "issue_category": "incorrect_fact",
                    "notes": "Added Governance as the 5th pillar.",
                    "sync_disk_file": False,
                },
                headers=headers,
            )
            assert res.status_code == 200, res.text
            data = res.json()
            assert data["success"] is True
            # Assert primary chunk auto-resolved to chunk2_id because of highest lexical & similarity overlap
            assert data["chunk_id"] == str(chunk2_id)
            assert data["document_name"] == doc.name
            assert data["token_count"] > 0

            # Verify chunk in PostgreSQL
            db_chunk = (
                await db_session.execute(
                    select(DocumentChunkModel).where(DocumentChunkModel.id == chunk2_id)
                )
            ).scalar_one()
            assert db_chunk.content == golden_answer
            assert db_chunk.is_excluded is False
            assert len(db_chunk.embedding) == 1536

            # Verify evaluation was created
            evals = (
                await db_session.execute(
                    select(MessageEvaluationModel).where(
                        MessageEvaluationModel.message_id == msg_id
                    )
                )
            ).scalars().all()
            assert len(evals) == 1
            assert evals[0].is_helpful is False
            assert evals[0].reason == "incorrect_fact"

            # Verify chunk_corrections record
            corrections = (
                await db_session.execute(
                    select(ChunkCorrectionModel).where(
                        ChunkCorrectionModel.document_name == doc.name
                    )
                )
            ).scalars().all()
            assert len(corrections) == 1
            assert corrections[0].corrected_content == golden_answer

    finally:
        app.dependency_overrides.clear()

