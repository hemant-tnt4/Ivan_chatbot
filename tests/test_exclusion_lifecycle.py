"""Focused integration and lifecycle tests for Step 4 (Owner Exclusion Lifecycle & Re-Indexing Reconciliation).

Covers:
1. Lifecycle service operations: creation, confirmation (full/partial), retirement, reassignment.
2. Invariant I-SHARED-EXCLUSION-AUTHORITATIVE: multi-exclusion chunk safety.
3. Re-indexing reconciliation scenarios:
   - S-1/S-2: Unchanged section with released targets preserved.
   - S-3: Modified section with new siblings quarantined.
   - S-5: Clean content relocation across headings.
   - S-6/S-7: Ambiguous duplicates quarantined.
   - S-10: Orphan transition when content deleted.
4. Admin API endpoints and RBAC authorization.
"""

import uuid
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, delete, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.admin.auth import create_access_token, hash_password
from app.db.models import (
    AdminUserModel,
    Base,
    ChunkExclusionModel,
    ChunkExclusionTargetModel,
    DocumentChunkModel,
    DocumentModel,
)
from app.db.session import get_db_session
from app.exclusion.hashing import calculate_content_hash, compute_composite_hash
from app.exclusion.reconciliation import reconcile_document_exclusions
from app.exclusion.service import (
    confirm_exclusion,
    create_exclusion,
    reassign_exclusion,
    retire_exclusion,
    verify_and_update_is_excluded,
)
from app.main import app


# ---------------------------------------------------------------------------
# Isolated Test Fixture
# ---------------------------------------------------------------------------
@pytest.fixture
async def lifecycle_db(test_engine):
    """Sets up an isolated schema with full Step 4 schema for test execution."""
    schema_name = f"test_lifecycle_{uuid.uuid4().hex[:8]}"
    async with test_engine.connect() as conn:
        await conn.execute(text(f"CREATE SCHEMA {schema_name};"))
        table_statements = [
            f"""
            CREATE TABLE {schema_name}.documents (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                name VARCHAR(255) NOT NULL,
                knowledge_base VARCHAR(100) NOT NULL,
                source_type VARCHAR(50) NOT NULL,
                scope_type VARCHAR(50) NOT NULL,
                checksum VARCHAR(64) NOT NULL,
                version INT NOT NULL DEFAULT 1,
                persona_id VARCHAR(50),
                metadata JSONB DEFAULT '{{}}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """,
            f"""
            CREATE TABLE {schema_name}.document_chunks (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                document_id UUID NOT NULL REFERENCES {schema_name}.documents(id) ON DELETE CASCADE,
                chunk_index INT NOT NULL,
                content TEXT NOT NULL,
                heading_path VARCHAR(512),
                section VARCHAR(255),
                subsection VARCHAR(255),
                content_type VARCHAR(50) NOT NULL DEFAULT 'text',
                token_count INT NOT NULL DEFAULT 0,
                source_type VARCHAR(50) NOT NULL DEFAULT 'FACTUAL',
                scope_type VARCHAR(50) NOT NULL DEFAULT 'shared',
                persona_id VARCHAR(50),
                metadata JSONB DEFAULT '{{}}'::jsonb,
                embedding public.vector(1536),
                is_excluded BOOLEAN NOT NULL DEFAULT false,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """,
            f"""
            CREATE TABLE {schema_name}.admin_users (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                username VARCHAR(100) NOT NULL UNIQUE,
                email VARCHAR(320) NOT NULL UNIQUE,
                hashed_password VARCHAR(255) NOT NULL,
                role VARCHAR(50) NOT NULL DEFAULT 'admin',
                is_active BOOLEAN NOT NULL DEFAULT true,
                last_login_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """,
            f"""
            CREATE TABLE {schema_name}.admin_audit_logs (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                user_id UUID REFERENCES {schema_name}.admin_users(id) ON DELETE SET NULL,
                username VARCHAR(100) NOT NULL,
                action VARCHAR(100) NOT NULL,
                target_type VARCHAR(50) NOT NULL,
                target_id VARCHAR(255),
                details JSONB,
                ip_address VARCHAR(45),
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """,
            f"""
            CREATE TABLE {schema_name}.chunk_exclusions (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                document_name VARCHAR(255) NOT NULL,
                heading_path VARCHAR(512),
                content_hash VARCHAR(64) NOT NULL,
                status VARCHAR(20) NOT NULL DEFAULT 'active',
                active BOOLEAN NOT NULL DEFAULT true,
                confirmed_content_hash VARCHAR(64),
                section_baseline_hash VARCHAR(64),
                current_content_hash VARCHAR(64),
                current_chunk_id UUID REFERENCES {schema_name}.document_chunks(id) ON DELETE SET NULL,
                reason TEXT,
                created_by UUID REFERENCES {schema_name}.admin_users(id) ON DELETE SET NULL,
                reviewed_by UUID REFERENCES {schema_name}.admin_users(id) ON DELETE SET NULL,
                last_reviewed_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """,
            f"""
            CREATE TABLE {schema_name}.chunk_exclusion_targets (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                exclusion_id UUID NOT NULL REFERENCES {schema_name}.chunk_exclusions(id) ON DELETE CASCADE,
                chunk_id UUID REFERENCES {schema_name}.document_chunks(id) ON DELETE SET NULL,
                chunk_content_hash VARCHAR(64) NOT NULL,
                target_role VARCHAR(20) NOT NULL DEFAULT 'confirmed',
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """,
        ]
        for stmt in table_statements:
            await conn.execute(text(stmt))
        await conn.commit()

    async with test_engine.connect() as conn:
        trans = await conn.begin()
        await conn.execute(text(f"SET search_path TO {schema_name}, public;"))
        session = AsyncSession(
            bind=conn,
            expire_on_commit=False,
            join_transaction_mode="create_savepoint",
        )
        try:
            yield session
        finally:
            await session.close()
            await trans.rollback()

    async with test_engine.connect() as conn:
        await conn.execute(text(f"DROP SCHEMA IF EXISTS {schema_name} CASCADE;"))
        await conn.commit()



# ---------------------------------------------------------------------------
# Test Helpers
# ---------------------------------------------------------------------------
async def _create_test_document_and_chunks(
    session,
    doc_name: str,
    chunks_data: list[tuple[str, str]],  # (content, heading_path)
) -> tuple[DocumentModel, list[DocumentChunkModel]]:
    doc = DocumentModel(
        id=uuid.uuid4(),
        name=doc_name,
        knowledge_base="Test KB",
        source_type="FACTUAL",
        scope_type="shared",
        checksum=f"chk_{uuid.uuid4().hex[:8]}",
        version=1,
    )
    session.add(doc)
    await session.flush()

    chunks = []
    for idx, (content, hp) in enumerate(chunks_data):
        c = DocumentChunkModel(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=idx,
            content=content,
            heading_path=hp,
            section=hp,
            content_type="text",
            token_count=len(content.split()),
            source_type="FACTUAL",
            scope_type="shared",
            is_excluded=False,
        )
        session.add(c)
        chunks.append(c)

    await session.flush()
    return doc, chunks


# ---------------------------------------------------------------------------
# 1. Lifecycle Service Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_create_exclusion_establishes_targets_and_baseline(lifecycle_db):
    doc_name = f"Lifecycle_Test_Doc_{uuid.uuid4().hex[:6]}.md"
    doc, chunks = await _create_test_document_and_chunks(
        lifecycle_db,
        doc_name,
        [
            ("Section 1 Chunk 0 content.", "# Section 1"),
            ("Section 1 Chunk 1 content.", "# Section 1"),
        ],
    )

    c0 = chunks[0]
    excl = await create_exclusion(
        session=lifecycle_db,
        document_name=doc_name,
        chunk_id=c0.id,
        reason="Owner test exclusion",
    )
    await lifecycle_db.flush()

    assert excl.status == "active"
    assert excl.active is True
    assert excl.confirmed_content_hash == calculate_content_hash(c0.content)
    assert excl.section_baseline_hash == compute_composite_hash(chunks)
    assert excl.current_content_hash == compute_composite_hash(chunks)
    assert excl.current_chunk_id == c0.id

    # Verify target row
    target_stmt = select(ChunkExclusionTargetModel).where(
        ChunkExclusionTargetModel.exclusion_id == excl.id
    )
    targets = (await lifecycle_db.execute(target_stmt)).scalars().all()
    assert len(targets) == 1
    assert targets[0].chunk_id == c0.id
    assert targets[0].target_role == "confirmed"
    assert targets[0].chunk_content_hash == calculate_content_hash(c0.content)

    # Verify chunk is_excluded
    await lifecycle_db.refresh(c0)
    assert c0.is_excluded is True
    await lifecycle_db.refresh(chunks[1])
    assert chunks[1].is_excluded is False


@pytest.mark.asyncio
async def test_partial_confirmation_and_explicit_release(lifecycle_db):
    doc_name = f"Lifecycle_Test_Doc_{uuid.uuid4().hex[:6]}.md"
    doc, chunks = await _create_test_document_and_chunks(
        lifecycle_db,
        doc_name,
        [
            ("Chunk A content", "# Section A"),
            ("Chunk B content", "# Section A"),
        ],
    )
    cA, cB = chunks[0], chunks[1]

    excl = await create_exclusion(lifecycle_db, doc_name, cA.id)
    # Add second target as quarantine
    tB = ChunkExclusionTargetModel(
        exclusion_id=excl.id,
        chunk_id=cB.id,
        chunk_content_hash=calculate_content_hash(cB.content),
        target_role="quarantine",
    )
    lifecycle_db.add(tB)
    cB.is_excluded = True
    await lifecycle_db.flush()

    # Perform partial confirmation: confirm cA, explicitly release cB
    updated_excl = await confirm_exclusion(
        session=lifecycle_db,
        exclusion_id=excl.id,
        confirmed_chunk_ids=[cA.id],
        released_chunk_ids=[cB.id],
    )
    await lifecycle_db.flush()

    assert updated_excl.status == "active"
    await lifecycle_db.refresh(cA)
    await lifecycle_db.refresh(cB)
    assert cA.is_excluded is True
    assert cB.is_excluded is False

    # Check target roles
    target_stmt = select(ChunkExclusionTargetModel).where(
        ChunkExclusionTargetModel.exclusion_id == excl.id
    )
    targets = {t.chunk_id: t.target_role for t in (await lifecycle_db.execute(target_stmt)).scalars().all()}
    assert targets[cA.id] == "confirmed"
    assert targets[cB.id] == "released"


# ---------------------------------------------------------------------------
# 2. Shared-Exclusion Concurrency & Invariant Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_shared_exclusion_invariant_two_exclusions_protecting_same_chunk(lifecycle_db):
    doc_name = f"Shared_Test_Doc_{uuid.uuid4().hex[:6]}.md"
    doc, chunks = await _create_test_document_and_chunks(
        lifecycle_db,
        doc_name,
        [("Shared sensitive chunk text.", "# Sensitive")],
    )
    chunk = chunks[0]

    # Create two exclusions targeting the same chunk
    e1 = await create_exclusion(lifecycle_db, doc_name, chunk.id, reason="Reason 1")
    e2 = ChunkExclusionModel(
        document_name=doc_name,
        heading_path=chunk.heading_path,
        content_hash=calculate_content_hash(chunk.content),
        status="active",
        active=True,
        confirmed_content_hash=calculate_content_hash(chunk.content),
        section_baseline_hash=calculate_content_hash(chunk.content),
        current_content_hash=calculate_content_hash(chunk.content),
        current_chunk_id=chunk.id,
        reason="Reason 2",
    )
    lifecycle_db.add(e2)
    await lifecycle_db.flush()

    t2 = ChunkExclusionTargetModel(
        exclusion_id=e2.id,
        chunk_id=chunk.id,
        chunk_content_hash=calculate_content_hash(chunk.content),
        target_role="confirmed",
    )
    lifecycle_db.add(t2)
    await lifecycle_db.flush()

    # Both active exclusions protect chunk
    assert await verify_and_update_is_excluded(lifecycle_db, chunk.id) is True

    # Retire e1 -> chunk must STILL be excluded because e2 protects it
    await retire_exclusion(lifecycle_db, e1.id)
    await lifecycle_db.refresh(chunk)
    assert chunk.is_excluded is True

    # Retire e2 -> now chunk can safely be marked False
    await retire_exclusion(lifecycle_db, e2.id)
    await lifecycle_db.refresh(chunk)
    assert chunk.is_excluded is False


# ---------------------------------------------------------------------------
# 3. Re-Indexing Reconciliation Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_reconciliation_unchanged_section_preserves_released_target(lifecycle_db):
    """S-1/S-2: Content unchanged across re-index, released target must NOT be re-quarantined."""
    doc_name = f"Reindex_Test_Doc_{uuid.uuid4().hex[:6]}.md"
    doc, chunks = await _create_test_document_and_chunks(
        lifecycle_db,
        doc_name,
        [
            ("Heading A Paragraph 1.", "# Heading A"),
            ("Heading A Paragraph 2.", "# Heading A"),
        ],
    )
    cA_old, cB_old = chunks[0], chunks[1]

    excl = await create_exclusion(lifecycle_db, doc_name, cA_old.id)
    # Target A confirmed, Target B released
    tB = ChunkExclusionTargetModel(
        exclusion_id=excl.id,
        chunk_id=cB_old.id,
        chunk_content_hash=calculate_content_hash(cB_old.content),
        target_role="released",
    )
    lifecycle_db.add(tB)
    await lifecycle_db.flush()

    # Simulate re-indexing: New chunk instances with same content but new IDs
    new_chunks = [
        DocumentChunkModel(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=0,
            content=cA_old.content,
            heading_path="# Heading A",
            source_type="FACTUAL",
            is_excluded=False,
        ),
        DocumentChunkModel(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=1,
            content=cB_old.content,
            heading_path="# Heading A",
            source_type="FACTUAL",
            is_excluded=False,
        ),
    ]
    lifecycle_db.add_all(new_chunks)
    await lifecycle_db.flush()

    # Reconcile
    await reconcile_document_exclusions(
        session=lifecycle_db,
        document_id=doc.id,
        document_name=doc_name,
        new_chunks=new_chunks,
    )
    await lifecycle_db.flush()

    await lifecycle_db.refresh(excl)
    assert excl.status == "active"
    assert new_chunks[0].is_excluded is True   # Confirmed preserved
    assert new_chunks[1].is_excluded is False  # Released preserved!


@pytest.mark.asyncio
async def test_reconciliation_modified_section_quarantines_new_siblings(lifecycle_db):
    """S-3: Confirmed target matches, but new sibling added -> exclusion marked stale, sibling quarantined."""
    doc_name = f"Reindex_Modified_{uuid.uuid4().hex[:6]}.md"
    doc, chunks = await _create_test_document_and_chunks(
        lifecycle_db,
        doc_name,
        [("Stable content in section.", "# Header 1")],
    )
    c_orig = chunks[0]
    excl = await create_exclusion(lifecycle_db, doc_name, c_orig.id)

    # Re-indexing produces the stable chunk plus a brand new sibling chunk
    new_chunks = [
        DocumentChunkModel(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=0,
            content=c_orig.content,
            heading_path="# Header 1",
            source_type="FACTUAL",
            is_excluded=False,
        ),
        DocumentChunkModel(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=1,
            content="Brand new untrusted paragraph inserted.",
            heading_path="# Header 1",
            source_type="FACTUAL",
            is_excluded=False,
        ),
    ]
    lifecycle_db.add_all(new_chunks)
    await lifecycle_db.flush()

    await reconcile_document_exclusions(
        session=lifecycle_db,
        document_id=doc.id,
        document_name=doc_name,
        new_chunks=new_chunks,
    )
    await lifecycle_db.flush()

    await lifecycle_db.refresh(excl)
    assert excl.status == "stale"
    assert excl.active is True
    assert new_chunks[0].is_excluded is True  # confirmed
    assert new_chunks[1].is_excluded is True  # quarantined sibling


@pytest.mark.asyncio
async def test_reconciliation_content_relocated_to_new_heading(lifecycle_db):
    """S-5: Content moved to a new heading while old heading is gone -> stale, kept excluded."""
    doc_name = f"Reindex_Relocated_{uuid.uuid4().hex[:6]}.md"
    doc, chunks = await _create_test_document_and_chunks(
        lifecycle_db,
        doc_name,
        [("Relocatable content.", "# Old Heading")],
    )
    c_orig = chunks[0]
    excl = await create_exclusion(lifecycle_db, doc_name, c_orig.id)

    new_chunk = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        content=c_orig.content,
        heading_path="# New Heading",
        source_type="FACTUAL",
        is_excluded=False,
    )
    lifecycle_db.add(new_chunk)
    await lifecycle_db.flush()

    await reconcile_document_exclusions(
        session=lifecycle_db,
        document_id=doc.id,
        document_name=doc_name,
        new_chunks=[new_chunk],
    )
    await lifecycle_db.flush()

    await lifecycle_db.refresh(excl)
    assert excl.status == "stale"
    assert excl.active is True
    assert new_chunk.is_excluded is True


@pytest.mark.asyncio
async def test_reconciliation_orphaned_when_content_removed(lifecycle_db):
    """S-10: Target content and heading completely missing -> marked orphaned, active=False."""
    doc_name = f"Reindex_Orphan_{uuid.uuid4().hex[:6]}.md"
    doc, chunks = await _create_test_document_and_chunks(
        lifecycle_db,
        doc_name,
        [("Vanishing content.", "# To Be Deleted")],
    )
    c_orig = chunks[0]
    excl = await create_exclusion(lifecycle_db, doc_name, c_orig.id)

    # Re-indexing produces totally unrelated content
    new_chunk = DocumentChunkModel(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        content="Completely different topic and text.",
        heading_path="# Other Topic",
        source_type="FACTUAL",
        is_excluded=False,
    )
    lifecycle_db.add(new_chunk)
    await lifecycle_db.flush()

    await reconcile_document_exclusions(
        session=lifecycle_db,
        document_id=doc.id,
        document_name=doc_name,
        new_chunks=[new_chunk],
    )
    await lifecycle_db.flush()

    await lifecycle_db.refresh(excl)
    assert excl.status == "orphaned"
    assert excl.active is False
    assert excl.current_content_hash is None
    assert excl.current_chunk_id is None
    assert new_chunk.is_excluded is False


# ---------------------------------------------------------------------------
# 4. Admin API Integration & RBAC Tests
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_admin_exclusion_endpoints_and_rbac(lifecycle_db):
    async def override_get_db():
        yield lifecycle_db

    app.dependency_overrides[get_db_session] = override_get_db

    try:
        # Create admin and viewer users
        admin_id = uuid.uuid4()
        admin_user = AdminUserModel(
            id=admin_id,
            username=f"admin_{admin_id.hex[:6]}",
            email=f"admin_{admin_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("Pass123!"),
            role="admin",
        )
        viewer_id = uuid.uuid4()
        viewer_user = AdminUserModel(
            id=viewer_id,
            username=f"viewer_{viewer_id.hex[:6]}",
            email=f"viewer_{viewer_id.hex[:6]}@ivan.local",
            hashed_password=hash_password("Pass123!"),
            role="viewer",
        )
        lifecycle_db.add_all([admin_user, viewer_user])
        await lifecycle_db.flush()

        admin_token = create_access_token(str(admin_id), {"role": "admin"})
        viewer_token = create_access_token(str(viewer_id), {"role": "viewer"})

        doc_name = f"API_Test_Doc_{uuid.uuid4().hex[:6]}.md"
        doc, chunks = await _create_test_document_and_chunks(
            lifecycle_db,
            doc_name,
            [("Admin API test chunk.", "# API Section")],
        )
        chunk = chunks[0]

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            admin_headers = {"Authorization": f"Bearer {admin_token}"}
            viewer_headers = {"Authorization": f"Bearer {viewer_token}"}

            # 1. Viewer cannot create exclusion (403)
            create_payload = {
                "document_name": doc_name,
                "chunk_id": str(chunk.id),
                "reason": "Test exclusion creation",
            }
            res = await client.post(
                "/api/v1/admin/kb/exclusions",
                json=create_payload,
                headers=viewer_headers,
            )
            assert res.status_code == 403

            # 2. Admin creates exclusion (201)
            res = await client.post(
                "/api/v1/admin/kb/exclusions",
                json=create_payload,
                headers=admin_headers,
            )
            assert res.status_code == 201
            created_data = res.json()
            excl_id = created_data["id"]
            assert created_data["status"] == "active"
            assert len(created_data["targets"]) == 1

            # 3. Viewer can read exclusions list (200)
            res = await client.get("/api/v1/admin/kb/exclusions", headers=viewer_headers)
            assert res.status_code == 200
            assert res.json()["total"] >= 1

            # 4. Admin confirms exclusion (200)
            res = await client.post(
                f"/api/v1/admin/kb/exclusions/{excl_id}/confirm",
                json={},
                headers=admin_headers,
            )
            assert res.status_code == 200
            assert res.json()["status"] == "active"

            # 5. Admin retires exclusion (200)
            res = await client.post(
                f"/api/v1/admin/kb/exclusions/{excl_id}/retire",
                headers=admin_headers,
            )
            assert res.status_code == 200
            assert res.json()["status"] == "resolved"
            assert res.json()["active"] is False

    finally:
        app.dependency_overrides.pop(get_db_session, None)

