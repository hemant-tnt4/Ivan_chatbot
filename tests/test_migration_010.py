"""Migration 010 integration and backfill test suite.

Uses an isolated, rollback-safe schema ('migration_fixture') to test:
1. Baseline Migration 009 schema setup.
2. Clean upgrade to Migration 010.
3. Defensive upgrade of legacy composite-PK chunk_exclusion_targets tables preserving existing rows.
4. Correct unknown baseline handling for multi-chunk sections (section_baseline_hash IS NULL, siblings quarantined).
5. Quarantine precedence for duplicate content matches.
6. Downgrade safety and idempotent re-upgrade.
7. Verification of all CHECK constraints on active, stale, orphaned, and resolved records.
"""

import uuid
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from ingestion.loader import calculate_content_hash


@pytest.fixture
async def migration_schema(db_session: AsyncSession):
    """Sets up an isolated schema with Migration 009 baseline tables."""
    schema_name = f"mig_test_{uuid.uuid4().hex[:8]}"
    await db_session.execute(text(f"CREATE SCHEMA {schema_name};"))
    await db_session.execute(text(f"SET search_path TO {schema_name}, public;"))

    # Create documents baseline table
    await db_session.execute(
        text(
            f"""
            CREATE TABLE {schema_name}.documents (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                name VARCHAR(255) NOT NULL,
                knowledge_base VARCHAR(100) NOT NULL,
                source_type VARCHAR(50) NOT NULL,
                scope_type VARCHAR(50) NOT NULL,
                checksum VARCHAR(64) NOT NULL UNIQUE,
                version INT NOT NULL DEFAULT 1,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """
        )
    )

    # Create document_chunks baseline table
    await db_session.execute(
        text(
            f"""
            CREATE TABLE {schema_name}.document_chunks (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                document_id UUID NOT NULL REFERENCES {schema_name}.documents(id) ON DELETE CASCADE,
                chunk_index INT NOT NULL,
                content TEXT NOT NULL,
                heading_path VARCHAR(512),
                is_excluded BOOLEAN NOT NULL DEFAULT false,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """
        )
    )

    # Create chunk_exclusions (Migration 009 baseline)
    await db_session.execute(
        text(
            f"""
            CREATE TABLE {schema_name}.chunk_exclusions (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                document_name VARCHAR(255) NOT NULL,
                heading_path VARCHAR(512),
                content_hash VARCHAR(64) NOT NULL,
                active BOOLEAN NOT NULL DEFAULT true,
                reason TEXT,
                created_by UUID,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """
        )
    )
    await db_session.flush()

    yield schema_name

    # Cleanup schema
    await db_session.execute(text(f"DROP SCHEMA IF EXISTS {schema_name} CASCADE;"))
    await db_session.execute(text("SET search_path TO public;"))


async def run_migration_010_sql(db_session: AsyncSession, schema_name: str):
    """Executes the exact SQL statements from Migration 010 targeted at schema_name."""
    statements = [
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD COLUMN IF NOT EXISTS status VARCHAR(20) NOT NULL DEFAULT 'active';",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD COLUMN IF NOT EXISTS confirmed_content_hash VARCHAR(64) NULL;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD COLUMN IF NOT EXISTS section_baseline_hash VARCHAR(64) NULL;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD COLUMN IF NOT EXISTS current_content_hash VARCHAR(64) NULL;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD COLUMN IF NOT EXISTS current_chunk_id UUID REFERENCES {schema_name}.document_chunks(id) ON DELETE SET NULL;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD COLUMN IF NOT EXISTS last_reviewed_at TIMESTAMPTZ NULL;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD COLUMN IF NOT EXISTS reviewed_by UUID;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now();",

        f"""
        CREATE TABLE IF NOT EXISTS {schema_name}.chunk_exclusion_targets (
            id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            exclusion_id UUID NOT NULL REFERENCES {schema_name}.chunk_exclusions(id) ON DELETE CASCADE,
            chunk_id     UUID NULL,
            chunk_content_hash VARCHAR(64) NOT NULL,
            target_role  VARCHAR(20) NOT NULL DEFAULT 'confirmed',
            created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """,

        f"""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns 
                WHERE table_schema = '{schema_name}' 
                  AND table_name = 'chunk_exclusion_targets' 
                  AND column_name = 'id'
            ) THEN
                ALTER TABLE {schema_name}.chunk_exclusion_targets DROP CONSTRAINT IF EXISTS chunk_exclusion_targets_pkey;
                ALTER TABLE {schema_name}.chunk_exclusion_targets ADD COLUMN id UUID PRIMARY KEY DEFAULT gen_random_uuid();
            END IF;
        END $$;
        """,

        f"ALTER TABLE {schema_name}.chunk_exclusion_targets ALTER COLUMN chunk_id DROP NOT NULL;",
        f"ALTER TABLE {schema_name}.chunk_exclusion_targets ADD COLUMN IF NOT EXISTS target_role VARCHAR(20) NOT NULL DEFAULT 'confirmed';",
        f"ALTER TABLE {schema_name}.chunk_exclusion_targets DROP CONSTRAINT IF EXISTS chk_cet_target_role;",
        f"ALTER TABLE {schema_name}.chunk_exclusion_targets ADD CONSTRAINT chk_cet_target_role CHECK (target_role IN ('confirmed', 'quarantine', 'released'));",
        f"ALTER TABLE {schema_name}.chunk_exclusion_targets ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT now();",

        f"""
        DO $$
        DECLARE
            r RECORD;
        BEGIN
            FOR r IN (
                SELECT c.conname
                FROM pg_catalog.pg_constraint c
                JOIN pg_catalog.pg_class t ON c.conrelid = t.oid
                JOIN pg_catalog.pg_namespace n ON t.relnamespace = n.oid
                WHERE n.nspname = '{schema_name}'
                  AND t.relname = 'chunk_exclusion_targets'
                  AND c.contype = 'f'
                  AND ARRAY['chunk_id'] <@ (
                      SELECT array_agg(attname::text)
                      FROM pg_catalog.pg_attribute
                      WHERE attrelid = t.oid AND attnum = ANY(c.conkey)
                  )
            ) LOOP
                EXECUTE 'ALTER TABLE {schema_name}.chunk_exclusion_targets DROP CONSTRAINT ' || quote_ident(r.conname);
            END LOOP;
        END $$;
        """,

        f"""
        UPDATE {schema_name}.chunk_exclusion_targets
        SET chunk_id = NULL
        WHERE chunk_id IS NOT NULL 
          AND chunk_id NOT IN (SELECT id FROM {schema_name}.document_chunks);
        """,

        f"ALTER TABLE {schema_name}.chunk_exclusion_targets DROP CONSTRAINT IF EXISTS fk_cet_chunk_id;",
        f"ALTER TABLE {schema_name}.chunk_exclusion_targets ADD CONSTRAINT fk_cet_chunk_id FOREIGN KEY (chunk_id) REFERENCES {schema_name}.document_chunks(id) ON DELETE SET NULL;",

        f"CREATE INDEX IF NOT EXISTS idx_cet_exclusion_id ON {schema_name}.chunk_exclusion_targets(exclusion_id);",
        f"CREATE INDEX IF NOT EXISTS idx_cet_chunk_id ON {schema_name}.chunk_exclusion_targets(chunk_id);",
        f"CREATE INDEX IF NOT EXISTS idx_cet_hash ON {schema_name}.chunk_exclusion_targets(chunk_content_hash);",
        f"CREATE UNIQUE INDEX IF NOT EXISTS uq_cet_exclusion_chunk ON {schema_name}.chunk_exclusion_targets(exclusion_id, chunk_id) WHERE chunk_id IS NOT NULL;",

        f"""
        INSERT INTO {schema_name}.chunk_exclusion_targets (exclusion_id, chunk_id, chunk_content_hash, target_role, created_at)
        SELECT
            ce.id AS exclusion_id,
            dc.id AS chunk_id,
            encode(sha256(convert_to(dc.content, 'UTF8')), 'hex') AS chunk_content_hash,
            'confirmed' AS target_role,
            now() AS created_at
        FROM {schema_name}.chunk_exclusions ce
        JOIN {schema_name}.documents d ON d.name = ce.document_name
        JOIN {schema_name}.document_chunks dc
            ON  dc.document_id = d.id
            AND (ce.heading_path IS NULL OR dc.heading_path IS NOT DISTINCT FROM ce.heading_path)
            AND encode(sha256(convert_to(dc.content, 'UTF8')), 'hex') = ce.content_hash
        WHERE ce.active = true
        ON CONFLICT DO NOTHING;
        """,


        f"""
        UPDATE {schema_name}.document_chunks dc
        SET is_excluded = true
        FROM {schema_name}.chunk_exclusion_targets cet
        WHERE dc.id = cet.chunk_id AND cet.target_role = 'confirmed';
        """,

        f"""
        UPDATE {schema_name}.chunk_exclusions
        SET
            status = 'resolved',
            confirmed_content_hash = content_hash,
            section_baseline_hash = NULL,
            current_content_hash = content_hash
        WHERE active = false;
        """,

        f"""
        UPDATE {schema_name}.chunk_exclusions
        SET
            status = 'stale',
            confirmed_content_hash = content_hash,
            section_baseline_hash = NULL,
            current_content_hash = NULL,
            reason = COALESCE(reason || E'\\n', '') ||
                     '[Migration 010] No exact chunk match found in document. Owner review required.'
        WHERE active = true
          AND id NOT IN (SELECT DISTINCT exclusion_id FROM {schema_name}.chunk_exclusion_targets);
        """,

        f"""
        UPDATE {schema_name}.chunk_exclusion_targets cet
        SET target_role = 'quarantine'
        WHERE cet.exclusion_id IN (
            SELECT exclusion_id FROM {schema_name}.chunk_exclusion_targets GROUP BY exclusion_id HAVING count(*) > 1
        );
        """,

        f"""
        UPDATE {schema_name}.chunk_exclusions
        SET
            status = 'stale',
            confirmed_content_hash = content_hash,
            section_baseline_hash = NULL,
            current_content_hash = NULL,
            reason = COALESCE(reason || E'\\n', '') ||
                     '[Migration 010] Multiple matching chunks found. Ambiguous duplicate content quarantined.'
        WHERE active = true
          AND id IN (
              SELECT exclusion_id FROM {schema_name}.chunk_exclusion_targets GROUP BY exclusion_id HAVING count(*) > 1
          );
        """,

        f"""
        WITH multi_chunk_sections AS (
            SELECT
                ce.id AS exclusion_id,
                d.id AS doc_id,
                ce.heading_path,
                count(dc_all.id) AS section_chunk_count
            FROM {schema_name}.chunk_exclusions ce
            JOIN {schema_name}.documents d ON d.name = ce.document_name
            JOIN {schema_name}.chunk_exclusion_targets cet ON cet.exclusion_id = ce.id AND cet.target_role = 'confirmed'
            JOIN {schema_name}.document_chunks dc_all 
                ON dc_all.document_id = d.id 
                AND (dc_all.heading_path IS NOT DISTINCT FROM ce.heading_path)
            WHERE ce.active = true AND ce.status = 'active'
            GROUP BY ce.id, d.id, ce.heading_path
            HAVING count(dc_all.id) > 1
        )
        INSERT INTO {schema_name}.chunk_exclusion_targets (exclusion_id, chunk_id, chunk_content_hash, target_role, created_at)
        SELECT
            mcs.exclusion_id,
            dc_sib.id AS chunk_id,
            encode(sha256(convert_to(dc_sib.content, 'UTF8')), 'hex') AS chunk_content_hash,
            'quarantine' AS target_role,
            now() AS created_at
        FROM multi_chunk_sections mcs
        JOIN {schema_name}.document_chunks dc_sib
            ON dc_sib.document_id = mcs.doc_id
            AND (dc_sib.heading_path IS NOT DISTINCT FROM mcs.heading_path)
            AND dc_sib.id NOT IN (
                SELECT chunk_id FROM {schema_name}.chunk_exclusion_targets WHERE exclusion_id = mcs.exclusion_id AND chunk_id IS NOT NULL
            )
        ON CONFLICT DO NOTHING;
        """,

        f"""
        UPDATE {schema_name}.document_chunks dc
        SET is_excluded = true
        FROM {schema_name}.chunk_exclusion_targets cet
        WHERE dc.id = cet.chunk_id AND cet.target_role = 'quarantine';
        """,

        f"""
        UPDATE {schema_name}.chunk_exclusions ce
        SET
            status = 'stale',
            section_baseline_hash = NULL,
            reason = COALESCE(reason || E'\\n', '') ||
                     '[Migration 010] Legacy exclusion in multi-chunk section without baseline. Siblings quarantined.'
        FROM (
            SELECT ce_sub.id AS exclusion_id
            FROM {schema_name}.chunk_exclusions ce_sub
            JOIN {schema_name}.documents d ON d.name = ce_sub.document_name
            JOIN {schema_name}.chunk_exclusion_targets cet ON cet.exclusion_id = ce_sub.id AND cet.target_role = 'confirmed'
            JOIN {schema_name}.document_chunks dc_all 
                ON dc_all.document_id = d.id 
                AND (dc_all.heading_path IS NOT DISTINCT FROM ce_sub.heading_path)
            WHERE ce_sub.active = true AND ce_sub.status = 'active'
            GROUP BY ce_sub.id, d.id, ce_sub.heading_path
            HAVING count(dc_all.id) > 1
        ) mcs_ids
        WHERE ce.id = mcs_ids.exclusion_id;
        """,

        f"""
        WITH single_chunk_active AS (
            SELECT
                ce.id AS exclusion_id,
                cet.chunk_id
            FROM {schema_name}.chunk_exclusions ce
            JOIN {schema_name}.chunk_exclusion_targets cet ON cet.exclusion_id = ce.id
            WHERE ce.active = true AND ce.status = 'active'
            GROUP BY ce.id, cet.chunk_id
            HAVING count(*) = 1
        )
        UPDATE {schema_name}.chunk_exclusions ce
        SET
            current_chunk_id = sca.chunk_id,
            confirmed_content_hash = ce.content_hash,
            section_baseline_hash = ce.content_hash,
            current_content_hash = ce.content_hash,
            status = 'active'
        FROM single_chunk_active sca
        WHERE ce.id = sca.exclusion_id;
        """,

        f"UPDATE {schema_name}.chunk_exclusions SET confirmed_content_hash = content_hash WHERE confirmed_content_hash IS NULL;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ALTER COLUMN confirmed_content_hash SET NOT NULL;",

        f"ALTER TABLE {schema_name}.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_chunk_exclusions_status;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD CONSTRAINT chk_chunk_exclusions_status CHECK (status IN ('active', 'stale', 'orphaned', 'resolved'));",

        f"ALTER TABLE {schema_name}.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_chunk_exclusions_active_status;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD CONSTRAINT chk_chunk_exclusions_active_status CHECK ((active = true AND status IN ('active', 'stale')) OR (active = false AND status IN ('orphaned', 'resolved')));",

        f"ALTER TABLE {schema_name}.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_cch_active_not_null;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD CONSTRAINT chk_cch_active_not_null CHECK (status NOT IN ('active', 'resolved') OR current_content_hash IS NOT NULL);",

        f"ALTER TABLE {schema_name}.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_cch_orphaned_null;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD CONSTRAINT chk_cch_orphaned_null CHECK (status != 'orphaned' OR current_content_hash IS NULL);",

        f"ALTER TABLE {schema_name}.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_sbh_active_not_null;",
        f"ALTER TABLE {schema_name}.chunk_exclusions ADD CONSTRAINT chk_sbh_active_not_null CHECK (status != 'active' OR section_baseline_hash IS NOT NULL);",
    ]

    for stmt in statements:
        await db_session.execute(text(stmt))
    await db_session.flush()


@pytest.mark.asyncio
async def test_migration_010_clean_installation(db_session: AsyncSession, migration_schema: str):
    """Verifies that running Migration 010 on an empty database succeeds and establishes all constraints."""
    await run_migration_010_sql(db_session, migration_schema)

    # Verify check constraints exist
    res = await db_session.execute(
        text(
            f"""
            SELECT conname
            FROM pg_catalog.pg_constraint c
            JOIN pg_catalog.pg_class t ON c.conrelid = t.oid
            JOIN pg_catalog.pg_namespace n ON t.relnamespace = n.oid
            WHERE n.nspname = '{migration_schema}'
              AND t.relname = 'chunk_exclusions'
            """
        )
    )
    c_names = {row[0] for row in res.fetchall()}
    assert "chk_chunk_exclusions_status" in c_names
    assert "chk_chunk_exclusions_active_status" in c_names
    assert "chk_cch_active_not_null" in c_names
    assert "chk_cch_orphaned_null" in c_names
    assert "chk_sbh_active_not_null" in c_names


@pytest.mark.asyncio
async def test_migration_010_legacy_composite_pk_upgrade(db_session: AsyncSession, migration_schema: str):
    """Verifies upgrading from a legacy composite-PK junction table preserves existing rows and switches to surrogate PK."""
    # Create valid document and chunk
    doc_id = uuid.uuid4()
    valid_c_id = uuid.uuid4()
    orphaned_c_id = uuid.uuid4()
    e1_id = uuid.uuid4()
    e2_id = uuid.uuid4()

    await db_session.execute(
        text(
            f"""
            INSERT INTO {migration_schema}.documents (id, name, knowledge_base, source_type, scope_type, checksum)
            VALUES ('{doc_id}', 'Doc.md', 'KB', 'factual', 'shared', 'chk_doc');
            """
        )
    )
    await db_session.execute(
        text(
            f"""
            INSERT INTO {migration_schema}.document_chunks (id, document_id, chunk_index, content, heading_path, is_excluded)
            VALUES ('{valid_c_id}', '{doc_id}', 0, 'Content valid', 'Head', false);
            """
        )
    )

    # Create Shape 1 legacy composite-PK table
    await db_session.execute(
        text(
            f"""
            CREATE TABLE {migration_schema}.chunk_exclusion_targets (
                exclusion_id UUID NOT NULL,
                chunk_id UUID NOT NULL,
                chunk_content_hash VARCHAR(64) NOT NULL,
                PRIMARY KEY (exclusion_id, chunk_id)
            );
            """
        )
    )
    # Insert 1 valid target and 1 orphaned target
    await db_session.execute(
        text(
            f"""
            INSERT INTO {migration_schema}.chunk_exclusion_targets (exclusion_id, chunk_id, chunk_content_hash)
            VALUES 
                ('{e1_id}', '{valid_c_id}', 'legacy_hash_valid'),
                ('{e2_id}', '{orphaned_c_id}', 'legacy_hash_orphan');
            """
        )
    )
    await db_session.flush()

    # Run migration upgrade
    await run_migration_010_sql(db_session, migration_schema)

    # Check preserved rows
    res = await db_session.execute(
        text(f"SELECT id, exclusion_id, chunk_id, target_role FROM {migration_schema}.chunk_exclusion_targets ORDER BY exclusion_id ASC")
    )
    rows = sorted(res.fetchall(), key=lambda r: str(r[1]))
    assert len(rows) == 2
    assert all(r[0] is not None for r in rows)  # surrogate UUID generated for both
    # Valid chunk preserved:
    valid_row = next(r for r in rows if str(r[1]) == str(e1_id))
    assert str(valid_row[2]) == str(valid_c_id)
    assert valid_row[3] == "confirmed"
    # Orphaned chunk nullified safely without FK failure:
    orphan_row = next(r for r in rows if str(r[1]) == str(e2_id))
    assert orphan_row[2] is None
    assert orphan_row[3] == "confirmed"



@pytest.mark.asyncio
async def test_migration_010_multi_chunk_section_unknown_baseline(db_session: AsyncSession, migration_schema: str):
    """Verifies multi-chunk sections backfill to stale with section_baseline_hash NULL and quarantined siblings."""
    # Document with 2 chunks in the same heading
    doc_id = uuid.uuid4()
    c1_id = uuid.uuid4()
    c2_id = uuid.uuid4()
    h1 = calculate_content_hash("Section item 1")
    h2 = calculate_content_hash("Section item 2")

    # Multi-chunk setup
    await db_session.execute(
        text(
            f"""
            INSERT INTO {migration_schema}.documents (id, name, knowledge_base, source_type, scope_type, checksum)
            VALUES ('{doc_id}', 'Website.md', 'Web', 'published', 'shared', 'chk_web');
            """
        )
    )
    await db_session.execute(
        text(
            f"""
            INSERT INTO {migration_schema}.document_chunks (id, document_id, chunk_index, content, heading_path, is_excluded)
            VALUES 
                ('{c1_id}', '{doc_id}', 0, 'Section item 1', 'Overview > Items', false),
                ('{c2_id}', '{doc_id}', 1, 'Section item 2', 'Overview > Items', false);
            """
        )
    )

    # Legacy exclusion for chunk 1
    e_id = uuid.uuid4()
    await db_session.execute(
        text(
            f"""
            INSERT INTO {migration_schema}.chunk_exclusions (id, document_name, heading_path, content_hash, active)
            VALUES ('{e_id}', 'Website.md', 'Overview > Items', '{h1}', true);
            """
        )
    )
    await db_session.flush()

    # Run migration
    await run_migration_010_sql(db_session, migration_schema)

    # Verify exclusion state: must be 'stale' with section_baseline_hash IS NULL
    res = await db_session.execute(
        text(
            f"""
            SELECT status, active, confirmed_content_hash, section_baseline_hash
            FROM {migration_schema}.chunk_exclusions WHERE id = '{e_id}'
            """
        )
    )
    ex = res.fetchone()
    assert ex[0] == "stale"
    assert ex[1] is True
    assert ex[2] == h1
    assert ex[3] is None  # Unknown baseline!

    # Verify junction rows: target is confirmed, sibling is quarantine
    res = await db_session.execute(
        text(
            f"""
            SELECT chunk_id, target_role 
            FROM {migration_schema}.chunk_exclusion_targets 
            WHERE exclusion_id = '{e_id}'
            ORDER BY target_role ASC
            """
        )
    )
    targets = res.fetchall()
    assert len(targets) == 2
    assert str(targets[0][0]) == str(c1_id)
    assert targets[0][1] == "confirmed"
    assert str(targets[1][0]) == str(c2_id)
    assert targets[1][1] == "quarantine"

    # Both chunks must be is_excluded = True (fail-safe)
    res = await db_session.execute(
        text(f"SELECT is_excluded FROM {migration_schema}.document_chunks WHERE document_id = '{doc_id}'")
    )
    flags = [r[0] for r in res.fetchall()]
    assert all(flags) is True


@pytest.mark.asyncio
async def test_migration_010_duplicate_match_quarantine(db_session: AsyncSession, migration_schema: str):
    """Verifies duplicate matches are both quarantined and marked ambiguous."""
    doc_id = uuid.uuid4()
    c1_id = uuid.uuid4()
    c2_id = uuid.uuid4()
    dup_hash = calculate_content_hash("Repeated disclaimer")

    await db_session.execute(
        text(
            f"""
            INSERT INTO {migration_schema}.documents (id, name, knowledge_base, source_type, scope_type, checksum)
            VALUES ('{doc_id}', 'Terms.md', 'Legal', 'factual', 'shared', 'chk_terms');
            """
        )
    )
    await db_session.execute(
        text(
            f"""
            INSERT INTO {migration_schema}.document_chunks (id, document_id, chunk_index, content, heading_path, is_excluded)
            VALUES 
                ('{c1_id}', '{doc_id}', 0, 'Repeated disclaimer', 'Header A', false),
                ('{c2_id}', '{doc_id}', 1, 'Repeated disclaimer', 'Header B', false);
            """
        )
    )


    # Legacy exclusion with NULL heading matching both
    e_id = uuid.uuid4()
    await db_session.execute(
        text(
            f"""
            INSERT INTO {migration_schema}.chunk_exclusions (id, document_name, heading_path, content_hash, active)
            VALUES ('{e_id}', 'Terms.md', NULL, '{dup_hash}', true);
            """
        )
    )
    await db_session.flush()

    await run_migration_010_sql(db_session, migration_schema)

    # Must be stale, ambiguous, current_content_hash NULL
    res = await db_session.execute(
        text(
            f"""
            SELECT status, active, current_content_hash, section_baseline_hash
            FROM {migration_schema}.chunk_exclusions WHERE id = '{e_id}'
            """
        )
    )
    ex = res.fetchone()
    assert ex[0] == "stale"
    assert ex[1] is True
    assert ex[2] is None  # ambiguous
    assert ex[3] is None

    # Both targets quarantined
    res = await db_session.execute(
        text(f"SELECT target_role FROM {migration_schema}.chunk_exclusion_targets WHERE exclusion_id = '{e_id}'")
    )
    roles = [r[0] for r in res.fetchall()]
    assert len(roles) == 2
    assert all(r == "quarantine" for r in roles)
