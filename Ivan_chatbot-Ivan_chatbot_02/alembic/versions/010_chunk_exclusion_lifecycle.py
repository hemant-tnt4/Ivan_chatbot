"""Add chunk exclusion lifecycle fields, targets junction table, and constraints.

Revision ID: 010_chunk_exclusion_lifecycle
Revises: 009_eval_and_chunk_exclusion
Create Date: 2026-10-15
"""

from alembic import op
import sqlalchemy as sa

revision = "010_chunk_exclusion_lifecycle"
down_revision = "009_eval_and_chunk_exclusion"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 0. Add new lifecycle columns to chunk_exclusions safely
    op.execute("ALTER TABLE public.chunk_exclusions ADD COLUMN IF NOT EXISTS status VARCHAR(20) NOT NULL DEFAULT 'active';")
    op.execute("ALTER TABLE public.chunk_exclusions ADD COLUMN IF NOT EXISTS confirmed_content_hash VARCHAR(64) NULL;")
    op.execute("ALTER TABLE public.chunk_exclusions ADD COLUMN IF NOT EXISTS section_baseline_hash VARCHAR(64) NULL;")
    op.execute("ALTER TABLE public.chunk_exclusions ADD COLUMN IF NOT EXISTS current_content_hash VARCHAR(64) NULL;")
    op.execute("ALTER TABLE public.chunk_exclusions ADD COLUMN IF NOT EXISTS current_chunk_id UUID REFERENCES public.document_chunks(id) ON DELETE SET NULL;")
    op.execute("ALTER TABLE public.chunk_exclusions ADD COLUMN IF NOT EXISTS last_reviewed_at TIMESTAMPTZ NULL;")
    op.execute("ALTER TABLE public.chunk_exclusions ADD COLUMN IF NOT EXISTS reviewed_by UUID REFERENCES public.admin_users(id) ON DELETE SET NULL;")
    op.execute("ALTER TABLE public.chunk_exclusions ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now();")

    # 1. Create or defensively upgrade chunk_exclusion_targets junction table
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS public.chunk_exclusion_targets (
            id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            exclusion_id UUID NOT NULL REFERENCES chunk_exclusions(id) ON DELETE CASCADE,
            chunk_id     UUID NULL,
            chunk_content_hash VARCHAR(64) NOT NULL,
            target_role  VARCHAR(20) NOT NULL DEFAULT 'confirmed',
            created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )

    # Defensive conversion for pre-existing legacy table shapes
    op.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns 
                WHERE table_schema = current_schema() 
                  AND table_name = 'chunk_exclusion_targets' 
                  AND column_name = 'id'
            ) THEN
                ALTER TABLE public.chunk_exclusion_targets DROP CONSTRAINT IF EXISTS chunk_exclusion_targets_pkey;
                ALTER TABLE public.chunk_exclusion_targets ADD COLUMN id UUID PRIMARY KEY DEFAULT gen_random_uuid();
            END IF;
        END $$;
        """
    )

    op.execute("ALTER TABLE public.chunk_exclusion_targets ALTER COLUMN chunk_id DROP NOT NULL;")
    op.execute("ALTER TABLE public.chunk_exclusion_targets ADD COLUMN IF NOT EXISTS target_role VARCHAR(20) NOT NULL DEFAULT 'confirmed';")
    op.execute("ALTER TABLE public.chunk_exclusion_targets DROP CONSTRAINT IF EXISTS chk_cet_target_role;")
    op.execute("ALTER TABLE public.chunk_exclusion_targets ADD CONSTRAINT chk_cet_target_role CHECK (target_role IN ('confirmed', 'quarantine', 'released'));")
    op.execute("ALTER TABLE public.chunk_exclusion_targets ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT now();")

    # Drop any obsolete foreign key constraints on chunk_id (e.g. CASCADE)
    op.execute(
        """
        DO $$
        DECLARE
            r RECORD;
        BEGIN
            FOR r IN (
                SELECT c.conname
                FROM pg_catalog.pg_constraint c
                JOIN pg_catalog.pg_class t ON c.conrelid = t.oid
                JOIN pg_catalog.pg_namespace n ON t.relnamespace = n.oid
                WHERE n.nspname = current_schema()
                  AND t.relname = 'chunk_exclusion_targets'
                  AND c.contype = 'f'
                  AND ARRAY['chunk_id'] <@ (
                      SELECT array_agg(attname::text)
                      FROM pg_catalog.pg_attribute
                      WHERE attrelid = t.oid AND attnum = ANY(c.conkey)
                  )
            ) LOOP
                EXECUTE 'ALTER TABLE public.chunk_exclusion_targets DROP CONSTRAINT ' || quote_ident(r.conname);
            END LOOP;
        END $$;
        """
    )

    # Nullify any dangling/orphaned chunk references in legacy targets before attaching FK
    op.execute(
        """
        UPDATE public.chunk_exclusion_targets
        SET chunk_id = NULL
        WHERE chunk_id IS NOT NULL 
          AND chunk_id NOT IN (SELECT id FROM public.document_chunks);
        """
    )

    op.execute("ALTER TABLE public.chunk_exclusion_targets DROP CONSTRAINT IF EXISTS fk_cet_chunk_id;")
    op.execute("ALTER TABLE public.chunk_exclusion_targets ADD CONSTRAINT fk_cet_chunk_id FOREIGN KEY (chunk_id) REFERENCES public.document_chunks(id) ON DELETE SET NULL;")

    op.execute("CREATE INDEX IF NOT EXISTS idx_cet_exclusion_id ON public.chunk_exclusion_targets(exclusion_id);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_cet_chunk_id ON public.chunk_exclusion_targets(chunk_id);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_cet_hash ON public.chunk_exclusion_targets(chunk_content_hash);")
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_cet_exclusion_chunk ON public.chunk_exclusion_targets(exclusion_id, chunk_id) WHERE chunk_id IS NOT NULL;")

    # 2. Backfill exact per-chunk matches for active exclusions
    op.execute(
        """
        INSERT INTO public.chunk_exclusion_targets (exclusion_id, chunk_id, chunk_content_hash, target_role, created_at)
        SELECT
            ce.id AS exclusion_id,
            dc.id AS chunk_id,
            encode(sha256(convert_to(dc.content, 'UTF8')), 'hex') AS chunk_content_hash,
            'confirmed' AS target_role,
            now() AS created_at
        FROM public.chunk_exclusions ce
        JOIN public.documents d ON d.name = ce.document_name
        JOIN public.document_chunks dc
            ON  dc.document_id = d.id
            AND (ce.heading_path IS NULL OR dc.heading_path IS NOT DISTINCT FROM ce.heading_path)
            AND encode(sha256(convert_to(dc.content, 'UTF8')), 'hex') = ce.content_hash
        WHERE ce.active = true
        ON CONFLICT DO NOTHING;
        """
    )

    op.execute(
        """
        UPDATE public.document_chunks dc
        SET is_excluded = true
        FROM public.chunk_exclusion_targets cet
        WHERE dc.id = cet.chunk_id AND cet.target_role = 'confirmed';
        """
    )

    # 3. Handle legacy inactive rows (active = false)
    op.execute(
        """
        UPDATE public.chunk_exclusions
        SET
            status = 'resolved',
            confirmed_content_hash = content_hash,
            section_baseline_hash = NULL,
            current_content_hash = content_hash
        WHERE active = false;
        """
    )

    # 4. Handle active exclusions with NO exact match (stale review required)
    op.execute(
        """
        UPDATE public.chunk_exclusions
        SET
            status = 'stale',
            confirmed_content_hash = content_hash,
            section_baseline_hash = NULL,
            current_content_hash = NULL,
            reason = COALESCE(reason || E'\\n', '') ||
                     '[Migration 010] No exact chunk match found in document. Owner review required.'
        WHERE active = true
          AND id NOT IN (SELECT DISTINCT exclusion_id FROM public.chunk_exclusion_targets);
        """
    )

    # 5. Handle active exclusions with multiple matches (ambiguous duplicates)
    op.execute(
        """
        UPDATE public.chunk_exclusion_targets cet
        SET target_role = 'quarantine'
        WHERE cet.exclusion_id IN (
            SELECT exclusion_id FROM public.chunk_exclusion_targets GROUP BY exclusion_id HAVING count(*) > 1
        );
        """
    )
    op.execute(
        """
        UPDATE public.chunk_exclusions
        SET
            status = 'stale',
            confirmed_content_hash = content_hash,
            section_baseline_hash = NULL,
            current_content_hash = NULL,
            reason = COALESCE(reason || E'\\n', '') ||
                     '[Migration 010] Multiple matching chunks found. Ambiguous duplicate content quarantined.'
        WHERE active = true
          AND id IN (
              SELECT exclusion_id FROM public.chunk_exclusion_targets GROUP BY exclusion_id HAVING count(*) > 1
          );
        """
    )

    # 6A. Multi-chunk section matches -> Quarantine siblings & set unknown baseline
    op.execute(
        """
        WITH multi_chunk_sections AS (
            SELECT
                ce.id AS exclusion_id,
                d.id AS doc_id,
                ce.heading_path,
                count(dc_all.id) AS section_chunk_count
            FROM public.chunk_exclusions ce
            JOIN public.documents d ON d.name = ce.document_name
            JOIN public.chunk_exclusion_targets cet ON cet.exclusion_id = ce.id AND cet.target_role = 'confirmed'
            JOIN public.document_chunks dc_all 
                ON dc_all.document_id = d.id 
                AND (ce.heading_path IS NULL OR dc_all.heading_path IS NOT DISTINCT FROM ce.heading_path)
            WHERE ce.active = true AND ce.status = 'active'
            GROUP BY ce.id, d.id, ce.heading_path
            HAVING count(dc_all.id) > 1
        )
        INSERT INTO public.chunk_exclusion_targets (exclusion_id, chunk_id, chunk_content_hash, target_role, created_at)
        SELECT
            mcs.exclusion_id,
            dc_sib.id AS chunk_id,
            encode(sha256(convert_to(dc_sib.content, 'UTF8')), 'hex') AS chunk_content_hash,
            'quarantine' AS target_role,
            now() AS created_at
        FROM multi_chunk_sections mcs
        JOIN public.document_chunks dc_sib
            ON dc_sib.document_id = mcs.doc_id
            AND (mcs.heading_path IS NULL OR dc_sib.heading_path IS NOT DISTINCT FROM mcs.heading_path)
            AND dc_sib.id NOT IN (
                SELECT chunk_id FROM public.chunk_exclusion_targets WHERE exclusion_id = mcs.exclusion_id AND chunk_id IS NOT NULL
            )
        ON CONFLICT DO NOTHING;
        """
    )

    op.execute(
        """
        UPDATE public.document_chunks dc
        SET is_excluded = true
        FROM public.chunk_exclusion_targets cet
        WHERE dc.id = cet.chunk_id AND cet.target_role = 'quarantine';
        """
    )

    op.execute(
        """
        UPDATE public.chunk_exclusions ce
        SET
            status = 'stale',
            section_baseline_hash = NULL,
            reason = COALESCE(reason || E'\\n', '') ||
                     '[Migration 010] Legacy exclusion in multi-chunk section without baseline. Siblings quarantined.'
        FROM (
            SELECT ce_sub.id AS exclusion_id
            FROM public.chunk_exclusions ce_sub
            JOIN public.documents d ON d.name = ce_sub.document_name
            JOIN public.chunk_exclusion_targets cet ON cet.exclusion_id = ce_sub.id AND cet.target_role = 'confirmed'
            JOIN public.document_chunks dc_all 
                ON dc_all.document_id = d.id 
                AND (ce_sub.heading_path IS NULL OR dc_all.heading_path IS NOT DISTINCT FROM ce_sub.heading_path)
            WHERE ce_sub.active = true AND ce_sub.status = 'active'
            GROUP BY ce_sub.id, d.id, ce_sub.heading_path
            HAVING count(dc_all.id) > 1
        ) mcs_ids
        WHERE ce.id = mcs_ids.exclusion_id;
        """
    )

    # 6B. Single-chunk section active exclusions -> Fully active with baseline
    op.execute(
        """
        WITH single_chunk_active AS (
            SELECT
                ce.id AS exclusion_id,
                cet.chunk_id
            FROM public.chunk_exclusions ce
            JOIN public.chunk_exclusion_targets cet ON cet.exclusion_id = ce.id
            WHERE ce.active = true AND ce.status = 'active'
            GROUP BY ce.id, cet.chunk_id
            HAVING count(*) = 1
        )
        UPDATE public.chunk_exclusions ce
        SET
            current_chunk_id = sca.chunk_id,
            confirmed_content_hash = ce.content_hash,
            section_baseline_hash = ce.content_hash,
            current_content_hash = ce.content_hash,
            status = 'active'
        FROM single_chunk_active sca
        WHERE ce.id = sca.exclusion_id;
        """
    )

    # 7. Enforce NOT NULL on confirmed_content_hash
    op.execute("UPDATE public.chunk_exclusions SET confirmed_content_hash = content_hash WHERE confirmed_content_hash IS NULL;")
    op.execute("ALTER TABLE public.chunk_exclusions ALTER COLUMN confirmed_content_hash SET NOT NULL;")

    # 8. Check constraints
    op.execute("ALTER TABLE public.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_chunk_exclusions_status;")
    op.execute("ALTER TABLE public.chunk_exclusions ADD CONSTRAINT chk_chunk_exclusions_status CHECK (status IN ('active', 'stale', 'orphaned', 'resolved'));")

    op.execute("ALTER TABLE public.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_chunk_exclusions_active_status;")
    op.execute("ALTER TABLE public.chunk_exclusions ADD CONSTRAINT chk_chunk_exclusions_active_status CHECK ((active = true AND status IN ('active', 'stale')) OR (active = false AND status IN ('orphaned', 'resolved')));")

    op.execute("ALTER TABLE public.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_cch_active_not_null;")
    op.execute("ALTER TABLE public.chunk_exclusions ADD CONSTRAINT chk_cch_active_not_null CHECK (status NOT IN ('active', 'resolved') OR current_content_hash IS NOT NULL);")

    op.execute("ALTER TABLE public.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_cch_orphaned_null;")
    op.execute("ALTER TABLE public.chunk_exclusions ADD CONSTRAINT chk_cch_orphaned_null CHECK (status != 'orphaned' OR current_content_hash IS NULL);")

    op.execute("ALTER TABLE public.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_sbh_active_not_null;")
    op.execute("ALTER TABLE public.chunk_exclusions ADD CONSTRAINT chk_sbh_active_not_null CHECK (status != 'active' OR section_baseline_hash IS NOT NULL);")

    # 9. Supporting indexes
    op.execute("CREATE INDEX IF NOT EXISTS ix_chunk_exclusions_status ON public.chunk_exclusions(status);")
    op.execute("CREATE INDEX IF NOT EXISTS ix_chunk_exclusions_document_name ON public.chunk_exclusions(document_name);")


def downgrade() -> None:
    # 1. Drop check constraints
    op.execute("ALTER TABLE public.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_sbh_active_not_null;")
    op.execute("ALTER TABLE public.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_cch_orphaned_null;")
    op.execute("ALTER TABLE public.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_cch_active_not_null;")
    op.execute("ALTER TABLE public.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_chunk_exclusions_active_status;")
    op.execute("ALTER TABLE public.chunk_exclusions DROP CONSTRAINT IF EXISTS chk_chunk_exclusions_status;")

    # 2. Drop junction table
    op.execute("DROP TABLE IF EXISTS public.chunk_exclusion_targets CASCADE;")

    # 3. Drop indexes
    op.execute("DROP INDEX IF EXISTS public.ix_chunk_exclusions_document_name;")
    op.execute("DROP INDEX IF EXISTS public.ix_chunk_exclusions_status;")

    # 4. Drop added columns on chunk_exclusions
    op.execute("ALTER TABLE public.chunk_exclusions DROP COLUMN IF EXISTS updated_at;")
    op.execute("ALTER TABLE public.chunk_exclusions DROP COLUMN IF EXISTS reviewed_by;")
    op.execute("ALTER TABLE public.chunk_exclusions DROP COLUMN IF EXISTS last_reviewed_at;")
    op.execute("ALTER TABLE public.chunk_exclusions DROP COLUMN IF EXISTS current_chunk_id;")
    op.execute("ALTER TABLE public.chunk_exclusions DROP COLUMN IF EXISTS current_content_hash;")
    op.execute("ALTER TABLE public.chunk_exclusions DROP COLUMN IF EXISTS section_baseline_hash;")
    op.execute("ALTER TABLE public.chunk_exclusions DROP COLUMN IF EXISTS confirmed_content_hash;")
    op.execute("ALTER TABLE public.chunk_exclusions DROP COLUMN IF EXISTS status;")
