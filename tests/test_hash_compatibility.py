"""Hash compatibility test suite.

Verifies that Python hashlib and PostgreSQL encode(sha256(convert_to(c, 'UTF8')), 'hex')
produce identical 64-character lowercase digests across standard and edge-case strings.
"""

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from app.exclusion.hashing import (
    calculate_content_hash,
    compute_composite_hash,
    compute_composite_hash_from_hashes,
)


class MockChunk:
    def __init__(self, content: str, chunk_index: int = 0):
        self.content = content
        self.chunk_index = chunk_index


TEST_VECTORS = [
    ("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("hello world", "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"),
    ("café", "850f7dc43910ff890f8879c0ed26fe697c93a067ad93a7d50f466a7028a9bf4e"),
    ("Hello\r\nWorld", "1aeab64e644b8b84048232e8faa7ed61576744f4381b80f1d66be36a8c3801f5"),
    ("Hello\nWorld", "35c6b9f66dceb6cf8f733d08689564e420e18eb40250d9435352617c027f36d6"),
]


def test_python_hash_vectors():
    for content, expected in TEST_VECTORS:
        result = calculate_content_hash(content)
        assert result == expected, f"Python hash mismatch for {repr(content)}"
        assert len(result) == 64


@pytest.mark.asyncio
async def test_postgres_hash_vectors(db_session: AsyncSession):
    """Verify PostgreSQL hash expression produces identical output to Python."""
    for content, expected in TEST_VECTORS:
        result = await db_session.execute(
            text("SELECT encode(sha256(convert_to(:content, 'UTF8')), 'hex') AS h"),
            {"content": content},
        )
        pg_hash = result.scalar_one()
        assert pg_hash == expected, f"PG hash mismatch for {repr(content)}"
        assert pg_hash == calculate_content_hash(content)


def test_composite_hash_single_chunk():
    """Single-chunk composite hash equals individual hash."""
    content = "test single content"
    chunk = MockChunk(content=content, chunk_index=0)
    assert compute_composite_hash([chunk]) == calculate_content_hash(content)


def test_composite_hash_multi_chunk_ordering():
    """Composite hash is deterministic and order-dependent."""
    c1 = MockChunk(content="alpha", chunk_index=0)
    c2 = MockChunk(content="beta", chunk_index=1)
    h_forward = compute_composite_hash([c1, c2])
    h_backward = compute_composite_hash([c2, c1])
    assert h_forward == h_backward  # function sorts by chunk_index internally!

    c2_alt = MockChunk(content="beta", chunk_index=0)
    c1_alt = MockChunk(content="alpha", chunk_index=1)
    assert compute_composite_hash([c2_alt, c1_alt]) != h_forward
