"""Hashing utilities for document chunks, section composites, and target snapshots."""

import hashlib
from typing import Sequence, Any


def calculate_content_hash(content: str) -> str:
    """Computes exact SHA-256 lowercase hex digest of UTF-8 encoded text content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compute_composite_hash(chunks: Sequence[Any]) -> str:
    """Computes canonical composite hash for a sequence of chunks.

    Chunks are sorted by chunk_index ascending before combining.
    For a single chunk, composite hash equals that individual chunk's content hash.
    For multiple chunks, individual hashes are joined by ':' and hashed.
    """
    assert len(chunks) >= 1, "Cannot compute composite hash of empty chunk sequence"
    sorted_chunks = sorted(chunks, key=lambda c: getattr(c, "chunk_index", 0))
    individual_hashes = [calculate_content_hash(c.content) for c in sorted_chunks]
    if len(individual_hashes) == 1:
        return individual_hashes[0]
    combined = ":".join(individual_hashes)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def compute_composite_hash_from_hashes(hashes: Sequence[str]) -> str:
    """Computes composite hash from a list of individual hashes already ordered."""
    assert len(hashes) >= 1, "Cannot compute composite hash from empty hash list"
    if len(hashes) == 1:
        return hashes[0]
    combined = ":".join(hashes)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()
