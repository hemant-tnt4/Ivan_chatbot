import os
import pytest
from ingestion.loader import KBLoader, calculate_sha256, KB_CLASSIFICATION_MAP


def test_loader_scans_canonical_files():
    """Verify KBLoader discovers all 12 canonical Markdown files in knowledge_base/."""
    loader = KBLoader(kb_dir="knowledge_base")
    specs = loader.scan_files()
    assert len(specs) == len(KB_CLASSIFICATION_MAP)
    file_names = {s.file_name for s in specs}
    assert "Global Guardrails & Evidence Rules.md" in file_names
    assert "SMAF 5x5 With Piller.md" in file_names


def test_loader_classification_matrix_coverage():
    """Verify all 12 canonical files match the approved classification matrix."""
    loader = KBLoader(kb_dir="knowledge_base")
    specs = loader.scan_files()
    for spec in specs:
        assert spec.file_name in KB_CLASSIFICATION_MAP
        expected = KB_CLASSIFICATION_MAP[spec.file_name]
        assert spec.source_type == expected["source_type"]
        assert spec.scope_type == expected["scope_type"]
        assert spec.persona_id == expected["persona_id"]
