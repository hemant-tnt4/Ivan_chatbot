import pytest
from pydantic import ValidationError
from ingestion.schemas import IngestionFileSpec, KnowledgeSourceType, ScopeType


def test_valid_global_scope_spec():
    """Verify global scope spec requires persona_id=None."""
    spec = IngestionFileSpec(
        file_path="knowledge_base/Global Rules.md",
        file_name="Global Rules.md",
        knowledge_base="Global Rules",
        source_type=KnowledgeSourceType.GLOBAL_RULES,
        scope_type=ScopeType.GLOBAL,
        persona_id=None,
        checksum="hash123"
    )
    assert spec.scope_type == ScopeType.GLOBAL
    assert spec.persona_id is None


def test_valid_persona_scope_spec():
    """Verify persona scope spec requires persona_id to be set."""
    spec = IngestionFileSpec(
        file_path="knowledge_base/Nav Behaviour.md",
        file_name="Nav Behaviour.md",
        knowledge_base="Nav Persona",
        source_type=KnowledgeSourceType.BEHAVIOR,
        scope_type=ScopeType.PERSONA,
        persona_id="nav",
        checksum="hash456"
    )
    assert spec.scope_type == ScopeType.PERSONA
    assert spec.persona_id == "nav"


def test_invalid_global_scope_with_persona_id():
    """Verify error raised when global scope provides persona_id."""
    with pytest.raises(ValidationError):
        IngestionFileSpec(
            file_path="knowledge_base/Global Rules.md",
            file_name="Global Rules.md",
            knowledge_base="Global Rules",
            source_type=KnowledgeSourceType.GLOBAL_RULES,
            scope_type=ScopeType.GLOBAL,
            persona_id="nav",  # Invalid
            checksum="hash123"
        )


def test_invalid_persona_scope_without_persona_id():
    """Verify error raised when persona scope omits persona_id."""
    with pytest.raises(ValidationError):
        IngestionFileSpec(
            file_path="knowledge_base/Nav Behaviour.md",
            file_name="Nav Behaviour.md",
            knowledge_base="Nav Persona",
            source_type=KnowledgeSourceType.BEHAVIOR,
            scope_type=ScopeType.PERSONA,
            persona_id=None,  # Invalid
            checksum="hash456"
        )
