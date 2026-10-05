from ingestion.schemas import IngestionFileSpec, KnowledgeSourceType, ScopeType
from ingestion.parser import MarkdownASTParser
from ingestion.chunker import StructureAwareChunker


def test_chunker_prepends_lineage_header():
    """Verify chunker prepends [Context: Heading Lineage] to chunk embedded text."""
    md_sample = """# SMAF 5x5
## Pillar: Data & Analytics
### Stage 3: Integration
Data platforms are integrated across business units with automated pipeline governance.
"""
    file_spec = IngestionFileSpec(
        file_path="knowledge_base/SMAF 5x5 With Piller.md",
        file_name="SMAF 5x5 With Piller.md",
        knowledge_base="SMAF Framework",
        source_type=KnowledgeSourceType.FRAMEWORK,
        scope_type=ScopeType.SHARED,
        persona_id=None,
        checksum="dummy"
    )

    parser = MarkdownASTParser()
    nodes = parser.parse(md_sample)

    chunker = StructureAwareChunker()
    chunks = chunker.chunk_document(file_spec, nodes)

    assert len(chunks) >= 1
    chunk = chunks[0]
    assert chunk.heading_path == "SMAF 5x5 > Pillar: Data & Analytics > Stage 3: Integration"
    assert "[Context: SMAF 5x5 > Pillar: Data & Analytics > Stage 3: Integration]" in chunk.embedded_text
    # Content may include the heading or the paragraph depending on chunking logic
    assert "Data platforms are integrated" in chunk.content or "Stage 3: Integration" in chunk.content
