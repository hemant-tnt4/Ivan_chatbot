from ingestion.parser import MarkdownASTParser
from ingestion.chunker import StructureAwareChunker
from ingestion.schemas import IngestionFileSpec, KnowledgeSourceType, ScopeType

file_spec = IngestionFileSpec(
    file_path="knowledge_base/Podcasts.md",
    file_name="Podcasts.md",
    knowledge_base="Podcasts",
    source_type=KnowledgeSourceType.PUBLISHED_CONTENT,
    scope_type=ScopeType.SHARED,
    checksum="test"
)

with open("knowledge_base/Podcasts.md", "r", encoding="utf-8") as f:
    content = f.read()

nodes = MarkdownASTParser().parse(content)
chunker = StructureAwareChunker()
chunks = chunker.chunk_document(file_spec, nodes)

found_guests = []
for c in chunks:
    g = c.metadata.get("guest_name")
    if g:
        found_guests.append((c.chunk_index, g, c.metadata.get("content_kind"), c.metadata.get("is_webinar"), c.heading_path))

print(f"Total chunks with guest_name: {len(found_guests)}")
for idx, g, kind, is_web, h in found_guests:
    print(f"Chunk {idx}: Guest=\"{g}\", kind={kind}, is_webinar={is_web} | Heading={h[:50]}")
