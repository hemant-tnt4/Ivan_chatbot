import sys
sys.path.insert(0, ".")
from ingestion.parser import MarkdownASTParser
from ingestion.chunker import StructureAwareChunker
from ingestion.schemas import IngestionFileSpec

raw = open("knowledge_base/Podcasts.md", encoding="utf-8").read()
spec = IngestionFileSpec(
    file_path="knowledge_base/Podcasts.md",
    file_name="Podcasts.md",
    knowledge_base="Podcasts",
    source_type="PUBLISHED_CONTENT",
    scope_type="shared",
    checksum="probe",
)
nodes = MarkdownASTParser().parse(raw)
chunks = StructureAwareChunker().chunk_document(spec, nodes)
ep_chunks = [c for c in chunks if (c.metadata or {}).get("content_kind") == "podcast_episode"]
print("total chunks:", len(chunks), "| podcast_episode chunks:", len(ep_chunks))
with_guest = [c for c in ep_chunks if (c.metadata or {}).get("guest_name")]
print("ep chunks with guest_name:", len(with_guest))
for c in ep_chunks[:30]:
    m = c.metadata or {}
    print(f"ep={m.get('episode_number')} | guest={m.get('guest_name')!r} | role={m.get('guest_role')!r} | show={m.get('show_name')!r} | watch={m.get('watch_url')!r}")
