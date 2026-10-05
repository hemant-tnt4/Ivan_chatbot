from typing import List, Optional
from app.core.config import settings
from app.core.token_counter import TokenCounter, get_token_counter
from ingestion.schemas import IngestionFileSpec, ParsedNode, ChunkSpec


class StructureAwareChunker:
    """AST Structure-aware chunker enforcing token bounds and prepending heading lineage."""

    def __init__(
        self,
        token_counter: Optional[TokenCounter] = None,
        target_tokens: int = 400,
        min_tokens: int = 100,
        max_tokens: int = 800,
        overlap_tokens: int = 50
    ):
        self.token_counter = token_counter or get_token_counter()
        self.target_tokens = target_tokens
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

    def chunk_document(self, file_spec: IngestionFileSpec, nodes: List[ParsedNode]) -> List[ChunkSpec]:
        """Chunks structural AST nodes while preserving heading lineage headers."""
        chunks: List[ChunkSpec] = []
        current_node_group: List[ParsedNode] = []
        current_token_count = 0
        chunk_idx = 0

        for node in nodes:
            # Skip standalone top-level heading nodes from being standalone chunks
            if node.node_type == "heading" and node.level in (1, 2):
                continue

            node_tokens = self.token_counter.count_tokens(node.content)

            # Atomic blocks: Code blocks and Tables <= 600 tokens are kept unbroken
            if node.node_type in ("table", "code_block") and node_tokens <= self.max_tokens:
                if current_node_group:
                    c = self._build_chunk(file_spec, current_node_group, chunk_idx)
                    chunks.append(c)
                    chunk_idx += 1
                    current_node_group = []
                    current_token_count = 0

                c = self._build_chunk(file_spec, [node], chunk_idx, content_type=node.node_type)
                chunks.append(c)
                chunk_idx += 1
                continue

            # Check token budget threshold
            if current_token_count + node_tokens > self.target_tokens and current_token_count >= self.min_tokens:
                c = self._build_chunk(file_spec, current_node_group, chunk_idx)
                chunks.append(c)
                chunk_idx += 1

                # Apply overlap if staying within same section
                if (
                    self.overlap_tokens > 0 and 
                    current_node_group and 
                    node.heading_hierarchy == current_node_group[-1].heading_hierarchy
                ):
                    current_node_group = [current_node_group[-1], node]
                    current_token_count = self.token_counter.count_tokens(
                        "\n\n".join(n.content for n in current_node_group)
                    )
                else:
                    current_node_group = [node]
                    current_token_count = node_tokens
            else:
                current_node_group.append(node)
                current_token_count += node_tokens

        # Flush remaining nodes
        if current_node_group:
            c = self._build_chunk(file_spec, current_node_group, chunk_idx)
            chunks.append(c)

        return chunks

    def _build_chunk(
        self,
        file_spec: IngestionFileSpec,
        nodes: List[ParsedNode],
        chunk_idx: int,
        content_type: str = "text"
    ) -> ChunkSpec:
        """Constructs ChunkSpec and prepends Heading Lineage Header to embedded_text."""
        raw_content = "\n\n".join(n.content for n in nodes).strip()
        hierarchy = nodes[-1].heading_hierarchy if nodes else []

        heading_path = " > ".join(hierarchy) if hierarchy else None
        section = hierarchy[0] if hierarchy else None
        subsection = hierarchy[1] if len(hierarchy) > 1 else None

        # Prepend lineage header for vector embedding text
        if heading_path:
            embedded_text = f"[Context: {heading_path}]\n\n{raw_content}"
        else:
            embedded_text = raw_content

        token_count = self.token_counter.count_tokens(embedded_text)

        metadata = {
            "source_file_path": file_spec.file_path,
            "heading_hierarchy": hierarchy,
            "has_tables": any(n.node_type == "table" for n in nodes),
            "has_code": any(n.node_type == "code_block" for n in nodes)
        }

        return ChunkSpec(
            chunk_index=chunk_idx,
            content=raw_content,
            embedded_text=embedded_text,
            heading_path=heading_path,
            section=section,
            subsection=subsection,
            content_type=content_type,
            token_count=token_count,
            source_type=file_spec.source_type,
            scope_type=file_spec.scope_type,
            persona_id=file_spec.persona_id,
            metadata=metadata
        )
