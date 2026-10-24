import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import List, Optional, Dict, Any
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
        current_show = "The Nav Thethi Show"

        for node in nodes:
            content_lower = node.content.lower()
            if "cracking the maturity code" in content_lower or any("cracking the maturity code" in h.lower() for h in node.heading_hierarchy):
                current_show = "Cracking the Maturity Code with Nav Thethi"
            elif "the nav thethi show" in content_lower or any("the nav thethi show" in h.lower() for h in node.heading_hierarchy):
                current_show = "The Nav Thethi Show"

            # Skip standalone top-level heading nodes from being standalone chunks
            if node.node_type == "heading" and node.level in (1, 2):
                continue

            node_tokens = self.token_counter.count_tokens(node.content)

            # Atomic blocks: Code blocks and Tables <= 600 tokens are kept unbroken
            if node.node_type in ("table", "code_block") and node_tokens <= self.max_tokens:
                if current_node_group:
                    c = self._build_chunk(file_spec, current_node_group, chunk_idx, default_show=current_show)
                    chunks.append(c)
                    chunk_idx += 1
                    current_node_group = []
                    current_token_count = 0

                c = self._build_chunk(file_spec, [node], chunk_idx, content_type=node.node_type, default_show=current_show)
                chunks.append(c)
                chunk_idx += 1
                continue

            # If crossing major section/entry/episode boundary, flush current group
            # Crucial: Each podcast episode and website entry must be its own coherent chunk
            section_changed = False
            if current_node_group and node.heading_hierarchy != current_node_group[-1].heading_hierarchy:
                prev_h = current_node_group[-1].heading_hierarchy
                curr_h = node.heading_hierarchy
                # Flush if entering or leaving an episode or entry
                has_episode = any("episode " in h.lower() for h in prev_h + curr_h)
                has_entry = any("website entry" in h.lower() or "source_entry" in h.lower() for h in prev_h + curr_h)
                top_changed = (len(curr_h) < 2 or len(prev_h) < 2 or curr_h[:2] != prev_h[:2])
                deep_changed = (len(curr_h) >= 3 and len(prev_h) >= 3 and curr_h[:3] != prev_h[:3])

                if has_episode or has_entry or top_changed or deep_changed or curr_h != prev_h:
                    section_changed = True

            if section_changed:
                c = self._build_chunk(file_spec, current_node_group, chunk_idx, default_show=current_show)
                chunks.append(c)
                chunk_idx += 1
                current_node_group = [node]
                current_token_count = node_tokens
                continue

            # Check token budget threshold
            if current_token_count + node_tokens > self.target_tokens and current_token_count >= self.min_tokens:
                c = self._build_chunk(file_spec, current_node_group, chunk_idx, default_show=current_show)
                chunks.append(c)
                chunk_idx += 1

                # Apply overlap if staying within same section and not across episodes
                is_episode = any("episode " in h.lower() for h in node.heading_hierarchy)
                if (
                    self.overlap_tokens > 0 and 
                    current_node_group and 
                    node.heading_hierarchy == current_node_group[-1].heading_hierarchy and
                    not is_episode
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
            c = self._build_chunk(file_spec, current_node_group, chunk_idx, default_show=current_show)
            chunks.append(c)

        return chunks

    @classmethod
    def _parse_date(cls, date_str: str) -> Optional[str]:
        """Parses RFC 2822, ISO, and standard English dates into YYYY-MM-DD."""
        if not date_str:
            return None
        cleaned = date_str.strip()
        # Try RFC 2822 (WordPress RSS format: Mon, 08 Jun 2026 13:26:18 +0000)
        try:
            dt = parsedate_to_datetime(cleaned)
            return dt.strftime("%Y-%m-%d")
        except Exception:
            pass

        # Try standard formats
        for fmt in (
            "%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%d %B %Y", "%d %b %Y",
            "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"
        ):
            try:
                dt = datetime.strptime(cleaned, fmt)
                return dt.strftime("%Y-%m-%d")
            except Exception:
                pass
        return None

    @classmethod
    def _extract_structured_metadata(
        cls,
        nodes: List[ParsedNode],
        raw_content: str,
        hierarchy: List[str],
        file_spec: IngestionFileSpec,
        default_show: str = "The Nav Thethi Show"
    ) -> Dict[str, Any]:
        """Extracts structured metadata for podcast episodes and blog posts."""
        meta: Dict[str, Any] = {
            "source_file_path": file_spec.file_path,
            "heading_hierarchy": hierarchy,
            "has_tables": any(n.node_type == "table" for n in nodes),
            "has_code": any(n.node_type == "code_block" for n in nodes),
            "content_kind": "general",
            "last_verified_timestamp": datetime.now(timezone.utc).isoformat()
        }

        # -------------------------------------------------------------
        # 1. Check for Podcast Episode (Podcasts.md or explicit episode entry)
        # -------------------------------------------------------------
        is_podcasts_file = "podcasts" in file_spec.file_path.lower() or "podcasts" in file_spec.file_name.lower()

        ep_match = None
        ep_num_field = re.search(r'(?:-\s*\*\*Episode Number:\*\*|Episode Number:)\s*(\d+)', raw_content, re.IGNORECASE)
        
        if is_podcasts_file:
            ep_match = re.search(r'(?:####\s*)?Episode\s+(\d+)[:\s–—\-]+([^\n]+)', raw_content, re.IGNORECASE)
            if not ep_match:
                ep_match = re.search(r'\|\s*E(\d+)\b|\b(?:E|Ep|Episode)\s*(\d+)\b', raw_content, re.IGNORECASE)
            if not ep_match and hierarchy:
                for h in reversed(hierarchy):
                    m = re.search(r'(?:Episode|E|Ep)\s*(\d+)[:\s–—\-]+(.*)', h, re.IGNORECASE)
                    if not m:
                        m = re.search(r'\|\s*E(\d+)\b|\b(?:E|Ep|Episode)\s*(\d+)\b', h, re.IGNORECASE)
                    if m:
                        ep_match = m
                        break

        is_podcast_episode = is_podcasts_file and (
            bool(ep_match) or bool(ep_num_field) or
            bool(re.search(r'Podcast Episode Report|Cracking the Maturity Code', raw_content, re.IGNORECASE)) or
            any("Cracking the Maturity Code" in h for h in (hierarchy or []))
        )

        if is_podcast_episode:
            ep_num = None
            if ep_num_field:
                ep_num = int(ep_num_field.group(1))
            elif ep_match:
                for g in ep_match.groups():
                    if g and g.isdigit():
                        ep_num = int(g)
                        break

            meta["content_kind"] = "podcast_episode"
            if ep_num and ep_num >= 1:
                meta["episode_number"] = ep_num
                meta["episode_number_normalized"] = str(ep_num)
            
            # Show Name
            show_match = re.search(r'(?:-\s*\*\*(?:Show|Channel):\*\*|(?:Show|Channel):)\s*([^\n]+)', raw_content, re.IGNORECASE)
            if not show_match and hierarchy:
                for h in reversed(hierarchy):
                    m = re.search(r'(?:-\s*\*\*(?:Show|Channel):\*\*|(?:Show|Channel):)\s*([^\n]+)', h, re.IGNORECASE)
                    if m:
                        show_match = m
                        break

            if show_match:
                s_name = show_match.group(1).strip().strip('*').strip()
                if "cracking the maturity code" in s_name.lower():
                    meta["show_name"] = "Cracking the Maturity Code with Nav Thethi"
                else:
                    meta["show_name"] = s_name
            elif "cracking the maturity code" in raw_content.lower() or any("cracking the maturity code" in h.lower() for h in (hierarchy or [])):
                meta["show_name"] = "Cracking the Maturity Code with Nav Thethi"
            else:
                meta["show_name"] = default_show

            # Episode Title
            if ep_match and len(ep_match.groups()) > 1 and ep_match.group(2) and ep_match.group(2).strip():
                clean_title = ep_match.group(2).strip().strip('*').strip()
                meta["episode_title"] = clean_title
            else:
                meta["episode_title"] = f"Episode {ep_num}" if ep_num else "Podcast Episode"

            # Guest Name & Role
            guest_match = re.search(r'(?:-\s*\*\*Guest:\*\*|Guest:)\s*([^\n]+)', raw_content, re.IGNORECASE)
            if not guest_match:
                guest_match = re.search(r'###\s*Guest\s*\n+\*{0,2}([^\n\*]+)\*{0,2}', raw_content, re.IGNORECASE)
            if guest_match:
                guest_raw = guest_match.group(1).strip().strip('*').strip()
                if "," in guest_raw:
                    g_name, g_role = [x.strip() for x in guest_raw.split(",", 1)]
                    meta["guest_name"] = g_name
                    meta["guest_role"] = g_role
                else:
                    meta["guest_name"] = guest_raw
                    meta["guest_role"] = ""
            else:
                # Fallback check for known guests
                for kg in ["Hong Yi Lim", "Bill Schmarzo", "Zack Hamilton", "Germain St-Denis", "Tabitha Dunn", "Corinna Zennig", "Gary Lyng", "Olga V. Mack"]:
                    if re.search(rf'\b{re.escape(kg)}\b', raw_content, re.IGNORECASE) or any(kg.lower() in h.lower() for h in (hierarchy or [])):
                        meta["guest_name"] = kg
                        meta["guest_role"] = ""
                        break
                else:
                    meta["guest_name"] = ""
                    meta["guest_role"] = ""

            # Publication Date
            date_match = re.search(r'(?:-\s*\*\*Publication Date:\*\*|Published:\s*|Date:\s*|Upload date:\s*)([^\n]+)', raw_content, re.IGNORECASE)
            if date_match:
                raw_d = date_match.group(1).strip()
                meta["raw_publication_date"] = raw_d
                iso_d = cls._parse_date(raw_d)
                if iso_d:
                    meta["publication_date"] = iso_d
                else:
                    meta["publication_date"] = raw_d

            # Watch URL (YouTube or Direct Link)
            watch_match = re.search(r'(?:-\s*\*\*Direct Watch URL:\*\*|Episode Link:\s*|WATCH ON YOUTUBE NOW|Watch on YouTube)[^\n]*?(https?://(?:www\.)?youtube\.com/watch\?v=[^\s\)\"\'>]+|https?://nav\.ac/[^\s\)\"\'>]+)', raw_content, re.IGNORECASE)
            if not watch_match:
                watch_match = re.search(r'https?://(?:www\.)?youtube\.com/watch\?v=[a-zA-Z0-9_\-]+|https?://nav\.ac/[^\s\)\"\'>]+', raw_content)
            
            if watch_match:
                meta["watch_url"] = watch_match.group(1) if watch_match.groups() and watch_match.group(1) else watch_match.group(0)
                meta["direct_watch_url"] = meta["watch_url"]

            # Canonical URL
            canon_match = re.search(r'(?:-\s*\*\*Canonical Show Page:\*\*|Canonical URL:\s*|Source URL:\s*)[^\n]*?(https?://[^\s\)\"\'>]+)', raw_content, re.IGNORECASE)
            if canon_match:
                meta["canonical_url"] = canon_match.group(1)
            elif "cracking the maturity code" in meta["show_name"].lower():
                meta["canonical_url"] = "https://www.youtube.com/@MaturityCode/"
            else:
                meta["canonical_url"] = "https://www.navthethi.com/the-nav-thethi-show"
            
            meta["original_source_url"] = meta["canonical_url"]

            # Description / Summary
            desc_lines = []
            for line in raw_content.splitlines():
                line_str = line.strip()
                if line_str and not line_str.startswith("- **") and not line_str.startswith("####") and not "WATCH ON YOUTUBE" in line_str.upper():
                    desc_lines.append(line_str)
            meta["summary"] = " ".join(desc_lines).strip()
            return meta


        # -------------------------------------------------------------
        # 2. Check for Blog Post / Column / Press Release / Website Entry
        # -------------------------------------------------------------
        source_url_match = re.search(r'Source URL:\s*(https?://[^\s\n]+)', raw_content, re.IGNORECASE)
        published_match = re.search(r'Published:\s*([^\n]+)', raw_content, re.IGNORECASE)
        
        entry_title = None
        entry_title_match = re.search(r'###\s*Website Entry\s*\d+:\s*([^\n]+)', raw_content, re.IGNORECASE)
        if entry_title_match:
            entry_title = entry_title_match.group(1).strip()
        elif hierarchy:
            for h in reversed(hierarchy):
                m = re.search(r'Website Entry\s*\d+:\s*(.+)', h, re.IGNORECASE)
                if m:
                    entry_title = m.group(1).strip()
                    break
                m2 = re.search(r'source_title:\s*([^r\n]+?)(?:retrieval_status|$)', h, re.IGNORECASE)
                if m2:
                    entry_title = m2.group(1).strip()
                    break

        if source_url_match:
            s_url = source_url_match.group(1).strip()
            meta["canonical_url"] = s_url

            if published_match:
                raw_pub = published_match.group(1).strip()
                meta["raw_publication_date"] = raw_pub
                iso_pub = cls._parse_date(raw_pub)
                if iso_pub:
                    meta["publication_date"] = iso_pub

            if entry_title:
                meta["title"] = entry_title

            if "/blog/" in s_url:
                meta["content_kind"] = "blog_post"
            elif "/columns/" in s_url:
                meta["content_kind"] = "column"
            elif "/press-releases/" in s_url or "/news/" in s_url:
                meta["content_kind"] = "press_release"
            elif "/media-recognitions/" in s_url:
                meta["content_kind"] = "media_recognition"
            else:
                meta["content_kind"] = "website_page"

            # Extract body summary
            body_lines = []
            capture = False
            for line in raw_content.splitlines():
                if capture:
                    if line.strip() and not line.strip().startswith("---"):
                        body_lines.append(line.strip())
                elif "Categories:" in line or "Published:" in line:
                    capture = True
            meta["summary"] = " ".join(body_lines[:5]).strip()

        return meta

    def _build_chunk(
        self,
        file_spec: IngestionFileSpec,
        nodes: List[ParsedNode],
        chunk_idx: int,
        content_type: str = "text",
        default_show: str = "The Nav Thethi Show"
    ) -> ChunkSpec:
        """Constructs ChunkSpec, extracts rich metadata, and prepends Heading Lineage Header to embedded_text."""
        raw_content = "\n\n".join(n.content for n in nodes).strip()
        hierarchy = nodes[0].heading_hierarchy if nodes else []

        heading_path = " > ".join(hierarchy) if hierarchy else None
        section = hierarchy[0] if hierarchy else None
        subsection = hierarchy[1] if len(hierarchy) > 1 else None

        # Prepend lineage header for vector embedding text
        if heading_path:
            embedded_text = f"[Context: {heading_path}]\n\n{raw_content}"
        else:
            embedded_text = raw_content

        token_count = self.token_counter.count_tokens(embedded_text)

        metadata = self._extract_structured_metadata(nodes, raw_content, hierarchy, file_spec, default_show=default_show)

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

