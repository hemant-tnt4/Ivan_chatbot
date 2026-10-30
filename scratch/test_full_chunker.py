import re
from typing import List, Dict, Any, Optional
from ingestion.parser import MarkdownASTParser
from ingestion.schemas import IngestionFileSpec, KnowledgeSourceType, ScopeType, ParsedNode, ChunkSpec
from ingestion.chunker import StructureAwareChunker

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

NON_PERSON_HEADINGS = {
    "url", "url :", "host", "nav thethi", "summary", "notes", "takeaways",
    "limitations", "conclusion", "uncertainty", "professional role and organization",
    "professional role", "career background", "notable achievements", "areas of expertise",
    "main ideas discussed in this episode", "main ideas discussed", "relevance to the episode",
    "relevance to episode", "central themes", "supported facts vs. inferences",
    "supported facts", "inferences", "notes on uncertainty", "summary of discussion",
    "key takeaways", "central themes and key takeaways", "episode central themes and key takeaways"
}

class FullUpdatedChunker(StructureAwareChunker):
    def chunk_document(self, file_spec: IngestionFileSpec, nodes: List[ParsedNode]) -> List[ChunkSpec]:
        chunks: List[ChunkSpec] = []
        current_node_group: List[ParsedNode] = []
        current_token_count = 0
        chunk_idx = 0
        current_show = "The Nav Thethi Show"

        inherited_meta_by_section: Dict[str, Dict[str, Any]] = {}

        def _extract_sec_keys(hierarchy: List[str]) -> List[str]:
            keys = []
            if not hierarchy:
                return keys
            for h in hierarchy[:2]:
                keys.append(h)
                keys.append(h.lower())
                m = re.search(r'\|\s*([WE]\d+)\b', h, re.IGNORECASE)
                if m:
                    keys.append(m.group(1).upper())
                norm = re.sub(r'^(?:Podcast\s+Episode\s+Report:\s*["\'“”]?|Executive\s+Summary\s*["\'“”]?|#+\s*)', '', h).strip('"\'“” ')
                if norm:
                    keys.append(norm)
                    keys.append(norm.lower())
                    if '|' in norm:
                        keys.append(norm.split('|')[0].strip())
                        keys.append(norm.split('|')[0].strip().lower())
            return list(dict.fromkeys(keys))

        for node in nodes:
            keys = _extract_sec_keys(node.heading_hierarchy)
            m_date = re.search(r'(?:-\s*\*\*Publication Date:\*\*|Published:\s*|Date:\s*|\*\*Upload date:\*\*|Upload date:\s*)([^\n]+)', node.content, re.IGNORECASE)
            d_iso = self._parse_date(m_date.group(1)) if m_date else None
            
            m_watch = re.search(
                r'(?:-\s*\*\*Direct Watch URL:\*\*|Episode Link:\s*|Webinar Link:\s*|Recording Link:\s*|WATCH ON YOUTUBE NOW|Watch on YouTube)[^\n]*?(https?://(?:www\.)?youtube\.com/watch\?v=[^\s\)\"\'>]+|https?://nav\.ac/[^\s\)\"\'>]+)',
                node.content,
                re.IGNORECASE
            )
            if not m_watch:
                m_watch = re.search(r'https?://(?:www\.)?youtube\.com/watch\?v=[a-zA-Z0-9_\-]+|https?://nav\.ac/[^\s\)\"\'>]+', node.content)
            w_url = (m_watch.group(1) if m_watch.groups() and m_watch.group(1) else m_watch.group(0)) if m_watch else None

            full_node_text = f"{' '.join(node.heading_hierarchy)} {node.content}"
            webinar_m = re.search(r'\|\s*W(\d+)\b|\b(?:W|Webinar)\s*(\d+)\b', full_node_text, re.IGNORECASE)
            is_web_title = bool(re.search(
                r'\b(?:State of Strategic Maturity|Future of the C-?Suite|Stop Funding Transformation Theater|Enterprise Audit|The Integration Mandate|Why CEOs Are Losing Trust|Who Owns the Customer)\b',
                full_node_text,
                re.IGNORECASE
            ))
            is_node_webinar = bool(webinar_m) or is_web_title or "webinar link:" in node.content.lower()
            
            w_num = None
            if webinar_m:
                for g in webinar_m.groups():
                    if g and g.isdigit():
                        w_num = int(g)
                        break

            ep_m = re.search(r'\b(?:Episode|Ep|E)\s*[:#]?\s*(\d+)\b', full_node_text, re.IGNORECASE)
            ep_num = int(ep_m.group(1)) if ep_m else None

            for k in keys:
                if k not in inherited_meta_by_section:
                    inherited_meta_by_section[k] = {}
                if d_iso and "publication_date" not in inherited_meta_by_section[k]:
                    inherited_meta_by_section[k]["publication_date"] = d_iso
                    inherited_meta_by_section[k]["raw_publication_date"] = m_date.group(1).strip()
                if w_url and "watch_url" not in inherited_meta_by_section[k]:
                    inherited_meta_by_section[k]["watch_url"] = w_url
                    inherited_meta_by_section[k]["direct_watch_url"] = w_url
                    inherited_meta_by_section[k]["recording_url"] = w_url
                if is_node_webinar:
                    inherited_meta_by_section[k]["is_webinar"] = True
                    inherited_meta_by_section[k]["content_kind"] = "webinar"
                    inherited_meta_by_section[k]["show_name"] = "Cracking the Maturity Code with Nav Thethi"
                    if w_num is not None and "webinar_number" not in inherited_meta_by_section[k]:
                        inherited_meta_by_section[k]["webinar_number"] = w_num
                        inherited_meta_by_section[k]["episode_number"] = w_num
                        inherited_meta_by_section[k]["episode_number_normalized"] = str(w_num)
                elif ep_num is not None and "episode_number" not in inherited_meta_by_section[k]:
                    inherited_meta_by_section[k]["episode_number"] = ep_num
                    inherited_meta_by_section[k]["episode_number_normalized"] = str(ep_num)

        def _get_inherited_meta(node_list: List[ParsedNode]) -> Optional[Dict[str, Any]]:
            merged: Dict[str, Any] = {}
            for n in node_list:
                for k in _extract_sec_keys(n.heading_hierarchy):
                    if k in inherited_meta_by_section:
                        for field, val in inherited_meta_by_section[k].items():
                            if field not in merged and val is not None:
                                merged[field] = val
            return merged or None

        for node in nodes:
            content_lower = node.content.lower()
            if "cracking the maturity code" in content_lower or any("cracking the maturity code" in h.lower() for h in node.heading_hierarchy):
                current_show = "Cracking the Maturity Code with Nav Thethi"
            elif "the nav thethi show" in content_lower or any("the nav thethi show" in h.lower() for h in node.heading_hierarchy):
                current_show = "The Nav Thethi Show"

            if node.node_type == "heading" and node.level in (1, 2):
                continue

            node_tokens = self.token_counter.count_tokens(node.content)

            if node.node_type in ("table", "code_block") and node_tokens <= self.max_tokens:
                if current_node_group:
                    c = self._build_chunk(file_spec, current_node_group, chunk_idx, default_show=current_show, inherited_meta=_get_inherited_meta(current_node_group))
                    chunks.append(c)
                    chunk_idx += 1
                    current_node_group = []
                    current_token_count = 0

                c = self._build_chunk(file_spec, [node], chunk_idx, content_type=node.node_type, default_show=current_show, inherited_meta=_get_inherited_meta([node]))
                chunks.append(c)
                chunk_idx += 1
                continue

            section_changed = False
            if current_node_group and node.heading_hierarchy != current_node_group[-1].heading_hierarchy:
                prev_h = current_node_group[-1].heading_hierarchy
                curr_h = node.heading_hierarchy
                has_episode = any("episode " in h.lower() for h in prev_h + curr_h)
                has_entry = any("website entry" in h.lower() or "source_entry" in h.lower() for h in prev_h + curr_h)
                top_changed = (len(curr_h) < 2 or len(prev_h) < 2 or curr_h[:2] != prev_h[:2])
                deep_changed = (len(curr_h) >= 3 and len(prev_h) >= 3 and curr_h[:3] != prev_h[:3])

                if has_episode or has_entry or top_changed or deep_changed or curr_h != prev_h:
                    section_changed = True

            if section_changed:
                c = self._build_chunk(file_spec, current_node_group, chunk_idx, default_show=current_show, inherited_meta=_get_inherited_meta(current_node_group))
                chunks.append(c)
                chunk_idx += 1
                current_node_group = [node]
                current_token_count = node_tokens
                continue

            if current_token_count + node_tokens > self.target_tokens and current_token_count >= self.min_tokens:
                c = self._build_chunk(file_spec, current_node_group, chunk_idx, default_show=current_show, inherited_meta=_get_inherited_meta(current_node_group))
                chunks.append(c)
                chunk_idx += 1
                current_node_group = [node]
                current_token_count = node_tokens
            else:
                current_node_group.append(node)
                current_token_count += node_tokens

        if current_node_group:
            c = self._build_chunk(file_spec, current_node_group, chunk_idx, default_show=current_show, inherited_meta=_get_inherited_meta(current_node_group))
            chunks.append(c)

        return chunks

    @classmethod
    def _extract_structured_metadata(
        cls,
        nodes: List[ParsedNode],
        raw_content: str,
        hierarchy: List[str],
        file_spec: IngestionFileSpec,
        default_show: str = "The Nav Thethi Show",
        inherited_meta: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        meta = super()._extract_structured_metadata(nodes, raw_content, hierarchy, file_spec, default_show=default_show, inherited_meta=inherited_meta)

        # Updated guest extraction
        extracted_guest = ""
        extracted_role = ""

        if hierarchy:
            for h in hierarchy:
                m_prof = re.search(r'guest profile:\s*([^\n#*]+)', h, re.IGNORECASE)
                if m_prof:
                    g_cand = m_prof.group(1).strip().strip('*_#').strip()
                    if g_cand.lower() not in NON_PERSON_HEADINGS:
                        extracted_guest = g_cand
                        break

        if not extracted_guest and hierarchy and len(hierarchy) >= 2:
            for idx in range(len(hierarchy) - 1):
                parent_h = hierarchy[idx].strip().lower()
                if any(kw in parent_h for kw in ["guest", "panelist", "speaker"]):
                    child_h = hierarchy[idx + 1].strip()
                    cleaned_cand = re.sub(r'^(?:[0-9]+[.)]\s*)', '', child_h).strip()
                    cleaned_cand = re.sub(r'\s*\([^)]*\)$', '', cleaned_cand).strip()
                    cleaned_cand = re.sub(r'[*_#]', '', cleaned_cand).strip()
                    if cleaned_cand.lower() not in NON_PERSON_HEADINGS:
                        if " - " in cleaned_cand:
                            parts = cleaned_cand.split(" - ", 1)
                            extracted_guest = parts[0].strip()
                            extracted_role = parts[1].strip()
                        elif ", " in cleaned_cand and len(cleaned_cand.split(", ")[0].split()) in (2, 3):
                            parts = cleaned_cand.split(", ", 1)
                            extracted_guest = parts[0].strip()
                            extracted_role = parts[1].strip()
                        else:
                            extracted_guest = cleaned_cand
                        break

        if extracted_guest and not extracted_role:
            role_match = re.search(
                r'(?:-\s*\*\*(?:Professional Role/Organization|Professional Role|Current Role|Current/Best-Supported Role|Role|Areas of Expertise)(?::\*\*|\*\*:\s*))\s*([^\n]+)',
                raw_content,
                re.IGNORECASE
            )
            if role_match:
                extracted_role = role_match.group(1).strip().strip('*').strip()

        if extracted_guest:
            meta["guest_name"] = extracted_guest
            if extracted_role:
                meta["guest_role"] = extracted_role

        # Webinar metadata inheritance
        if inherited_meta and inherited_meta.get("is_webinar"):
            meta["is_webinar"] = True
            meta["content_kind"] = "webinar"
            meta["show_name"] = inherited_meta.get("show_name", "Cracking the Maturity Code with Nav Thethi")
            if inherited_meta.get("webinar_number") is not None:
                meta["webinar_number"] = inherited_meta["webinar_number"]
                meta["episode_number"] = inherited_meta.get("episode_number", inherited_meta["webinar_number"])
                meta["episode_number_normalized"] = str(inherited_meta["webinar_number"])

        return meta

chunker = FullUpdatedChunker()
chunks = chunker.chunk_document(file_spec, nodes)

for idx in [265, 266, 290, 291, 292, 300]:
    if idx < len(chunks):
        c = chunks[idx]
        print(f"Chunk #{c.chunk_index} | Guest: '{c.metadata.get('guest_name')}' | Role: '{c.metadata.get('guest_role')}' | Kind: '{c.metadata.get('content_kind')}' | W#: {c.metadata.get('webinar_number')} | Heading: {c.heading_path[:50]}")
