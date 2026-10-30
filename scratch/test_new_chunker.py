import re
from typing import List, Dict, Any, Optional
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

# Test our updated metadata extraction logic
NON_PERSON_HEADINGS = {
    "url", "url :", "host", "nav thethi", "summary", "notes", "takeaways",
    "limitations", "conclusion", "uncertainty", "professional role and organization",
    "professional role", "career background", "notable achievements", "areas of expertise",
    "main ideas discussed in this episode", "main ideas discussed", "relevance to the episode",
    "relevance to episode", "central themes", "supported facts vs. inferences",
    "supported facts", "inferences", "notes on uncertainty", "summary of discussion",
    "key takeaways", "central themes and key takeaways", "episode central themes and key takeaways"
}

def extract_guest_test(hierarchy: List[str], raw_content: str) -> tuple[str, str]:
    extracted_guest = ""
    extracted_role = ""

    # 1. Check if any heading in hierarchy has explicit "Guest Profile: <Name>"
    if hierarchy:
        for h in hierarchy:
            m_prof = re.search(r'guest profile:\s*([^\n#*]+)', h, re.IGNORECASE)
            if m_prof:
                g_cand = m_prof.group(1).strip().strip('*_#').strip()
                if g_cand.lower() not in NON_PERSON_HEADINGS:
                    extracted_guest = g_cand
                    break

    # 2. Check parent-child hierarchy (e.g. ## Guests -> ### Scott Brinker or #### **Rohit Prabhakar**)
    if not extracted_guest and hierarchy and len(hierarchy) >= 2:
        for idx in range(len(hierarchy) - 1):
            parent_h = hierarchy[idx].strip().lower()
            if any(kw in parent_h for kw in ["guest", "panelist", "speaker"]):
                child_h = hierarchy[idx + 1].strip()
                cleaned_cand = re.sub(r'^(?:[0-9]+[.)]\s*)', '', child_h).strip()
                cleaned_cand = re.sub(r'\s*\([^)]*\)$', '', cleaned_cand).strip()
                cleaned_cand = re.sub(r'[*_#]', '', cleaned_cand).strip()
                if cleaned_cand.lower() not in NON_PERSON_HEADINGS:
                    # Check if child_h has name and role e.g. "Name - Role" or "Name, Role"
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

    # 3. Content patterns
    if not extracted_guest:
        guest_match = re.search(r'(?:-\s*\*\*Guest:\*\*|Guest:)\s*([^\n]+)', raw_content, re.IGNORECASE)
        if not guest_match:
            guest_match = re.search(r'###\s*Guest\s*\n+\*{0,2}([^\n\*]+)\*{0,2}', raw_content, re.IGNORECASE)
        if not guest_match:
            guest_match = re.search(r'(?:^|\n)Guest\s*\n+\*{2}([^\n\*]+)\*{2}', raw_content, re.IGNORECASE)
        if guest_match:
            guest_raw = guest_match.group(1).strip().strip('*').strip()
            if "," in guest_raw:
                g_name, g_role = [x.strip() for x in guest_raw.split(",", 1)]
                extracted_guest = g_name
                extracted_role = g_role
            else:
                extracted_guest = guest_raw

    # Role from content
    if extracted_guest and not extracted_role:
        role_match = re.search(
            r'(?:-\s*\*\*(?:Professional Role/Organization|Professional Role|Current Role|Current/Best-Supported Role|Role|Areas of Expertise)(?::\*\*|\*\*:\s*))\s*([^\n]+)',
            raw_content,
            re.IGNORECASE
        )
        if role_match:
            extracted_role = role_match.group(1).strip().strip('*').strip()

    return extracted_guest, extracted_role

# Test on nodes
print("Testing guest extraction across nodes...")
for i, n in enumerate(nodes):
    g, r = extract_guest_test(n.heading_hierarchy, n.content)
    if "zack hamilton" in " ".join(n.heading_hierarchy).lower():
        if g in NON_PERSON_HEADINGS:
            print(f"FAILED on Zack Hamilton sub-node: extracted {g}")
        elif g:
            print(f"Zack node {i}: guest={g}, role={r}, h={n.heading_hierarchy[-1]}")
    if any(k in " ".join(n.heading_hierarchy).lower() for k in ["scott brinker", "scott berg"]):
        print(f"Scott node {i}: guest={g}, role={r}, h={n.heading_hierarchy[-1]}")
