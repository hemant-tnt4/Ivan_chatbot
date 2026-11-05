"""
Punctuation sanitization module for Ivan response generation.

Eliminates Unicode em dashes (\u2014) from all user-facing responses using
smart contextual replacement while preserving Markdown syntax, code blocks,
URLs, readability, and natural tone.
"""

import re
from typing import Any, List, Optional


def sanitize_em_dashes(text: Optional[str]) -> str:
    """
    Contextually replace Unicode em dashes (\\u2014) with natural, grammatically
    correct punctuation based on sentence structure.

    Rules applied:
    - Protect code blocks (fenced and inline) and URLs from syntax corruption.
      Any em dash inside code blocks is converted to standard '--' or '-'.
    - Ranges (numbers, dates, quarters): '2024 \u2014 2026' -> '2024 to 2026'
    - Paired parenthetical clauses within a sentence: 'pillar \u2014 X, Y, Z \u2014 to' -> 'pillar (X, Y, Z) to'
    - Conversational question transitions: 'services \u2014 what topic...?' -> 'services. What topic...?'
    - List item labels, bold headings, and definitions: '- **Label:** \u2014 Desc' -> '- **Label:** Desc'
    - Episode/webinar citations followed by descriptions: 'Episode 27: "Title" \u2014 This...' -> 'Episode 27: "Title". This...'
    - Independent clauses starting with pronouns/imperatives ('I', 'we', 'you', 'never'): '... \u2014 I specialize...' -> '... . I specialize...'
    - Qualifying, contrasting, or appositive clauses ('not', 'particularly', 'such as'): '... \u2014 not a lack...' -> '..., not a lack...'
    - End-of-line or trailing em dashes: replaced with a period.
    - Fallback: contextually replaced with a comma or period.
    - Guaranteed zero U+2014 characters in the returned string.

    Args:
        text: The input text to sanitize.

    Returns:
        The sanitized string containing zero Unicode em dashes (\u2014).
    """
    if not text:
        return text or ""

    if "\u2014" not in text:
        return text

    # Step 1: Protect fenced code blocks, inline code, and URLs
    code_blocks: List[str] = []

    def _protect_code(m: re.Match) -> str:
        # In code blocks, replace em dashes with double hyphens '--' to avoid syntax corruption
        # while ensuring U+2014 does not leak to the user
        cleaned_code = m.group(0).replace("\u2014", "--")
        code_blocks.append(cleaned_code)
        return f"\x00CODE_{len(code_blocks) - 1}\x00"

    working = re.sub(r"```[\s\S]*?```", _protect_code, text)
    working = re.sub(r"`[^`\n]+`", _protect_code, working)

    # Protect URLs inside markdown links [text](URL)
    url_placeholders: List[str] = []

    def _protect_link_url(m: re.Match) -> str:
        anchor = m.group(1)
        # Percent-encoding preserves the Unicode destination instead of changing the URL.
        url = m.group(2).replace("\u2014", "%E2%80%94")
        url_placeholders.append(url)
        return f"[{anchor}](\x00URL_{len(url_placeholders) - 1}\x00)"

    working = re.sub(r"\[([^\]]+)\]\((https?://[^\s\)]+)\)", _protect_link_url, working)

    # Protect raw URLs
    def _protect_raw_url(m: re.Match) -> str:
        url = m.group(0).replace("\u2014", "%E2%80%94")
        url_placeholders.append(url)
        return f"\x00URL_{len(url_placeholders) - 1}\x00"

    working = re.sub(r"https?://[^\s\)\],]+", _protect_raw_url, working)

    # Step 2: Contextual replacement on text lines
    lines = working.split("\n")
    processed_lines: List[str] = []

    for line in lines:
        if "\u2014" not in line:
            processed_lines.append(line)
            continue

        cur = line

        # 1. Number / Date / Metric ranges: '2024 \u2014 2026', 'Q1 \u2014 Q4', '5 \u2014 10'
        cur = re.sub(
            r"(\b\d+[A-Za-z]?|\b[Qq][1-4])\s*\u2014\s*(\d+[A-Za-z]?|[Qq][1-4]\b)",
            r"\1 to \2",
            cur
        )

        # 2. Paired parenthetical em dashes within a single line:
        # e.g., 'pillars \u2014 Technology, Data, CX, Talent, and Strategy \u2014 to establish'
        def _replace_paired(m: re.Match) -> str:
            inner = m.group(1).strip()
            trailer = m.group(2)
            if trailer.lower().startswith(("rather", "namely", "especially", "including", "particularly")):
                return f" ({inner}), {trailer}"
            return f" ({inner}) {trailer}"

        pattern_paired = r"(?<=[^\n\.\?!\u2014])\s*\u2014\s*([^\u2014\.\?!]+?)\s*\u2014\s*([a-zA-Z0-9])"
        cur = re.sub(pattern_paired, _replace_paired, cur)

        # 3. Before conversational question transitions:
        # e.g., 'services \u2014 what business topic can I help you with?'
        def _replace_question(m: re.Match) -> str:
            pre = m.group(1).rstrip()
            q_word = m.group(2)
            rest = m.group(3)
            if pre and pre[-1] in ".?!":
                return f"{pre} {q_word}{rest}"
            return f"{pre}, {q_word}{rest}"

        pattern_q = r'([^\.\?!\u2014]+?)\s*\u2014\s*(what|how|why|where|when|who|which|can|could|would|should|is|are|do|does)\b([^\.\?!]*\?)'
        cur = re.sub(pattern_q, _replace_question, cur, flags=re.IGNORECASE)

        # 4. List item headers / label definitions:
        # e.g., '- **Website:** [link] \u2014 Official corporate and advisory platform.'
        # e.g., '* Option 1 \u2014 A detailed explanation'
        # e.g., '### Chapter 1 \u2014 Strategy'
        def _replace_header_def(m: re.Match) -> str:
            bullet = m.group(1)
            title = m.group(2)
            rest = m.group(3)
            if title.rstrip().endswith(":"):
                return f"{bullet}{title} {rest}"
            return f"{bullet}{title}: {rest}"

        pattern_bullet = r'^(\s*(?:[-*\u2022]|\d+\.|\#{1,6})\s+)(.+?)\s*\u2014\s*([A-Za-z0-9])'
        cur = re.sub(pattern_bullet, _replace_header_def, cur)

        # 5. Episode / title citations followed by description:
        # e.g., 'Episode 27 (July 15, 2026): "Why AI Model Collapse..." \u2014 This episode discusses...'
        def _replace_episode_citation(m: re.Match) -> str:
            pre = m.group(1)
            after = m.group(2)
            if after.startswith(("This ", "The ", "In this ", "It ", "Nav ", "Featuring ")):
                return f"{pre}. {after}"
            return f"{pre}: {after}"

        pattern_citation = r'((?:Episode|Webinar|Session)\s+\d+[^\u2014\n]+?[\)\]"\'])\s*\u2014\s*([A-Za-z0-9])'
        cur = re.sub(pattern_citation, _replace_episode_citation, cur, flags=re.IGNORECASE)

        # 6. Introducing a breakdown / list / diagnostic options:
        # e.g., 'support workflow \u2014 handling initial triage, knowledge base retrieval, or integrating...'
        def _replace_intro_breakdown(m: re.Match) -> str:
            pre = m.group(1)
            intro_word = m.group(2)
            rest = m.group(3)
            if "?" in rest:
                return f"{pre}: {intro_word}{rest}"
            return f"{pre}, {intro_word}{rest}"

        pattern_breakdown = r'([^\.\?!\u2014]+?)\s*\u2014\s*(handling|identifying|such as|namely|focusing|evaluating)\b(.*)'
        cur = re.sub(pattern_breakdown, _replace_intro_breakdown, cur, flags=re.IGNORECASE)

        # 7. Independent clauses starting with subject pronouns or imperatives:
        # e.g., 'completely uncalibrated \u2014 I specialize in...' -> '. I specialize in...'
        # e.g., 'sources \u2014 never guess.' -> '. Never guess.'
        # e.g., 'frameworks like SMAF \u2014 I can show you...' -> '. I can show you...'
        def _replace_clause(m: re.Match) -> str:
            pre = m.group(1).rstrip()
            word = m.group(2)
            rest = m.group(3)

            w_lower = word.lower()
            if w_lower in ("i", "we", "you", "they", "he", "she", "it", "this", "that", "there", "never", "always", "please"):
                punct = "." if not (pre and pre[-1] in ".?!") else ""
                return f"{pre}{punct} {word.capitalize()}{rest}"
            elif w_lower in ("not", "such", "including", "particularly", "rather", "especially", "namely", "which", "where", "while", "but", "and"):
                punct = "," if not (pre and pre[-1] in ",.?!") else ""
                return f"{pre}{punct} {word}{rest}"
            else:
                punct = "," if not (pre and pre[-1] in ",.?!") else ""
                return f"{pre}{punct} {word}{rest}"

        pattern_clause = r'([^\.\?!\u2014]+?)\s*\u2014\s*([A-Za-z]+)(\b.*)'
        cur = re.sub(pattern_clause, _replace_clause, cur)

        # 8. Clean up any remaining em dash
        cur = re.sub(r'([\.\?!])\s*\u2014\s*', r'\1 ', cur)
        cur = re.sub(r'\s*\u2014\s*$', r'.', cur)
        cur = re.sub(r'\s*\u2014\s*', r', ', cur)
        cur = cur.replace("\u2014", ", ")

        # 9. Clean up accidental punctuation duplications:
        cur = re.sub(r',\s*,', ', ', cur)
        cur = re.sub(r'\.\s*\.', '. ', cur)
        cur = re.sub(r':\s*:', ': ', cur)
        cur = re.sub(r'([:\.,])\s*([:\.,])', r'\2', cur)

        processed_lines.append(cur)

    result = "\n".join(processed_lines)

    # Restore protected URLs
    for idx, orig in enumerate(url_placeholders):
        result = result.replace(f"\x00URL_{idx}\x00", orig)

    # Restore protected code blocks
    for idx, orig in enumerate(code_blocks):
        result = result.replace(f"\x00CODE_{idx}\x00", orig)

    # Final guarantee: Ensure no U+2014 character leaked through
    if "\u2014" in result:
        result = result.replace("\u2014", ", ")

    return result
