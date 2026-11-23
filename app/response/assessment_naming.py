"""Shared naming policy for the Strategic Maturity Assessment."""

import re


ASSESSMENT_NAMING_INSTRUCTION = (
    "ASSESSMENT NAMING POLICY (APPLIES TO EVERY RESPONSE AND INTENT):\n"
    "When referring to the formal evaluation tool, use the exact standalone name "
    "'Strategic Maturity Assessment' at most once in this assistant message, at its first "
    "valid occurrence. Use lowercase 'assessment' for later standalone references. The distinct "
    "title 'Strategic Maturity Assessment Framework' names the methodology and must remain "
    "unchanged; it does not count as a standalone assessment-name occurrence. Do not force the "
    "full name into an answer that does not need it. Preserve URLs, citations, identifiers, code, "
    "and verbatim source quotations; if a quotation would repeat the full name, paraphrase it. "
    "Apply this rule to this assistant message only, independently of prior turns."
)


_ASSESSMENT_NAME = re.compile(
    r"(?<!\w)Strategic Maturity Assessment(?!\w)(?!\s+Framework\b)",
    re.IGNORECASE,
)

# Keep protected material byte-for-byte intact. The generated prose between these
# spans is the only text subject to terminology normalization.
_PROTECTED_SPAN = re.compile(
    r"```[\s\S]*?```"
    r"|`[^`\n]*`"
    r"|\[[^\]\n]+\]\([^\)\n]+\)"
    r"|\[[^\]\n]+\]\[[^\]\n]*\]"
    r"|\[[^\]\n]+\]"
    r"|https?://[^\s<>)\]]+"
    r"|(?m:^[ \t]*>[^\n]*(?:\n|$))"
    r"|“[^”\n]*”"
    r"|‘[^’\n]*’"
    r'|"[^"\n]*"'
    r"|'[^'\n]*'"
)


_SENTENCE_BOUNDARY = re.compile(r"(?:[.!?]\s+|\n\s*)$")


def normalize_assessment_naming(text: str) -> str:
    """Keep one standalone formal name in generated prose, without editing protected text.

    Rules:
    - The first standalone "Strategic Maturity Assessment" (case-insensitive) is kept verbatim
      and canonically capitalised.
    - "Strategic Maturity Assessment Framework" is never altered (framework title).
    - Subsequent standalone occurrences are replaced with "assessment" (lowercase).
    - When a subsequent occurrence falls at a sentence boundary (preceded by ". ", "! ", "? ",
      a newline, or at the very start of a prose segment), "The assessment" is used instead so
      the resulting sentence remains grammatically and typographically correct.
    - Protected spans (URLs, code, citations, blockquotes, quoted strings) are passed through
      unchanged and do not consume the "first occurrence" slot.
    """
    if not text:
        return text

    seen_formal_name = False
    output: list = []
    cursor = 0

    def normalize_prose(prose: str, prose_start_is_sentence_start: bool) -> str:
        nonlocal seen_formal_name

        def replace(match: re.Match) -> str:
            nonlocal seen_formal_name
            if not seen_formal_name:
                seen_formal_name = True
                return "Strategic Maturity Assessment"

            # Determine whether this occurrence opens a sentence so we can
            # supply an article and a capital letter.
            start = match.start()
            preceding = prose[:start]
            at_sentence_start = (
                start == 0 and prose_start_is_sentence_start
            ) or (
                start > 0 and bool(_SENTENCE_BOUNDARY.search(preceding))
            )
            return "The assessment" if at_sentence_start else "assessment"

        return _ASSESSMENT_NAME.sub(replace, prose)

    # Track whether the leading edge of each prose segment is a sentence boundary.
    # The very first character of the full text is always a sentence start.
    segment_starts_sentence = True

    for protected in _PROTECTED_SPAN.finditer(text):
        prose = text[cursor:protected.start()]
        output.append(normalize_prose(prose, segment_starts_sentence))

        # After a prose segment the next segment starts at a sentence boundary
        # only if the prose (or the protected span itself) ended one.
        combined_so_far = prose + protected.group(0)
        segment_starts_sentence = bool(
            _SENTENCE_BOUNDARY.search(combined_so_far)
        ) or combined_so_far.endswith("\n")

        output.append(protected.group(0))
        cursor = protected.end()

    output.append(normalize_prose(text[cursor:], segment_starts_sentence))
    return "".join(output)
