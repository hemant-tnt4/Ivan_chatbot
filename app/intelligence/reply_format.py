"""Reply formatter (the code half of the format layer).

Every LLM reply goes through the format layer before it is saved and streamed. The LLM advisor
(``reply_format_advisor``) judges whether bullets help and which point matters most; this module applies
that decision, and acts as the rule-based fallback when the advisor is unavailable. If the model did not
follow the house format, the reply is rewritten here:

* plain prose gets the house layout: a bold answer line, the supporting sentences as short bullets, and any
  links or closing question on their own lines at the end, and
* when the reply is already bulleted (or the key point is not the first sentence) the main point is
  highlighted in bold instead.

The formatter never changes any words. It only adds bullet markers and bold markers, and it
returns the original text unchanged when:

* the reply is already in the house format (it is then only normalised),
* the reply contains structure it must not touch (numbered lists, tables, code, headings, quotes),
* the reply is short (fewer than ``min_sentences`` sentences or fewer than ``MIN_PROSE_CHARS``
  characters): one-liners and quick acknowledgements stay as plain sentences,
* formatting is switched off (``IVAN_REPLY_FORMAT=0``) or the caller asks to skip,
* anything unexpected happens (the formatter fails open).

No regular expressions are used.
"""

from __future__ import annotations

import logging
import os
from typing import List, NamedTuple, Optional

logger = logging.getLogger("ai_engine")

BULLET_MARKER = "- "
MAX_HIGHLIGHT_CHARS = 180
DEFAULT_MIN_SENTENCES = 3
MIN_PROSE_CHARS = 160

_ABBREVIATIONS = frozenset(
    {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "inc", "ltd", "co", "corp",
        "etc", "e.g", "i.e", "no", "approx", "a.m", "p.m", "u.s", "u.k",
    }
)
_CLOSERS = "\"')]”’*_"
_BULLET_PREFIXES = ("- ", "* ", "• ")


def _configured_mode_value() -> str:
    """IVAN_REPLY_FORMAT from the process environment, else from app settings (.env), else the default."""
    value = os.getenv("IVAN_REPLY_FORMAT")
    if value is None or not value.strip():
        try:
            from app.core.config import settings  # lazy: this module must work without app settings

            value = getattr(settings, "IVAN_REPLY_FORMAT", None)
        except Exception:
            value = None
    return str(value).strip().lower() if value is not None and str(value).strip() else "1"


def get_mode() -> str:
    """Formatting mode: ``off`` (0/false/off/no), ``code`` (rules only), anything else ``llm`` (advisor + rules)."""
    value = _configured_mode_value()
    if value in {"0", "false", "off", "no"}:
        return "off"
    if value == "code":
        return "code"
    return "llm"


def is_enabled() -> bool:
    """Kill switch: set IVAN_REPLY_FORMAT=0 (or false/off/no) to disable without a code change."""
    return get_mode() != "off"


# ---------------------------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------------------------

def _is_abbreviation(text: str, dot_index: int) -> bool:
    start = dot_index
    while start > 0 and not text[start - 1].isspace() and text[start - 1] not in "([\"'":
        start -= 1
    token = text[start:dot_index].lower().strip("*_")
    if token in _ABBREVIATIONS:
        return True
    # A single capital letter followed by a dot is an initial ("J. Smith").
    return len(token) == 1 and token.isalpha()


def split_sentences(text: str) -> List[str]:
    """Split prose into sentences without regex. Keeps markdown links and abbreviations intact."""
    sentences: List[str] = []
    n = len(text)
    start = 0
    square_depth = 0
    i = 0
    while i < n:
        ch = text[i]
        if ch == "[":
            square_depth += 1
        elif ch == "]":
            square_depth = max(0, square_depth - 1)
        elif ch in ".!?" and square_depth == 0:
            j = i + 1
            while j < n and text[j] in ".!?":
                j += 1
            while j < n and text[j] in _CLOSERS:
                j += 1
            if j >= n or text[j].isspace():
                k = j
                while k < n and text[k].isspace():
                    k += 1
                starts_new_sentence = k >= n or not text[k].islower()
                if starts_new_sentence and not (ch == "." and j == i + 1 and _is_abbreviation(text, i)):
                    piece = text[start:j].strip()
                    if piece:
                        sentences.append(piece)
                    start = k
                    i = k
                    continue
            i = j - 1
        i += 1
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    # Fragments with no letters or digits (a lone emoji, for example) belong to the previous sentence.
    merged: List[str] = []
    for piece in sentences:
        if merged and not any(ch.isalnum() for ch in piece):
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return merged


# ---------------------------------------------------------------------------------------------
# Block classification
# ---------------------------------------------------------------------------------------------

def _is_numbered_line(stripped: str) -> bool:
    digits = 0
    while digits < len(stripped) and stripped[digits].isdigit():
        digits += 1
    return 0 < digits <= 3 and digits < len(stripped) - 1 and stripped[digits] in ".)" and stripped[digits + 1] == " "


def _is_bullet_line(stripped: str) -> bool:
    return stripped.startswith(_BULLET_PREFIXES)


def _is_protected_line(stripped: str) -> bool:
    """Structures the formatter must never touch."""
    return (
        stripped.startswith("```")
        or stripped.startswith("|")
        or stripped.startswith("#")
        or stripped.startswith(">")
        or stripped.startswith("---")
        or _is_numbered_line(stripped)
    )


def _group_blocks(text: str) -> List[List[str]]:
    """Group lines into blocks. A block is either all bullet lines or all prose lines."""
    blocks: List[List[str]] = []
    current: List[str] = []
    current_is_bullet = False
    for line in text.replace("\r\n", "\n").split("\n"):
        if not line.strip():
            if current:
                blocks.append(current)
                current = []
            continue
        stripped = line.lstrip()
        is_bullet = _is_bullet_line(stripped)
        is_continuation = current_is_bullet and line[0].isspace() and not is_bullet
        if current and not is_continuation and is_bullet != current_is_bullet:
            blocks.append(current)
            current = []
        if not current:
            current_is_bullet = is_bullet
        current.append(line.rstrip())
    if current:
        blocks.append(current)
    return blocks


def _letters_and_digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum())


# ---------------------------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------------------------

def _normalise_bullet(line: str) -> str:
    stripped = line.lstrip()
    indent = line[: len(line) - len(stripped)]
    if stripped.startswith(_BULLET_PREFIXES):
        return indent + BULLET_MARKER + stripped[2:]
    return line


def _highlight_line(lines: List[str], idx: int) -> bool:
    """Bold one bullet line (or its lead-in label when it is long). Returns False when it is not suitable."""
    line = lines[idx]
    if not line.startswith(BULLET_MARKER):
        return False
    body = line[len(BULLET_MARKER):].strip()
    if not body or "http" in body or "](" in body:
        return False
    if len(body) <= MAX_HIGHLIGHT_CHARS:
        lines[idx] = f"{BULLET_MARKER}**{body}**"
        return True
    head, sep, tail = body.partition(": ")
    if sep and 0 < len(head) <= 60:
        lines[idx] = f"{BULLET_MARKER}**{head}:** {tail}"
        return True
    return False


def _highlight_first_point(lines: List[str], intro_indexes: set) -> None:
    """Rule-based fallback: bold the first suitable bullet when the reply has no bold text."""
    for idx in range(len(lines)):
        if idx in intro_indexes:
            continue
        if _highlight_line(lines, idx):
            return
        if lines[idx].startswith(BULLET_MARKER):
            body = lines[idx][len(BULLET_MARKER):].strip()
            # A long bullet without a usable label ends the search (same behaviour as before).
            if body and "http" not in body and "](" not in body:
                return


class FormatAdvice(NamedTuple):
    """A formatting decision made by the LLM advisor: whether bullets help, and which item is the main point."""

    use_bullets: bool
    main_point: Optional[int] = None  # 1-based position among the candidate items


class _Plan(NamedTuple):
    out_blocks: List[List[str]]
    intro_indexes: set
    sentence_count: int
    prose_chars: int
    has_existing_bullets: bool


def _plan(text: str) -> Optional[_Plan]:
    """Split the reply into bullet candidates. Returns None when the reply must not be touched."""
    blocks = _group_blocks(text)
    if not blocks:
        return None

    # Structured content is left exactly as the model wrote it.
    for block in blocks:
        for line in block:
            if _is_protected_line(line.lstrip()):
                return None

    out_blocks: List[List[str]] = []
    intro_indexes: set = set()
    sentence_count = 0
    prose_chars = 0
    has_existing_bullets = False
    running_index = 0

    for position, block in enumerate(blocks):
        first = block[0].lstrip()
        if _is_bullet_line(first):
            has_existing_bullets = True
            normalised = [_normalise_bullet(line) for line in block]
            sentence_count += len(normalised)
            out_blocks.append(normalised)
            running_index += len(normalised)
            continue

        sentences = split_sentences(" ".join(line.strip() for line in block))
        next_is_list = position + 1 < len(blocks) and _is_bullet_line(blocks[position + 1][0].lstrip())
        bulleted: List[str] = []
        for s_index, sentence in enumerate(sentences):
            is_intro = next_is_list and s_index == len(sentences) - 1 and sentence.endswith(":")
            if is_intro:
                bulleted.append(sentence)
                intro_indexes.add(running_index + len(bulleted) - 1)
            else:
                bulleted.append(BULLET_MARKER + sentence)
                sentence_count += 1
                prose_chars += len(sentence)
        out_blocks.append(bulleted)
        running_index += len(bulleted)

    return _Plan(out_blocks, intro_indexes, sentence_count, prose_chars, has_existing_bullets)


def candidate_items(text: str) -> List[str]:
    """The sentences/bullets that would become bullet points, in order (what the advisor numbers and judges)."""
    plan = _plan(text)
    if plan is None:
        return []
    items: List[str] = []
    index = 0
    for block in plan.out_blocks:
        for line in block:
            if index not in plan.intro_indexes:
                body = line.strip()
                if body.startswith(BULLET_MARKER):
                    body = body[len(BULLET_MARKER):]
                items.append(body.strip())
            index += 1
    return items


def has_structure_or_bold(text: str) -> bool:
    """True when the reply is already in house format (bulleted and bold) and needs no advice."""
    plan = _plan(text)
    return plan is not None and plan.has_existing_bullets and "**" in text


def _numbered_marker_number(line: str, index: int) -> Optional[int]:
    """Number of a "<n>. " marker that starts at ``index`` (at a word start), else None."""
    if index > 0 and not line[index - 1].isspace():
        return None
    end = index
    while end < len(line) and line[end].isdigit():
        end += 1
    if not 1 <= end - index <= 2:
        return None
    if end + 1 < len(line) and line[end] == "." and line[end + 1] == " ":
        return int(line[index:end])
    return None


def _split_inline_items(line: str) -> Optional[List[str]]:
    """Split "1. A 2. B 3. C" written on one line into separate lines. Returns None when the line is not that."""
    markers = [i for i in range(len(line)) if _numbered_marker_number(line, i) is not None]
    start = next((i for i in markers if _numbered_marker_number(line, i) == 1), None)
    if start is None:
        return None
    before = line[:start].rstrip()
    if before and not before.endswith(":"):
        return None  # "Step 1. Do this 2. Do that" is prose, not a list
    accepted = [start]
    expected = 2
    for i in markers:
        if i > accepted[-1] and _numbered_marker_number(line, i) == expected:
            accepted.append(i)
            expected += 1
    if len(accepted) < 2:
        return None
    pieces: List[str] = [before, ""] if before else []
    bounds = accepted + [len(line)]
    for position in range(len(accepted)):
        pieces.append(line[bounds[position]:bounds[position + 1]].strip())
    return pieces


def _repair_inline_numbered_lists(text: str) -> str:
    """Put numbered items that the model wrote on one line onto separate lines (whitespace only)."""
    out: List[str] = []
    in_code = False
    changed = False
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        pieces = None if in_code else _split_inline_items(line)
        if pieces is None:
            out.append(line)
        else:
            out.extend(pieces)
            changed = True
    return "\n".join(out) if changed else text


_INLINE_SEPARATORS = (" * ", " \u2022 ")


def _collapse_double_marker(line: str) -> str:
    """Turn "- * **Five Stages:** ..." (two bullet markers in a row) into "- **Five Stages:** ..."."""
    stripped = line.lstrip()
    if _is_bullet_line(stripped):
        rest = stripped[2:].lstrip()
        if _is_bullet_line(rest):
            return line[: len(line) - len(stripped)] + rest
    return line


def _split_inline_bullets(line: str) -> Optional[List[str]]:
    """Split "- **A** x * **B** y * **C** z" written on one line into one bullet per line.

    Only a line that starts with a bullet, or that has bold items after a separator, is split. A separator
    counts when it is followed by bold text or (inside a bullet line) by a letter, so "2 * 3" stays as it is.
    Returns None when the line is not an inline bullet list.
    """
    if "`" in line:
        return None
    original = line
    line = _collapse_double_marker(line)
    stripped = line.lstrip()
    is_bullet = _is_bullet_line(stripped)
    cuts: List[int] = []
    for separator in _INLINE_SEPARATORS:
        start = 0
        while True:
            index = line.find(separator, start)
            if index < 0:
                break
            start = index + len(separator)
            following = line[start:start + 2]
            if following == "**" or (is_bullet and following[:1].isalpha()):
                if index > 0 and not line[:index].strip():
                    continue
                cuts.append(index)
    if not cuts:
        return [line] if line != original else None
    cuts = sorted(set(cuts))
    pieces: List[str] = []
    previous = 0
    for cut in cuts:
        pieces.append(line[previous:cut].strip())
        previous = cut + 3
    pieces.append(line[previous:].strip())
    pieces = [piece for piece in pieces if piece]
    if len(pieces) < 2:
        return [line] if line != original else None
    indent = line[: len(line) - len(stripped)]
    out: List[str] = []
    for position, piece in enumerate(pieces):
        if position == 0 and not is_bullet:
            out.append(indent + piece)  # text before the first separator stays as the intro line
        elif _is_bullet_line(piece):
            out.append(indent + BULLET_MARKER + piece[2:].lstrip())
        else:
            out.append(indent + BULLET_MARKER + piece)
    return out


def _repair_inline_bullets(text: str) -> str:
    """Put bullet items that the model wrote on one line onto separate lines (markers and line breaks only)."""
    out: List[str] = []
    in_code = False
    changed = False
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        pieces = None if in_code else _split_inline_bullets(line)
        if pieces is None:
            out.append(line)
        else:
            out.extend(pieces)
            changed = True
    return "\n".join(out) if changed else text


def _normalise_markers_only(text: str) -> str:
    """Convert * and bullet-dot markers to "- " and leave every other line exactly as written."""
    lines = text.replace("\r\n", "\n").split("\n")
    return "\n".join(_normalise_bullet(line) if _is_bullet_line(line.lstrip()) else line for line in lines)


def _has_link(sentence: str) -> bool:
    return "http" in sentence or "](" in sentence


def _is_closing_line(sentence: str) -> bool:
    """Links and the closing question are shown as their own lines after the bullets."""
    return _has_link(sentence) or sentence.rstrip().endswith("?")


def _lead_layout(plan: _Plan, advice: Optional[FormatAdvice]) -> Optional[str]:
    """House layout for plain prose: a bold answer line, the supporting sentences as bullets, then links/question.

    Only markers are added and the sentence order never changes. Returns None when the reply does not fit
    (the caller then uses plain bullets with one bold bullet).
    """
    if plan.has_existing_bullets:
        return None
    if advice is not None and advice.main_point not in (None, 1):
        return None  # the advisor says the key point is not the first sentence: keep it in place, in bullets
    sentences = [line[len(BULLET_MARKER):] for block in plan.out_blocks for line in block]
    closing: List[str] = []
    while len(sentences) > 1 and _is_closing_line(sentences[-1]):
        closing.insert(0, sentences.pop())
    if len(sentences) < 2:
        return None
    lead, rest = sentences[0], sentences[1:]
    if len(lead) > MAX_HIGHLIGHT_CHARS or _has_link(lead):
        return None
    parts = [f"**{lead}**"]
    parts.append("\n".join(BULLET_MARKER + sentence for sentence in rest) if len(rest) >= 2 else rest[0])
    parts.extend(closing)
    return "\n\n".join(parts)


def _format(text: str, min_sentences: int, advice: Optional[FormatAdvice] = None) -> str:
    plan = _plan(text)
    if plan is None:
        return text

    if plan.has_existing_bullets and "**" in text:
        # Already in house format (for example bold lead line + bullets): only normalise the bullet markers.
        return _normalise_markers_only(text)

    if advice is not None:
        # The advisor judged the reply: no bullets means the reply stays exactly as written.
        if not advice.use_bullets:
            return text
        if not plan.has_existing_bullets and plan.sentence_count < 2:
            return text
    # Rule-based fallback: short replies (one-liners, quick acknowledgements, one question) stay plain prose.
    elif not plan.has_existing_bullets and (
        plan.sentence_count < min_sentences or plan.prose_chars < MIN_PROSE_CHARS
    ):
        return text

    if "**" not in text:
        layout = _lead_layout(plan, advice)
        if layout is not None:
            if _letters_and_digits(layout) != _letters_and_digits(text):
                logger.warning("reply_format_rejected: content changed, original reply kept")
                return text
            return layout

    flat: List[str] = []
    for block in plan.out_blocks:
        flat.extend(block)
    if "**" not in text:
        chosen = _flat_index_of_item(flat, plan.intro_indexes, advice.main_point) if advice else None
        if chosen is None or not _highlight_line(flat, chosen):
            _highlight_first_point(flat, plan.intro_indexes)

    rebuilt: List[str] = []
    cursor = 0
    for block in plan.out_blocks:
        rebuilt.append("\n".join(flat[cursor:cursor + len(block)]))
        cursor += len(block)
    result = "\n\n".join(rebuilt)

    # Safety net: only markers may change, never the words.
    if _letters_and_digits(result) != _letters_and_digits(text):
        logger.warning("reply_format_rejected: content changed, original reply kept")
        return text
    return result


def _flat_index_of_item(flat: List[str], intro_indexes: set, item_number: Optional[int]) -> Optional[int]:
    """Map the advisor's 1-based item number to a line index (intro lines are not numbered)."""
    if not isinstance(item_number, int) or item_number < 1:
        return None
    seen = 0
    for idx in range(len(flat)):
        if idx in intro_indexes:
            continue
        seen += 1
        if seen == item_number:
            return idx
    return None


def format_reply(
    text: str,
    *,
    skip: bool = False,
    min_sentences: int = DEFAULT_MIN_SENTENCES,
    advice: Optional[FormatAdvice] = None,
) -> str:
    """Return the reply in the house format. Never raises and never changes any words.

    ``advice`` (from the LLM advisor) decides whether to use bullets and which item to bold; without it the
    rule-based defaults apply.
    """
    if skip or not is_enabled() or not isinstance(text, str) or not text.strip():
        return text
    try:
        repaired = _repair_inline_bullets(_repair_inline_numbered_lists(text))
        if _letters_and_digits(repaired) != _letters_and_digits(text):
            repaired = text  # safety net: layout repairs never change words
        return _format(repaired, min_sentences, advice)
    except Exception:  # fail open: a formatting problem must never break a reply
        logger.exception("reply_format_failed: original reply kept")
        return text