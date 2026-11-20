"""Central loop guard, applied to every assistant reply regardless of source.

Two signals, because real loops are not always literal repeats (the Ivan session
re-asked for details in three different wordings):
  1. near-duplicate of a recent reply
  2. N consecutive field prompts with no field saved
"""

from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import StrEnum
import re


class ReplyKind(StrEnum):
    ANSWER = "answer"
    FIELD_PROMPT = "field_prompt"
    BOOKING_ACTION = "booking_action"
    REFUSAL = "refusal"


class Verdict(StrEnum):
    OK = "ok"
    REGENERATE = "regenerate"      # near-duplicate: regenerate once
    ESCALATE = "escalate"          # stuck: offer a way out (direct contact)


@dataclass(frozen=True)
class Turn:
    reply: str
    kind: ReplyKind
    fields_saved: int = 0


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", text.lower())).strip()


def is_near_duplicate(candidate: str, recent: list[str], threshold: float = 0.9) -> bool:
    c = normalize(candidate)
    return any(SequenceMatcher(None, c, normalize(r)).ratio() >= threshold for r in recent)


def no_progress_streak(history: list[Turn]) -> int:
    n = 0
    for t in reversed(history):
        if t.kind == ReplyKind.FIELD_PROMPT and t.fields_saved == 0:
            n += 1
        else:
            break
    return n


def check_reply(candidate: str, kind: ReplyKind, history: list[Turn], *,
                max_no_progress: int = 2, window: int = 3) -> Verdict:
    if is_near_duplicate(candidate, [t.reply for t in history[-window:]]):
        return Verdict.REGENERATE
    streak = no_progress_streak(history) + (1 if kind == ReplyKind.FIELD_PROMPT else 0)
    if streak > max_no_progress:
        return Verdict.ESCALATE
    return Verdict.OK