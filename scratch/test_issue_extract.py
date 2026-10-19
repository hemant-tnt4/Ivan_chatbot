import re

pattern = re.compile(
    r"^(?:(?:i'd\s+like\s+to|i\s+would\s+like\s+to|i'd|i\s+would|i\s+want\s+to|can\s+i|could\s+i|please)\s+)?"
    r"(?:book|schedule|set\s+up|make|arrange)\s+(?:an?\s+)?(?:appointment|consultation|meeting|call|time|slot)\s*"
    r"(?:with\s+(?:nav|him))?\.?$",
    re.IGNORECASE
)

phrases = [
    "I'd like to book an appointment with Nav.",
    "Can I book an appointment with Nav?",
    "I want to schedule an appointment with Nav.",
    "Book an appointment with Nav",
    "I'd like to book an appointment",
    "Schedule an appointment",
    "Set up a meeting with Nav",
    "Please book an appointment with Nav",
    "We want to discuss our enterprise AI governance.",
    "AI governance and legacy modernisation",
]

for p in phrases:
    cand = p.strip().rstrip(".?")
    is_pure = bool(pattern.search(cand))
    print(f"'{p}' -> pure booking: {is_pure}")
