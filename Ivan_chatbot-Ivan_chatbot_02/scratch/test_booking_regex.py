import re

EXPLICIT_BOOKING_PATTERN = re.compile(
    r"\b(?:(?:book|schedule|set\s+up|arrange)\s+(?:an?\s+)?(?:appointment|consultation|slot)|"
    r"(?:book|schedule)\s+(?:a\s+)?(?:meeting|call|time)\s+with\s+(?:nav|him)|"
    r"(?:book|schedule)\s+(?:with\s+)?(?:nav|him)|"
    r"(?:appointment|consultation)\s+with\s+(?:nav|him)|"
    r"(?:i'd|i\s+would|can\s+i|want\s+to|like\s+to)\s+(?:book|schedule)\s+(?:an?\s+)?(?:appointment|meeting|consultation|call|time))\b",
    re.IGNORECASE
)

IMPLICIT_TALK_NAV_PATTERN = re.compile(
    r"\b(?:(?:want\s+to|like\s+to|would\s+like\s+to|hope\s+to|wish\s+to|can\s+i|could\s+i)\s+"
    r"(?:discuss\s+(.+?)\s+with\s+(?:nav|him)|speak\s+(?:with|to)\s+(?:nav|him)|talk\s+to\s+(?:nav|him)|meet\s+(?:with\s+)?(?:nav|him)|have\s+a\s+(?:chat|call|conversation|meeting)\s+with\s+(?:nav|him)|connect\s+with\s+(?:nav|him))|"
    r"discuss\s+(.+?)\s+with\s+(?:nav|him))\b",
    re.IGNORECASE
)

explicit_test_cases = [
    "I'd like to book an appointment with Nav.",
    "Can I schedule an appointment with Nav?",
    "Book an appointment with Nav",
    "I want to book an appointment.",
    "Schedule a consultation with Nav.",
    "Can I book time with Nav?",
    "I'd like to schedule a call with Nav.",
]

implicit_test_cases = [
    "I want to discuss my company's AI strategy with Nav.",
    "I'd like to discuss digital transformation with Nav.",
    "I want to speak with Nav.",
    "Can I talk to Nav?",
    "I would like to have a conversation with Nav.",
]

general_test_cases = [
    "Who is Nav?",
    "What is Nav's LinkedIn?",
    "What does Nav do?",
    "Tell me about Nav's background.",
    "What is the MATURITY Code?",
    "How does Nav approach AI governance?",
]

print("--- EXPLICIT TEST CASES ---")
for tc in explicit_test_cases:
    is_exp = bool(EXPLICIT_BOOKING_PATTERN.search(tc))
    print(f"[{'PASS' if is_exp else 'FAIL'}] '{tc}' -> Explicit: {is_exp}")

print("\n--- IMPLICIT TEST CASES ---")
for tc in implicit_test_cases:
    is_exp = bool(EXPLICIT_BOOKING_PATTERN.search(tc))
    is_imp = bool(IMPLICIT_TALK_NAV_PATTERN.search(tc))
    print(f"[{'PASS' if (not is_exp and is_imp) else 'FAIL'}] '{tc}' -> Explicit: {is_exp}, Implicit: {is_imp}")

print("\n--- GENERAL TEST CASES ---")
for tc in general_test_cases:
    is_exp = bool(EXPLICIT_BOOKING_PATTERN.search(tc))
    is_imp = bool(IMPLICIT_TALK_NAV_PATTERN.search(tc))
    print(f"[{'PASS' if (not is_exp and not is_imp) else 'FAIL'}] '{tc}' -> Explicit: {is_exp}, Implicit: {is_imp}")
