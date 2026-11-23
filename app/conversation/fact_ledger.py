"""Exact-Fact Ledger for Ivan Chatbot.

Provides persistent, conversation-scoped storage for explicit facts extracted
from user messages with exact figures, units, currency, source references,
and explicit correction provenance.
"""
from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional,Tuple
import uuid

from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import logger
from app.db.models import ConversationFactModel, ConversationModel


class ConversationFact(BaseModel):
    """Structured, conversation-scoped exact fact."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    conversation_id: str
    category: str  # financial, metric, revenue_target, balance_sheet, operational, identity, preference
    key: str  # normalized unique key within category
    label: str  # human-readable label
    original_value: str
    normalized_value: str
    numeric_value: Optional[float] = None
    unit: Optional[str] = None
    currency: Optional[str] = None
    source_message_id: Optional[str] = None
    source_turn: Optional[int] = None
    source_excerpt: Optional[str] = None
    source_attribution: str = "user_stated"  # user_stated, calculated, inferred, retrieved
    status: str = "active"  # active, superseded, disputed
    confidence: float = 1.0
    correction_status: str = "original"  # original, corrected, superseded
    supersedes_fact_id: Optional[str] = None
    previous_value: Optional[str] = None
    previous_formatted: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict)


CURRENCY_MAP = {
    "$": "$", "£": "£", "€": "€", "¥": "¥", "₹": "₹",
    "usd": "$", "gbp": "£", "eur": "€", "jpy": "¥", "inr": "₹",
    "cad": "CAD", "aud": "AUD", "chf": "CHF"
}

KNOWN_UNITS = {
    "%", "percent", "percentage",
    "x", "×", "fold", "-fold",
    "ms", "millisecond", "milliseconds",
    "s", "sec", "secs", "second", "seconds",
    "m", "min", "mins", "minute", "minutes",
    "h", "hr", "hrs", "hour", "hours",
    "d", "day", "days",
    "w", "wk", "wks", "week", "weeks",
    "mo", "mos", "month", "months",
    "y", "yr", "yrs", "year", "years",
    "agent", "agents", "rep", "reps",
    "user", "users", "customer", "customers", "client", "clients",
    "employee", "employees", "staff", "engineer", "engineers", "people",
    "lead", "leads", "ticket", "tickets", "order", "orders",
    "pt", "pts", "point", "points", "story point", "story points",
    "server", "servers", "node", "nodes", "instance", "instances",
    "cluster", "clusters", "pod", "pods",
    "kb", "mb", "gb", "tb", "kwh", "mwh",
    "tps", "qps", "rps", "rpm", "fps",
    "store", "stores", "warehouse", "warehouses", "branch", "branches",
    "region", "regions", "unit", "units", "item", "items",
    "lakh", "lakhs", "lac", "lacs", "crore", "crores", "cr"
}

SUBJECT_STOPWORDS = {
    "our", "my", "the", "a", "an", "this", "that", "these", "those",
    "current", "currently", "overall", "total", "estimated", "actual",
    "approximate", "latest", "new", "we", "we've", "i", "i've"
}

INVALID_SUBJECT_WORDS = {
    "step", "steps", "item", "items", "page", "pages", "version", "versions",
    "question", "questions", "option", "options", "thing", "things",
    "minute", "minutes", "hour", "hours", "day", "days", "time", "times"
}


def _clean_subject_phrase(raw_subj: str) -> Tuple[str, str, str]:
    """Clean a raw subject phrase into (title_label, snake_case_key, category)."""
    raw_subj = re.sub(r"^(?:and|while|but|also|however|in\s+addition|plus|we\s+have\s+a|we\s+have|i\s+have)\s+", "", raw_subj.strip(), flags=re.IGNORECASE)
    words = raw_subj.strip().split()
    while words and words[0].lower() in SUBJECT_STOPWORDS:
        words.pop(0)
    cleaned = " ".join(words).strip()
    if not cleaned or len(cleaned) < 2:
        return "", "", "general"

    first_w = cleaned.lower().split()[0]
    if first_w in INVALID_SUBJECT_WORDS or cleaned.lower() in ("i", "we", "you", "they", "he", "she", "it"):
        return "", "", "invalid"
    if any(w in cleaned.lower() for w in ("step", "option", "question")):
        return "", "", "invalid"

    title = " ".join(w.capitalize() if not w.isupper() else w for w in cleaned.split())
    key = re.sub(r"[^\w\s]", "", cleaned.lower())
    key = re.sub(r"\s+", "_", key.strip())

    lower = cleaned.lower()
    if any(w in lower for w in ("spend", "budget", "cost", "revenue", "funding", "burn", "capital", "expenditure", "price", "valuation")):
        cat = "financial"
    elif any(w in lower for w in ("deadline", "date", "launch", "release", "milestone", "timeline", "schedule", "founding", "founded", "established", "inception", "incorporation")):
        cat = "timeline"
    elif any(w in lower for w in ("uptime", "latency", "latency", "qps", "tps", "bandwidth", "storage", "server", "cpu", "memory")):
        cat = "technical"
    elif any(w in lower for w in ("headcount", "agents", "staff", "employees", "team", "hire")):
        cat = "operational"
    else:
        cat = "metric"

    return title, key, cat


def _parse_val_details(val_text: str) -> Tuple[Optional[float], Optional[str], Optional[str], str]:
    """Parse value text into (numeric_value, unit, currency, normalized_value)."""
    text = val_text.strip().rstrip(".,;:")
    # Strip any trailing conjunctions or prepositions captured by regex
    text = re.sub(r"\s+\b(?:and|or|while|but|also|with|at|to|from)\b.*$", "", text, flags=re.IGNORECASE).strip()
    curr: Optional[str] = None
    unit: Optional[str] = None

    m_sym = re.match(r"^([$£€¥₹])", text)
    if m_sym:
        curr = CURRENCY_MAP.get(m_sym.group(1))
        text = text[len(m_sym.group(1)):].strip()

    m_code = re.search(r"\b(USD|EUR|GBP|CAD|AUD|INR|JPY|CHF)\b", text, re.IGNORECASE)
    if m_code:
        curr = CURRENCY_MAP.get(m_code.group(1).lower())
        text = re.sub(r"\b(USD|EUR|GBP|CAD|AUD|INR|JPY|CHF)\b", "", text, flags=re.IGNORECASE).strip()

    if "%" in text or re.search(r"\b(?:percent|percentage)\b", text, re.IGNORECASE):
        unit = "%"
        text = re.sub(r"(?:%|\bpercent(?:age)?\b)", "", text, flags=re.IGNORECASE).strip()
    elif re.search(r"(?:\d|\.)\s*(?:x|×|-fold)\b", text, re.IGNORECASE):
        unit = "x"
        text = re.sub(r"(?:x|×|-fold)\b", "", text, flags=re.IGNORECASE).strip()
    else:
        for u in sorted(KNOWN_UNITS, key=len, reverse=True):
            m_u = re.search(r"\b" + re.escape(u) + r"$", text, re.IGNORECASE)
            if m_u:
                unit = u
                text = text[:m_u.start()].strip()
                break

    clean_num = text.replace(",", "").strip()
    multiplier = 1.0
    if re.search(r"\b(?:billion|b)\b", clean_num, re.IGNORECASE):
        multiplier = 1_000_000_000.0
        clean_num = re.sub(r"\b(?:billion|b)\b", "", clean_num, flags=re.IGNORECASE).strip()
    elif re.search(r"\b(?:million|m)\b", clean_num, re.IGNORECASE):
        multiplier = 1_000_000.0
        clean_num = re.sub(r"\b(?:million|m)\b", "", clean_num, flags=re.IGNORECASE).strip()
    elif re.search(r"\b(?:thousand|k)\b", clean_num, re.IGNORECASE):
        multiplier = 1_000.0
        clean_num = re.sub(r"\b(?:thousand|k)\b", "", clean_num, flags=re.IGNORECASE).strip()

    # Fallback for unfamiliar units (arbitrary domain units like 'widgets', 'rpm', 'fps')
    if unit is None:
        m_unfamiliar = re.search(r"[+-]?\d+(?:\.\d+)?\s*([A-Za-z/]+(?:\s+[A-Za-z/]+)?)$", clean_num)
        if m_unfamiliar:
            cand_unit = m_unfamiliar.group(1).strip()
            if cand_unit.lower() not in ("k", "m", "b", "thousand", "million", "billion", "and", "or", "to", "from", "at", "with"):
                unit = cand_unit
                clean_num = clean_num[:m_unfamiliar.start(1)].strip()

    num_val = None
    try:
        m_num = re.search(r"[+-]?\d+(?:\.\d+)?", clean_num)
        if m_num:
            num_val = float(m_num.group(0)) * multiplier
    except (ValueError, TypeError):
        num_val = None

    if curr and unit and num_val is not None:
        norm_val = f"{curr}{int(num_val):,} {unit}" if num_val.is_integer() else f"{curr}{num_val:,} {unit}"
    elif curr and num_val is not None:
        norm_val = f"{curr}{int(num_val):,}" if num_val.is_integer() else f"{curr}{num_val:,}"
    elif unit and num_val is not None:
        if unit in ("%", "x"):
            norm_val = f"{int(num_val)}{unit}" if num_val.is_integer() else f"{num_val}{unit}"
        else:
            norm_val = f"{int(num_val)} {unit}" if num_val.is_integer() else f"{num_val} {unit}"
    else:
        norm_val = val_text.strip()

    return num_val, unit, curr, norm_val


def _parse_numeric_amount(text: str) -> Optional[float]:
    """Normalize monetary or numeric string to float across all currencies and signs."""
    if not text:
        return None
    num_val, _, _, _ = _parse_val_details(text)
    return num_val



def _is_hypothetical_or_conditional(text: str, start: int, end: int) -> bool:
    """Check if the matched span is in a hypothetical, speculative, or conditional context."""
    if not text:
        return False
    # Find sentence boundaries enclosing the match
    sent_delims = (".", "!", "?", "\n", ";")
    sent_start = 0
    for i in range(start - 1, -1, -1):
        if text[i] in sent_delims:
            sent_start = i + 1
            break
    sent_end = len(text)
    for i in range(end, len(text)):
        if text[i] in sent_delims:
            sent_end = i + 1
            break
    sentence = text[sent_start:sent_end].strip()

    # 1. Introductory sentence-level hypothetical frames:
    intro_hypo = re.search(
        r"^(?:hypothetically|suppose|supposing|let's\s+say|say\s+that|imagine|imagining|what\s+if|what\s+(?:would|could|might)\s+happen|assuming|assume|in\s+the\s+event|consider\s+if|maybe|perhaps|possibly|not\s+sure\s+if|unsure\s+if)\b",
        sentence,
        re.IGNORECASE
    )
    if intro_hypo:
        return True

    # 2. Check clause prefix leading up to the match span
    prefix_to_match = text[sent_start:start].lower()
    clause_hypo_patterns = [
        r"\bwhat\s+if\b",
        r"\bwhat\s+(?:would|could|might)\s+happen\b",
        r"\b(?:suppose|supposing)\b",
        r"\b(?:assume|assuming)\b",
        r"\bhypothetically\b",
        r"\blet'?s\s+say\b",
        r"\b(?:imagine|imagining)\b",
        r"\bif\s+(?:our|my|we|the|a|an|it|there)\b",
        r"\b(?:maybe|perhaps|possibly)\b",
        r"\b(?:not\s+sure\s+if|unsure\s+if|wondering\s+if)\b",
        r"\bjust\s+an\s+example\b",
        r"\bas\s+an\s+example\b",
        r"\bfor\s+example\b",
    ]
    for pat in clause_hypo_patterns:
        if re.search(pat, prefix_to_match):
            return True

    # 3. Check if the matched span itself contains conditional framing
    match_span_text = text[start:end].lower()
    if re.search(r"\b(?:if\s+(?:our|my|we|the|a|an|it|there)|what\s+if|suppose|assuming|maybe|perhaps|possibly|not\s+sure\s+if|unsure\s+if)\b", match_span_text):
        return True

    # 4. Questions inquiring if a metric would / could / should be a certain value
    if sentence.endswith("?") and re.search(r"\b(?:would|could|should|might|what\s+if)\b", sentence.lower()):
        return True

    return False


def extract_facts_from_message(
    message: str,
    conversation_id: str,
    turn: Optional[int] = None,
    message_id: Optional[str] = None
) -> List[ConversationFact]:
    """
    Deterministically extract explicit user facts from message text.
    Preserves exact figures, units, currency, source turn, and source excerpt.
    """
    if not message or not isinstance(message, str):
        return []

    facts: List[ConversationFact] = []
    seen_keys = set()
    seen_spans: List[Tuple[int, int]] = []

    def _is_overlapping(start: int, end: int) -> bool:
        return any(max(start, s[0]) < min(end, s[1]) for s in seen_spans)

    # 1. Financial facts
    financial_definitions = [
        (
            "annual_burn",
            "Annual Burn",
            r"(?:annual\s+burn(?: rate)?|burn rate(?: annually)?|burn(?:ing)?(?: rate)?)\s*(?:is|was|of|:|came\s+to|reached|were|totaled|totalled)?\s*(\$\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|million|billion|thousand))?)",
            "$",
        ),
        (
            "small_funding",
            "Small Funding",
            r"(?:small\s+funding|small\s+round|seed\s+funding|pre-seed|angel\s+round)\s*(?:is|was|of|:|raised|came\s+to|reached|were|totaled|totalled)?\s*(\$\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|million|billion|thousand))?)",
            "$",
        ),
        (
            "institutional_funding",
            "Institutional Funding",
            r"(?:institutional\s+funding|institutional\s+round|venture\s+funding)\s*(?:is|was|of|:|raised|came\s+to|reached|were|totaled|totalled)?\s*(\$\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|million|billion|thousand))?)",
            "$",
        ),
        (
            "marketing_expenditure",
            "Marketing Expenditure",
            r"(?:marketing\s+expenditure|marketing\s+spend(?:ing)?|marketing\s+budget)\s*(?:is|was|of|:|came\s+to|reached|were|totaled|totalled)?\s*(\$\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|million|billion|thousand))?)",
            "$",
        ),
        (
            "wasted_initiatives",
            "Wasted Initiatives",
            r"(?:wasted\s+initiatives?(?:\s+expenditure)?|wasted\s+spend(?:ing)?|wasted\s+investment)\s*(?:is|was|of|:|came\s+to|reached|were|totaled|totalled)?\s*(\$\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|million|billion|thousand))?)",
            "$",
        ),
    ]

    for key, label, pattern, curr in financial_definitions:
        m = re.search(pattern, message, re.IGNORECASE)
        if m and key not in seen_keys:
            if _is_hypothetical_or_conditional(message, m.start(), m.end()):
                continue
            seen_spans.append((m.start(), m.end()))
            raw_val = m.group(1).strip()
            num_val = _parse_numeric_amount(raw_val)
            norm_val = str(int(num_val)) if num_val is not None and num_val.is_integer() else str(num_val or raw_val)
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category="financial",
                key=key,
                label=label,
                original_value=raw_val,
                normalized_value=norm_val,
                numeric_value=num_val,
                currency=curr,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add(key)

    # 2. Percentage metrics (e.g. CAC reduction)
    cac_match = re.search(
        r"(?:cac\s+reduction|reduction\s+in\s+cac|cac\s+decreas(?:e|ed)|reduced\s+cac)\s*(?:by|of|is|:)?\s*(\d+(?:\.\d+)?\s*(?:%|percent))",
        message,
        re.IGNORECASE
    )
    if not cac_match:
        cac_match = re.search(
            r"\b(\d+(?:\.\d+)?\s*(?:%|percent))\s+(?:cac\s+reduction|reduction\s+in\s+cac)",
            message,
            re.IGNORECASE
        )
    if cac_match and "cac_reduction" not in seen_keys:
        if not _is_hypothetical_or_conditional(message, cac_match.start(), cac_match.end()):
            seen_spans.append((cac_match.start(), cac_match.end()))
            raw_val = cac_match.group(1).strip()
            num_str = re.sub(r"[^\d.]", "", raw_val)
            num_val = float(num_str) if num_str else None
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category="metric",
                key="cac_reduction",
                label="CAC Reduction",
                original_value=raw_val,
                normalized_value=f"{num_str}%" if num_str else raw_val,
                numeric_value=num_val,
                unit="%",
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=cac_match.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add("cac_reduction")

    # 3. Planned Revenue Target / Multipliers
    rev_target_match = re.search(
        r"(?:planned\s+revenue\s+target|revenue\s+target|planned\s+revenue|revenue\s+goal)\s*(?:is|of|:)?\s*(\d+(?:\.\d+)?\s*(?:x|×|-fold))",
        message,
        re.IGNORECASE
    )
    if rev_target_match and "revenue_target" not in seen_keys:
        if not _is_hypothetical_or_conditional(message, rev_target_match.start(), rev_target_match.end()):
            seen_spans.append((rev_target_match.start(), rev_target_match.end()))
            raw_val = rev_target_match.group(1).strip()
            num_str = re.sub(r"[^\d.]", "", raw_val)
            num_val = float(num_str) if num_str else None
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category="revenue_target",
                key="revenue_target",
                label="Revenue Target",
                original_value=raw_val,
                normalized_value=f"{num_str}x" if num_str else raw_val,
                numeric_value=num_val,
                unit="x",
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=rev_target_match.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add("revenue_target")

    # 4. Balance Sheet Structure
    bs_match = re.search(
        r"\bassets\s*(?:equal|equals|=|match|balance)\s*liabilities\b",
        message,
        re.IGNORECASE
    )
    if bs_match and "balance_sheet_structure" not in seen_keys:
        if not _is_hypothetical_or_conditional(message, bs_match.start(), bs_match.end()):
            seen_spans.append((bs_match.start(), bs_match.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category="balance_sheet",
                key="balance_sheet_structure",
                label="Balance Sheet Structure",
                original_value=bs_match.group(0).strip(),
                normalized_value="assets equal liabilities",
                numeric_value=None,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=bs_match.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add("balance_sheet_structure")

    # 5. Identity & Style preferences
    name_m = re.search(r"\b(?:my name is|call me|i am|i'm)\s+([A-Z][A-Za-z'’-]*(?:\s+[A-Z][A-Za-z'’-]*){0,2})", message, re.IGNORECASE)
    if name_m and "name" not in seen_keys:
        cand = name_m.group(1).strip()
        words = cand.lower().split()
        first_w = words[0] if words else ""
        from app.conversation.user_memory import _INVALID_NAME_WORDS
        if (
            first_w not in ("not", "no", "never", "just", "so", "very", "really", "also", "none")
            and not _INVALID_NAME_WORDS.search(cand)
            and not any(w.endswith("ing") for w in words)
            and not any(w in ("a", "an", "the", "in", "on", "at", "for", "to", "of", "with", "so", "you", "me") for w in words)
            and len(words) >= 1
            and len(cand) >= 2
            and not _is_hypothetical_or_conditional(message, name_m.start(), name_m.end())
        ):
            seen_spans.append((name_m.start(), name_m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category="identity",
                key="name",
                label="User Name",
                original_value=cand,
                normalized_value=cand,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=name_m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add("name")

    comp_m = re.search(
        r"\b(?:i work at|i work for|my company is|our company is|i represent)\s+"
        r"([A-Za-z0-9][A-Za-z0-9&'’.-]*(?:\s+[A-Za-z0-9][A-Za-z0-9&'’.-]*){0,5})"
        r"|\b(?:(?:CTO|CEO|COO|CIO|CFO|CMO|founder|co-founder|director|head|vp|manager|lead)\s+(?:at|of|for))\s+"
        r"([A-Za-z0-9][A-Za-z0-9&'’.-]*(?:\s+[A-Za-z0-9][A-Za-z0-9&'’.-]*){0,5})"
        r"|\b([A-Za-z0-9][A-Za-z0-9&'’-]*(?:\s+[A-Za-z0-9][A-Za-z0-9&'’-]*){0,3}\s+(?:Pvt\s+Ltd|Ltd|Inc|LLC|Corp|Corporation))\b",
        message,
        re.IGNORECASE
    )
    if comp_m and "company" not in seen_keys:
        cand = (comp_m.group(1) or (comp_m.group(2) if len(comp_m.groups()) > 1 else None) or (comp_m.group(3) if len(comp_m.groups()) > 2 else None))
        if cand:
            cand = re.split(r"[.,;:!?\n]|\b(?:we|our|my|and|with|having|who)\b", cand, flags=re.IGNORECASE)[0].strip()
            cand = re.sub(r"^(?:the\s+)?(?:CTO|CEO|COO|CIO|CFO|CMO|founder|co-founder|director|head|vp|manager|lead)?\s*(?:at|of|for)?\s*", "", cand, flags=re.IGNORECASE).strip()
            cand = cand.rstrip(",")
            if len(cand) >= 2 and not _is_hypothetical_or_conditional(message, comp_m.start(), comp_m.end()):
                from app.booking.service import AppointmentBookingService
                if AppointmentBookingService.is_valid_company_name(cand):
                    seen_spans.append((comp_m.start(), comp_m.end()))
                    facts.append(ConversationFact(
                        conversation_id=conversation_id,
                        category="identity",
                        key="company",
                        label="Company Name",
                        original_value=cand,
                        normalized_value=cand,
                        source_message_id=message_id,
                        source_turn=turn,
                        source_excerpt=comp_m.group(0).strip(),
                        source_attribution="user_stated"
                    ))
                    seen_keys.add("company")

    role_m = re.search(
        r"\b(?:i am the|i'm the|i am a|i'm a|my role is|as the|serving as)\s+"
        r"((?:Chief\s+[A-Za-z]+\s+Officer|CTO|CEO|COO|CIO|CFO|CMO|VP(?:\s+of)?\s+[A-Za-z]+|Director(?:\s+of)?\s+[A-Za-z]+|Head\s+of\s+[A-Za-z]+|Product\s+Manager|Engineering\s+Lead|Founder|Co-Founder))\b"
        r"|\b(CTO|CEO|COO|CIO|CFO|CMO)\b",
        message,
        re.IGNORECASE
    )
    if role_m and "role" not in seen_keys:
        cand = (role_m.group(1) or role_m.group(2)).strip()
        if not _is_hypothetical_or_conditional(message, role_m.start(), role_m.end()):
            seen_spans.append((role_m.start(), role_m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category="identity",
                key="role",
                label="User Role",
                original_value=cand,
                normalized_value=cand,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=role_m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add("role")

    budget_m = re.search(
        r"\b(?:have\s+(?:a\s+)?|with\s+(?:a\s+)?|our\s+budget\s+is\s+|my\s+budget\s+is\s+|on\s+(?:a\s+)?)"
        r"(limited|tight|modest|restricted|small|fixed|shoestring|constrained)\s+budget\b|"
        r"\bbudget\s+is\s+(limited|tight|modest|restricted|small|fixed|shoestring|constrained)\b",
        message,
        re.IGNORECASE
    )
    if budget_m and "budget_constraint" not in seen_keys:
        cand = (budget_m.group(1) or budget_m.group(2)).strip().lower()
        if not _is_hypothetical_or_conditional(message, budget_m.start(), budget_m.end()):
            seen_spans.append((budget_m.start(), budget_m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category="financial",
                key="budget_constraint",
                label="Budget Constraint",
                original_value=cand,
                normalized_value=cand,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=budget_m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add("budget_constraint")

    obj_m = re.search(
        r"\b(?:want\s+to|looking\s+to|aiming\s+to|goal\s+is\s+to|objective\s+is\s+to|like\s+to|need\s+to)\s+"
        r"((?:efficiently\s+)?integrate\s+ai\s+into\s+[^.!?\n,]{2,80}|improve\s+[^.!?\n,]{2,80}|automate\s+[^.!?\n,]{2,80})",
        message,
        re.IGNORECASE
    )
    if obj_m and "business_objective" not in seen_keys:
        cand = obj_m.group(1).strip()
        if not _is_hypothetical_or_conditional(message, obj_m.start(), obj_m.end()):
            seen_spans.append((obj_m.start(), obj_m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category="operational",
                key="business_objective",
                label="Business Objective",
                original_value=cand,
                normalized_value=cand,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=obj_m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add("business_objective")

    if re.search(r"\b(?:cx|customer\s+experience)\b", message, re.IGNORECASE) and "focus_department" not in seen_keys:
        facts.append(ConversationFact(
            conversation_id=conversation_id,
            category="operational",
            key="focus_department",
            label="Focus Department",
            original_value="Customer Experience (CX)",
            normalized_value="Customer Experience (CX)",
            source_message_id=message_id,
            source_turn=turn,
            source_excerpt="CX",
            source_attribution="user_stated"
        ))
        seen_keys.add("focus_department")

    pref_m = re.search(r"\b(?:i prefer|i like|please use|please keep)\s+([^.!?\n]{2,160})", message, re.IGNORECASE)
    if pref_m and "preference" not in seen_keys:
        if not _is_hypothetical_or_conditional(message, pref_m.start(), pref_m.end()):
            seen_spans.append((pref_m.start(), pref_m.end()))
            cand = pref_m.group(1).strip().rstrip(",")
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category="preference",
                key="preference",
                label="Response Preference",
                original_value=cand,
                normalized_value=cand,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=pref_m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add("preference")
    # 6. Generalized Numerical Fact Extraction (Domain-Independent Layer)
    clean_msg = message
    if re.match(r"^\s*(?:step\s*)?\d+[.):]\s*", clean_msg, re.IGNORECASE):
        clean_msg = re.sub(r"^\s*(?:step\s*)?\d+[.):]\s*", "", clean_msg, flags=re.IGNORECASE)

    # 5b. Explicit Corrections & Numerical Updates
    # e.g. "Month 3 revenue was subsequently corrected from ₹36 lakh to ₹41 lakh."
    # e.g. "Month 3 revenue was subsequently corrected to ₹41 lakh."
    # e.g. "Month 2 closing customers was corrected to 220."
    corr_pattern1 = re.compile(
        r"([A-Za-z0-9\s'-]{2,35}?)\s+(?:was|were|is|has\s+been)?\s*(?:subsequently|later)?\s*(?:corrected|updated|revised)\s+(?:from)\s+([$£€¥₹]?\s*[+-]?\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|b|million|billion|thousand|lakh|lacs?|crore|cr))?(?:\s*(?:%|x|×|[A-Za-z/]+))?)\s+(?:to)\s+([$£€¥₹]?\s*[+-]?\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|b|million|billion|thousand|lakh|lacs?|crore|cr))?(?:\s*(?:%|x|×|[A-Za-z/]+))?)",
        re.IGNORECASE
    )
    for m in corr_pattern1.finditer(clean_msg):
        if _is_overlapping(m.start(), m.end()):
            continue
        raw_subj = m.group(1).strip()
        from_val = m.group(2).strip()
        to_val = m.group(3).strip()
        title, key, cat = _clean_subject_phrase(raw_subj)
        if title and key and cat != "invalid" and key not in seen_keys:
            num_val, unit, curr, norm_val = _parse_val_details(to_val)
            seen_spans.append((m.start(), m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category=cat,
                key=key,
                label=title,
                original_value=to_val,
                normalized_value=norm_val,
                numeric_value=num_val,
                unit=unit,
                currency=curr,
                previous_value=from_val,
                previous_formatted=from_val,
                correction_status="corrected",
                status="active",
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add(key)

    corr_pattern2 = re.compile(
        r"([A-Za-z0-9\s'-]{2,35}?)\s+(?:was|were|is|has\s+been)?\s*(?:subsequently|later)?\s*(?:corrected|updated|revised)\s+(?:to)\s+([$£€¥₹]?\s*[+-]?\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|b|million|billion|thousand|lakh|lacs?|crore|cr))?(?:\s*(?:%|x|×|[A-Za-z/]+))?)",
        re.IGNORECASE
    )
    for m in corr_pattern2.finditer(clean_msg):
        if _is_overlapping(m.start(), m.end()):
            continue
        raw_subj = m.group(1).strip()
        to_val = m.group(2).strip()
        title, key, cat = _clean_subject_phrase(raw_subj)
        if title and key and cat != "invalid" and key not in seen_keys:
            num_val, unit, curr, norm_val = _parse_val_details(to_val)
            seen_spans.append((m.start(), m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category=cat,
                key=key,
                label=title,
                original_value=to_val,
                normalized_value=norm_val,
                numeric_value=num_val,
                unit=unit,
                currency=curr,
                correction_status="corrected",
                status="active",
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add(key)

    # 5c. Period-Scoped Multi-Metric Facts (e.g. "Month 1: opening 225, acquired 30, lost 15, reported closing 240")
    period_pattern = re.compile(
        r"(?<!\d\s)\b(?:(?:in|for|during)\s+)?(?:(month\s*\d+|m\d+|quarter\s*[1-4]|q[1-4]|year\s*\d{4}|h[1-2])\b(?:\s*[:,\-–—]|\s+(?:customer\s+data|customers?|metrics?|figures?|numbers?|data))?|(january|february|march|april|may|june|july|august|september|october|november|december)\b(?:\s*[:\-–—]|\s+(?:customer\s+data|customers?|metrics?|figures?|numbers?|data)))",
        re.IGNORECASE
    )
    for p_match in period_pattern.finditer(clean_msg):
        if _is_overlapping(p_match.start(), p_match.end()) or _is_hypothetical_or_conditional(clean_msg, p_match.start(), p_match.end()):
            continue
        raw_period = (p_match.group(1) or p_match.group(2)).strip()
        period_title = " ".join(w.capitalize() if not w.isupper() else w for w in raw_period.split())
        period_slug = re.sub(r"[^\w\s]", "", raw_period.lower())
        period_slug = re.sub(r"\s+", "_", period_slug.strip())

        rest_start = p_match.end()
        # Find clause boundary (period, semicolon, newline, or next period header)
        rest_end = len(clean_msg)
        for d in (".", ";", "\n"):
            pos = clean_msg.find(d, rest_start)
            if pos != -1 and pos < rest_end:
                rest_end = pos
        next_p = period_pattern.search(clean_msg, rest_start)
        if next_p and next_p.start() < rest_end:
            rest_end = next_p.start()

        clause = clean_msg[rest_start:rest_end].strip()
        if not clause:
            continue
        # Skip if the clause is an explicit correction statement (handled by Section 5b)
        if re.search(r"\b(?:corrected|updated|revised)\b", clause, re.IGNORECASE):
            continue

        items = re.split(r"[,;]|\band\b", clause)
        period_matched_any = False
        for item in items:
            item = item.strip()
            if not item:
                continue
            item_match = re.search(
                r"([A-Za-z0-9\s'-]{2,30}?)\s*(?:is|was|were|are|of|to|=|:)?\s*([$£€¥₹]?\s*[+-]?\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|b|million|billion|thousand|lakh|lacs?|crore|cr))?(?:\s*(?:%|x|×|[A-Za-z/]+))?)",
                item
            )
            if not item_match:
                continue
            raw_metric = item_match.group(1).strip()
            val_str = item_match.group(2).strip()
            num_val, unit, curr, norm_val = _parse_val_details(val_str)
            if num_val is None and not val_str:
                continue

            words = raw_metric.split()
            while words and words[0].lower() in SUBJECT_STOPWORDS:
                words.pop(0)
            cleaned_metric = " ".join(words).strip()
            if not cleaned_metric or len(cleaned_metric) < 2:
                continue
            if any(w in cleaned_metric.lower() for w in ("step", "option", "question")):
                continue

            low_m = cleaned_metric.lower()
            if "opening" in low_m:
                metric_slug = "opening_customers" if (unit == "customers" or not unit or unit == "users") else "opening"
                metric_title = "Opening Customers" if "customer" in metric_slug else "Opening"
                cat = "operational"
                if not unit and not curr:
                    unit = "customers"
            elif any(w in low_m for w in ("acquired", "acquisitions", "new", "added", "additions")):
                metric_slug = "acquired_customers" if (unit == "customers" or not unit or unit == "users") else "acquired"
                metric_title = "Acquired Customers" if "customer" in metric_slug else "Acquired"
                cat = "operational"
                if not unit and not curr:
                    unit = "customers"
            elif any(w in low_m for w in ("lost", "churn", "churned", "dropped")):
                metric_slug = "lost_customers" if (unit == "customers" or not unit or unit == "users") else "lost"
                metric_title = "Lost Customers" if "customer" in metric_slug else "Lost"
                cat = "operational"
                if not unit and not curr:
                    unit = "customers"
            elif "reported" in low_m and any(w in low_m for w in ("closing", "active", "end", "ending")):
                metric_slug = "reported_closing_customers" if (unit == "customers" or not unit or unit == "users") else "reported_closing"
                metric_title = "Reported Closing Customers" if "customer" in metric_slug else "Reported Closing"
                cat = "operational"
                if not unit and not curr:
                    unit = "customers"
            elif any(w in low_m for w in ("closing", "ending", "active", "final")):
                metric_slug = "closing_customers" if (unit == "customers" or not unit or unit == "users") else "closing"
                metric_title = "Closing Customers" if "customer" in metric_slug else "Closing"
                cat = "operational"
                if not unit and not curr:
                    unit = "customers"
            elif "revenue" in low_m:
                metric_slug = "revenue"
                metric_title = "Revenue"
                cat = "financial"
            else:
                metric_title, metric_slug, cat = _clean_subject_phrase(cleaned_metric)

            if unit and not curr and num_val is not None and not norm_val.endswith(unit):
                norm_val = f"{int(num_val)} {unit}" if num_val.is_integer() else f"{num_val} {unit}"

            full_key = f"{period_slug}_{metric_slug}"
            full_title = f"{period_title} {metric_title}"

            if full_key not in seen_keys:
                facts.append(ConversationFact(
                    conversation_id=conversation_id,
                    category=cat,
                    key=full_key,
                    label=full_title,
                    original_value=val_str,
                    normalized_value=norm_val,
                    numeric_value=num_val,
                    unit=unit,
                    currency=curr,
                    source_message_id=message_id,
                    source_turn=turn,
                    source_excerpt=f"{raw_period}: {item}".strip(),
                    source_attribution="user_stated",
                    metadata={
                        "period": period_title,
                        "period_slug": period_slug,
                        "metric_type": metric_slug
                    }
                ))
                seen_keys.add(full_key)
                period_matched_any = True

        if period_matched_any:
            seen_spans.append((p_match.start(), rest_end))


    # 6a. Historical, Founding, Event & Deadline Dates
    _DATE_VAL_REGEX = (
        r"(\b(?:\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}|"
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}|"
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}|"
        r"\d{4}-\d{2}-\d{2}|"
        r"Q[1-4]\s+\d{4}|"
        r"(?:19\d\d|20[0-3]\d))\b)"
    )

    # 6a-1: Active historical/founding events (e.g. "We founded the firm in 2021", "We launched the product in March 2022")
    active_event_pattern = re.compile(
        r"(?:we\s+|our\s+team\s+)?(founded|started|established|incorporated|launched|created|released)\s+(?:the\s+|our\s+)?([A-Za-z0-9\s'-]{2,30}?)\s+in\s+" + _DATE_VAL_REGEX,
        re.IGNORECASE
    )
    for m in active_event_pattern.finditer(clean_msg):
        if _is_overlapping(m.start(), m.end()) or _is_hypothetical_or_conditional(clean_msg, m.start(), m.end()):
            continue
        action = m.group(1).strip()
        raw_subj = m.group(2).strip()
        val = m.group(3).strip()
        title, key, cat = _clean_subject_phrase(f"{raw_subj} {action}")
        if title and key and cat != "invalid" and key not in seen_keys:
            num_val = float(val) if re.match(r"^(?:19\d\d|20[0-3]\d)$", val) else None
            unit_val = "year" if num_val is not None else "date"
            seen_spans.append((m.start(), m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category=cat,
                key=key,
                label=title,
                original_value=val,
                normalized_value=val,
                numeric_value=num_val,
                unit=unit_val,
                currency=None,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add(key)

    # 6a-2: Passive historical/founding events (e.g. "The firm was founded in 2021", "Our company was established in 2018")
    passive_event_pattern = re.compile(
        r"([A-Za-z0-9\s'-]{2,30}?)\s+(?:was|were|is)\s+(?:founded|established|started|incorporated|launched|created|released)\s+in\s+" + _DATE_VAL_REGEX,
        re.IGNORECASE
    )
    for m in passive_event_pattern.finditer(clean_msg):
        if _is_overlapping(m.start(), m.end()) or _is_hypothetical_or_conditional(clean_msg, m.start(), m.end()):
            continue
        raw_subj = m.group(1).strip()
        val = m.group(2).strip()
        title, key, cat = _clean_subject_phrase(f"{raw_subj} founded" if "founded" not in raw_subj.lower() else raw_subj)
        if title and key and cat != "invalid" and key not in seen_keys:
            num_val = float(val) if re.match(r"^(?:19\d\d|20[0-3]\d)$", val) else None
            unit_val = "year" if num_val is not None else "date"
            seen_spans.append((m.start(), m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category=cat,
                key=key,
                label=title,
                original_value=val,
                normalized_value=val,
                numeric_value=num_val,
                unit=unit_val,
                currency=None,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add(key)

    # 6a-3: Copular Date Targets, Deadlines & Inceptions (e.g. "The project deadline is 20 November 2026", "Product launch was in 2023", "Founding year was 2019")
    date_pattern = re.compile(
        r"(?:the\s+)?([A-Za-z0-9\s'-]{2,35}?)\s+(?:is|was|set\s+to|set\s+for|scheduled\s+for|moved\s+to)\s+(in\s+)?" + _DATE_VAL_REGEX,
        re.IGNORECASE
    )
    for m in date_pattern.finditer(clean_msg):
        if _is_overlapping(m.start(), m.end()) or _is_hypothetical_or_conditional(clean_msg, m.start(), m.end()):
            continue
        raw_subj = m.group(1).strip()
        has_in = bool(m.group(2))
        val = m.group(3).strip()
        # If val is just a 4-digit year, require has_in or a date/timeline term in subject to prevent false positives
        if re.match(r"^(?:19\d\d|20[0-3]\d)$", val):
            if not has_in and not any(w in raw_subj.lower() for w in ("date", "deadline", "launch", "inception", "founding", "founded", "anniversary", "timeline", "milestone", "year", "incorporation")):
                continue
        title, key, cat = _clean_subject_phrase(raw_subj)
        if title and key and cat != "invalid" and key not in seen_keys:
            num_val = float(val) if re.match(r"^(?:19\d\d|20[0-3]\d)$", val) else None
            unit_val = "year" if num_val is not None else "date"
            seen_spans.append((m.start(), m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category=cat,
                key=key,
                label=title,
                original_value=val,
                normalized_value=val,
                numeric_value=num_val,
                unit=unit_val,
                currency=None,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add(key)

    # Reusable value regex with negative lookahead for conjunctions/prepositions
    _VAL_REGEX = r"([$£€¥₹]?\s*[+-]?\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|b|million|billion|thousand))?(?:\s*(?:%|x|×|(?!(?:and|or|while|but|also|with|at|to|from)\b)[A-Za-z/]+(?:\s+(?!(?:and|or|while|but|also|with|at|to|from)\b)[A-Za-z/]+)?))?)"

    # 6b. Change / Transition Pattern (e.g. "Response time increased from 120 ms to 180 ms")
    change_pattern = re.compile(
        r"([A-Za-z0-9\s'-]{2,35}?)\s+(?:increased|improved|rose|grew|dropped|decreased|fell|reduced|changed|went)\s+"
        r"(?:from)\s+" + _VAL_REGEX + r"\s+(?:to)\s+" + _VAL_REGEX,
        re.IGNORECASE
    )
    for m in change_pattern.finditer(clean_msg):
        if _is_overlapping(m.start(), m.end()) or _is_hypothetical_or_conditional(clean_msg, m.start(), m.end()):
            continue
        raw_subj = m.group(1).strip()
        from_val = m.group(2).strip()
        to_val = m.group(3).strip()
        title, key, cat = _clean_subject_phrase(raw_subj)
        if title and key and cat != "invalid" and key not in seen_keys:
            num_val, unit, curr, norm_val = _parse_val_details(to_val)
            seen_spans.append((m.start(), m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category=cat,
                key=key,
                label=title,
                original_value=to_val,
                normalized_value=norm_val,
                numeric_value=num_val,
                unit=unit,
                currency=curr,
                previous_value=from_val,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add(key)

    # 6c. Ranges (e.g. "Our warehouse capacity is between 10,000 and 15,000 units")
    range_pattern = re.compile(
        r"([A-Za-z0-9\s'-]{2,35}?)\s+(?:is|was|are|were|stands\s+at|ranges?)\s+(?:between)\s+"
        + _VAL_REGEX + r"\s+(?:and)\s+" + _VAL_REGEX,
        re.IGNORECASE
    )
    for m in range_pattern.finditer(clean_msg):
        if _is_overlapping(m.start(), m.end()) or _is_hypothetical_or_conditional(clean_msg, m.start(), m.end()):
            continue
        raw_subj = m.group(1).strip()
        low = m.group(2).strip()
        high = m.group(3).strip()
        title, key, cat = _clean_subject_phrase(raw_subj)
        if title and key and cat != "invalid" and key not in seen_keys:
            _, unit, curr, _ = _parse_val_details(high)
            range_val = f"{low} - {high}"
            seen_spans.append((m.start(), m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category=cat,
                key=key,
                label=title,
                original_value=range_val,
                normalized_value=range_val,
                numeric_value=None,
                unit=unit,
                currency=curr,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add(key)

    # 6d. Action by Value (e.g. "We reduced churn by 18%")
    action_by_pattern = re.compile(
        r"(?:we\s+)?(reduced|increased|improved|decreased|cut|boosted|lowered|grew|raised)\s+"
        r"([A-Za-z0-9\s'-]{2,35}?)\s+by\s+"
        + _VAL_REGEX,
        re.IGNORECASE
    )
    for m in action_by_pattern.finditer(clean_msg):
        if _is_overlapping(m.start(), m.end()) or _is_hypothetical_or_conditional(clean_msg, m.start(), m.end()):
            continue
        action = m.group(1).strip()
        raw_subj = m.group(2).strip()
        val = m.group(3).strip()
        title, key, cat = _clean_subject_phrase(
            f"{raw_subj} {action}" if action in ("reduced", "cut", "decreased") and "reduction" not in raw_subj.lower() else raw_subj
        )
        if title and key and cat != "invalid" and key not in seen_keys:
            num_val, unit, curr, norm_val = _parse_val_details(val)
            seen_spans.append((m.start(), m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category=cat,
                key=key,
                label=title,
                original_value=val,
                normalized_value=norm_val,
                numeric_value=num_val,
                unit=unit,
                currency=curr,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add(key)

    # 6e. Subject by Value (e.g. "Customer churn dropped by 18%")
    subj_by_pattern = re.compile(
        r"([A-Za-z0-9\s'-]{2,35}?)\s+(?:increased|improved|rose|grew|dropped|decreased|fell|reduced)\s+by\s+"
        + _VAL_REGEX,
        re.IGNORECASE
    )
    for m in subj_by_pattern.finditer(clean_msg):
        if _is_overlapping(m.start(), m.end()) or _is_hypothetical_or_conditional(clean_msg, m.start(), m.end()):
            continue
        raw_subj = m.group(1).strip()
        val = m.group(2).strip()
        title, key, cat = _clean_subject_phrase(raw_subj)
        if title and key and cat != "invalid" and key not in seen_keys:
            num_val, unit, curr, norm_val = _parse_val_details(val)
            seen_spans.append((m.start(), m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category=cat,
                key=key,
                label=title,
                original_value=val,
                normalized_value=norm_val,
                numeric_value=num_val,
                unit=unit,
                currency=curr,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add(key)

    # 6f. General Subject-Predicate-Value with adverbs/approximations
    pred_val_pattern = re.compile(
        r"([A-Za-z0-9\s'-]{2,35}?)\s+(?:is|was|are|were|reached|stands\s+at|stood\s+at|totaled|totalled|came\s+to|dropped\s+to|increased\s+to|fell\s+to|rose\s+to|equals?|=|set\s+to|averages?|measured\s+at|estimated\s+at|target\s+of|goal\s+of|target\s+is|of)\s+"
        r"(?:approximately|approx\.?|about|around|roughly|nearly|over|under|close\s+to|at\s+least)?\s*"
        + _VAL_REGEX,
        re.IGNORECASE
    )
    for m in pred_val_pattern.finditer(clean_msg):
        if _is_overlapping(m.start(), m.end()) or _is_hypothetical_or_conditional(clean_msg, m.start(), m.end()):
            continue
        raw_subj = m.group(1).strip()
        val = m.group(2).strip()
        title, key, cat = _clean_subject_phrase(raw_subj)
        if title and key and cat != "invalid" and key not in seen_keys:
            if re.match(r"^\d{1,2}:\d{2}", val) or re.match(r"^(?:19\d\d|20[0-2]\d)$", val):
                continue
            num_val, unit, curr, norm_val = _parse_val_details(val)
            # Avoid adding subphrase duplicates of already recorded facts
            if any(f.normalized_value == norm_val and (f.key in key or key in f.key) for f in facts):
                continue
            seen_spans.append((m.start(), m.end()))
            facts.append(ConversationFact(
                conversation_id=conversation_id,
                category=cat,
                key=key,
                label=title,
                original_value=val,
                normalized_value=norm_val,
                numeric_value=num_val,
                unit=unit,
                currency=curr,
                source_message_id=message_id,
                source_turn=turn,
                source_excerpt=m.group(0).strip(),
                source_attribution="user_stated"
            ))
            seen_keys.add(key)

    return facts


class ConversationFactLedgerService:
    """Service for persistent, conversation-scoped exact fact storage and retrieval."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_facts_for_conversation(
        self,
        conversation_id: str,
        active_only: bool = True
    ) -> List[ConversationFact]:
        """Fetch all facts for a conversation, isolated strictly to this conversation."""
        if not conversation_id:
            return []

        # Try to load from database table first
        try:
            conv_uuid = uuid.UUID(conversation_id)
            stmt = select(ConversationFactModel).where(
                ConversationFactModel.conversation_id == conv_uuid
            ).order_by(ConversationFactModel.created_at.asc())
            if active_only:
                stmt = stmt.where(ConversationFactModel.status == "active")
            result = await self.session.execute(stmt)
            rows = result.scalars().all()
            if rows and all(isinstance(r, ConversationFactModel) for r in rows):
                return [
                    ConversationFact(
                        id=str(r.id),
                        conversation_id=str(r.conversation_id),
                        category=r.category,
                        key=r.key,
                        label=r.label,
                        original_value=r.original_value,
                        normalized_value=r.normalized_value,
                        numeric_value=r.numeric_value,
                        unit=r.unit,
                        currency=r.currency,
                        source_message_id=str(r.source_message_id) if r.source_message_id else None,
                        source_turn=r.source_turn,
                        source_excerpt=r.source_excerpt,
                        source_attribution=r.source_attribution,
                        status=r.status,
                        confidence=r.confidence,
                        correction_status=r.correction_status,
                        supersedes_fact_id=str(r.supersedes_fact_id) if r.supersedes_fact_id else None,
                        created_at=r.created_at,
                        updated_at=r.updated_at,
                        metadata=r.fact_metadata or {}
                    )
                    for r in rows
                ]
        except Exception as e:
            logger.debug(f"Fact table lookup skipped or failed ({e}); falling back to conversation metadata.")

        # Fallback to ConversationModel.conv_metadata["fact_ledger"] or in-memory service
        try:
            if hasattr(self.session, "conv_svc"):
                conv_data = self.session.conv_svc.conversations.get(str(conversation_id))
                if conv_data is not None:
                    raw_ledger = conv_data.get("metadata", {}).get("fact_ledger", [])
                    facts = [ConversationFact(**item) for item in raw_ledger if isinstance(item, dict)]
                    if active_only:
                        return [f for f in facts if f.status == "active"]
                    return facts

            conv_uuid = uuid.UUID(conversation_id)
            res = await self.session.execute(
                select(ConversationModel).where(ConversationModel.id == conv_uuid)
            )
            scalar_method = getattr(res, "scalar_one_or_none", None)
            if callable(scalar_method):
                conv = scalar_method()
            else:
                conv = res.scalars().first() if hasattr(res, "scalars") else None
            if conv and isinstance(getattr(conv, "conv_metadata", None), dict):
                raw_ledger = conv.conv_metadata.get("fact_ledger", [])
                facts = [ConversationFact(**item) for item in raw_ledger if isinstance(item, dict)]
                if active_only:
                    return [f for f in facts if f.status == "active"]
                return facts
        except Exception as e:
            logger.warning(f"Failed to load fact ledger from metadata: {e}")

        return []

    async def record_facts(
        self,
        conversation_id: str,
        facts: List[ConversationFact]
    ) -> List[ConversationFact]:
        """
        Record facts into the conversation-scoped ledger idempotently.
        Handles corrections by superseding previous facts with the same key.
        """
        if not conversation_id or not facts:
            return []

        conv_uuid = uuid.UUID(conversation_id)
        existing_facts = await self.get_facts_for_conversation(conversation_id, active_only=False)
        existing_by_key = {f.key: f for f in existing_facts if f.status == "active"}

        recorded: List[ConversationFact] = []

        for new_fact in facts:
            # Check for exact duplicate (idempotence)
            duplicate = next(
                (f for f in existing_facts if f.key == new_fact.key and f.normalized_value == new_fact.normalized_value and f.source_turn == new_fact.source_turn),
                None
            )
            if duplicate:
                recorded.append(duplicate)
                continue

            # Check if this fact supersedes an earlier value
            prior_fact = existing_by_key.get(new_fact.key)
            if prior_fact and prior_fact.normalized_value != new_fact.normalized_value:
                # Mark prior fact as superseded
                prior_fact.status = "superseded"
                prior_fact.correction_status = "superseded"
                prior_fact.updated_at = datetime.now(timezone.utc)
                new_fact.correction_status = "corrected"
                new_fact.supersedes_fact_id = prior_fact.id
                new_fact.previous_value = prior_fact.original_value
                new_fact.previous_formatted = prior_fact.original_value

                # Update in DB table if exists
                try:
                    await self.session.execute(
                        update(ConversationFactModel)
                        .where(ConversationFactModel.id == uuid.UUID(prior_fact.id))
                        .values(status="superseded", correction_status="superseded", updated_at=datetime.now(timezone.utc))
                    )
                except Exception:
                    pass

            # Insert new fact model into DB if available
            try:
                model = ConversationFactModel(
                    id=uuid.UUID(new_fact.id),
                    conversation_id=conv_uuid,
                    category=new_fact.category,
                    key=new_fact.key,
                    label=new_fact.label,
                    original_value=new_fact.original_value,
                    normalized_value=new_fact.normalized_value,
                    numeric_value=new_fact.numeric_value,
                    unit=new_fact.unit,
                    currency=new_fact.currency,
                    source_message_id=uuid.UUID(new_fact.source_message_id) if new_fact.source_message_id else None,
                    source_turn=new_fact.source_turn,
                    source_excerpt=new_fact.source_excerpt,
                    source_attribution=new_fact.source_attribution,
                    status=new_fact.status,
                    confidence=new_fact.confidence,
                    correction_status=new_fact.correction_status,
                    supersedes_fact_id=uuid.UUID(new_fact.supersedes_fact_id) if new_fact.supersedes_fact_id else None,
                    fact_metadata=new_fact.metadata or {}
                )
                self.session.add(model)
                await self.session.flush()
            except Exception as e:
                logger.debug(f"Fact table insert skipped ({e}); persisting in conversation metadata.")

            recorded.append(new_fact)
            existing_by_key[new_fact.key] = new_fact

        # Sync to conversation conv_metadata["fact_ledger"] atomically or in-memory service
        try:
            all_facts = [f for f in existing_facts if f.id not in [r.id for r in recorded]] + recorded
            if hasattr(self.session, "conv_svc"):
                conv_data = self.session.conv_svc.conversations.get(str(conversation_id))
                if conv_data is not None:
                    conv_data.setdefault("metadata", {})["fact_ledger"] = [f.model_dump(mode="json") for f in all_facts]

            conv_uuid = uuid.UUID(conversation_id)
            res = await self.session.execute(
                select(ConversationModel).where(ConversationModel.id == conv_uuid)
            )
            conv = res.scalar_one_or_none()
            if conv and hasattr(conv, "conv_metadata"):
                meta = dict(conv.conv_metadata or {}) if isinstance(conv.conv_metadata, dict) else {}
                meta["fact_ledger"] = [f.model_dump(mode="json") for f in all_facts]
                conv.conv_metadata = meta
                await self.session.flush()
        except Exception as e:
            logger.warning(f"Failed to sync fact ledger to conversation metadata: {e}")

        return recorded

    async def extract_and_record_facts(
        self,
        conversation_id: str,
        message: str,
        turn: Optional[int] = None,
        message_id: Optional[str] = None
    ) -> List[ConversationFact]:
        """Extract explicit facts from a message and record them in the ledger."""
        facts = extract_facts_from_message(
            message=message,
            conversation_id=conversation_id,
            turn=turn,
            message_id=message_id
        )
        if facts:
            return await self.record_facts(conversation_id, facts)
        return []

    async def recall_facts(
        self,
        conversation_id: str,
        query: str
    ) -> List[ConversationFact]:
        """
        Recall all relevant exact facts from the conversation ledger matching the user query.
        Supports multi-metric and multi-period queries (e.g. customer figures across all months).
        """
        facts = await self.get_facts_for_conversation(conversation_id, active_only=True)
        if not facts:
            return []

        q = query.lower()

        # 1. Multi-month or summary queries (e.g. "customer figures for all 3 months", "all metrics", "summary")
        if re.search(r"\b(?:all|every|each|across|summarize|summary|breakdown|history|trend|three|3)\b", q) and re.search(r"\b(?:months?|figures?|numbers?|data|metrics?|customers?|churn)\b", q):
            if re.search(r"\b(?:customers?|churn|opening|closing|acquired|lost)\b", q):
                cust_facts = [f for f in facts if "customer" in f.key or f.category == "operational" or f.unit == "customers"]
                if cust_facts:
                    return cust_facts
            if re.search(r"\b(?:revenue|opex|expense|expenses|profit|burn|funding)\b", q):
                fin_facts = [f for f in facts if f.category in ("financial", "revenue_target") or f.currency is not None]
                if fin_facts:
                    return fin_facts
            return facts

        # 2. Check for specific periods mentioned in query (e.g. Month 1, Month 2, Month 3)
        periods_found = set(re.findall(r"\b(?:month\s*\d+|m\d+|quarter\s*[1-4]|q[1-4]|year\s*\d{4})\b", q))
        if periods_found:
            normalized_periods = [re.sub(r"[^\w\s]", "", p.replace(" ", "_")) for p in periods_found]
            matching = [
                f for f in facts
                if any(p in f.key.lower() for p in normalized_periods)
            ]
            if matching:
                if re.search(r"\brevenue\b", q):
                    rev_matching = [f for f in matching if "revenue" in f.key]
                    if rev_matching:
                        return rev_matching
                elif re.search(r"\b(?:customers?|churn|opening|closing|lost|acquired)\b", q):
                    c_matching = [f for f in matching if "customer" in f.key or f.category == "operational" or f.unit == "customers"]
                    if c_matching:
                        return c_matching
                return matching

        # 3. Check for specific business metric topics
        query_mappings = [
            (r"\bcac(?:\s+reduction)?\b", "cac_reduction"),
            (r"\bsmall\s+funding\b", "small_funding"),
            (r"\binstitutional\s+funding\b", "institutional_funding"),
            (r"\b(?:annual\s+burn|burn\s+rate|annual\s+burn\s+rate)\b", "annual_burn"),
            (r"\bmarketing\s+expenditure|marketing\s+spend\b", "marketing_expenditure"),
            (r"\bwasted\s+initiatives|wasted\s+expenditure\b", "wasted_initiatives"),
            (r"\b(?:revenue\s+target|planned\s+revenue|revenue\s+goal)\b", "planned_revenue_target"),
            (r"\b(?:assets|liabilities|balance\s+sheet)\b", "balance_sheet_structure"),
            (r"\b(?:my\s+name|who\s+am\s+i|call\s+me)\b", "name"),
            (r"\b(?:my\s+company|where\s+do\s+i\s+work|who\s+do\s+i\s+work\s+for)\b", "company"),
        ]
        matched_specific = []
        for pattern, key in query_mappings:
            if re.search(pattern, q):
                for f in facts:
                    if f.key == key:
                        matched_specific.append(f)
        if matched_specific:
            return matched_specific

        # 4. Token overlap scoring: return top scoring facts with significant overlap
        scored_facts = []
        stop_words = {"what", "is", "was", "our", "the", "how", "much", "many", "tell", "me", "about", "did", "we", "my", "were", "and", "in", "for"}
        q_words = set(re.findall(r"\b\w+\b", q)) - stop_words
        for f in facts:
            label_words = set(re.findall(r"\b\w+\b", f.label.lower())) | set(re.findall(r"\b\w+\b", f.key.lower()))
            overlap = len(label_words & q_words)
            if overlap > 0:
                scored_facts.append((overlap, f))

        scored_facts.sort(key=lambda x: x[0], reverse=True)
        if scored_facts:
            max_score = scored_facts[0][0]
            threshold = max(1, max_score - 1)
            return [f for score, f in scored_facts if score >= threshold]

        return []

    async def recall_fact(
        self,
        conversation_id: str,
        query: str
    ) -> Optional[ConversationFact]:
        """
        Recall a relevant exact fact from the conversation ledger matching the user query.
        """
        facts = await self.recall_facts(conversation_id, query)
        return facts[0] if facts else None
