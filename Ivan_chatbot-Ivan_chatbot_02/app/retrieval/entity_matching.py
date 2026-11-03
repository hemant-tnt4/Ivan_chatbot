"""
Global Entity Resolution & Matching Utility

Provides robust, generic person and entity matching across:
- Document chunk metadata and content
- YouTube video titles, descriptions, and guest metadata
- User queries containing single or multiple entities
- Multi-turn conversational coreference resolution

This module ensures that:
1. Distinct individuals sharing first names are NEVER conflated.
2. Multi-word entity matching requires the full canonical name or distinctive components (e.g. surname).
3. Exact canonical matches rank strictly above partial matches.
4. Queries mentioning multiple entities retrieve evidence independently for each entity.
5. Conflicting entity metadata results in rejection rather than silent misattribution.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple


HONORIFICS = {"dr", "dr.", "doctor", "prof", "prof.", "professor", "mr", "mr.", "ms", "ms.", "mrs", "mrs."}


def normalize_entity_name(name: str) -> str:
    """
    Normalizes a person or entity name for consistent comparison.
    Handles case folding, punctuation, honorifics, and whitespace variations.
    """
    if not name:
        return ""
    # Lowercase
    cleaned = name.strip().lower()
    # Remove surrounding quotes
    cleaned = cleaned.strip("\"'“”‘’")
    # Replace hyphens with spaces for tokenization while retaining core characters
    cleaned = re.sub(r'[\-_/]', ' ', cleaned)
    # Remove punctuation except letters and spaces
    cleaned = re.sub(r'[^\w\s]', '', cleaned)
    # Collapse whitespace
    tokens = [t for t in cleaned.split() if t]
    # Filter out common honorific prefixes
    if tokens and tokens[0] in HONORIFICS:
        tokens = tokens[1:]
    return " ".join(tokens)


def get_name_tokens(name: str) -> List[str]:
    """Returns normalized tokens of an entity name."""
    norm = normalize_entity_name(name)
    return [t for t in norm.split() if len(t) >= 2]


def get_first_and_last_names(name: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extracts the first name and family name (surname) from an entity name.
    Returns (first_name, last_name). For single-token names, last_name is None.
    """
    tokens = get_name_tokens(name)
    if not tokens:
        return None, None
    if len(tokens) == 1:
        return tokens[0], None
    return tokens[0], tokens[-1]


def names_conflict(name_a: str, name_b: str) -> bool:
    """
    Determines if two person names represent demonstrably DIFFERENT individuals.
    Returns True if:
    - Both have distinct multi-word identities where family names/surnames differ.
    - E.g., 'Scott Brinker' vs 'Scott Berg' -> True (Conflict: distinct people sharing first name).
    - E.g., 'Justin Robbins' vs 'Justin Bean' -> True.
    - E.g., 'Scott Brinker' vs 'Scott' -> False (ambiguous/partial, not explicit conflict).
    - E.g., 'Olga Mack' vs 'Olga V. Mack' -> False (consistent).
    """
    first_a, last_a = get_first_and_last_names(name_a)
    first_b, last_b = get_first_and_last_names(name_b)

    if not last_a or not last_b:
        # One or both lacks a surname, cannot determine explicit conflict on surname alone
        return False

    tokens_a = get_name_tokens(name_a)
    tokens_b = get_name_tokens(name_b)

    # Check if one surname is contained in the other's name tokens (e.g. compound surname or alias like 'Antonio Nieto-Rodriguez' and 'Antonio Nieto')
    if (last_a in tokens_b or last_b in tokens_a) and (first_a and first_b and first_a == first_b):
        return False

    # If surnames differ and neither is contained in the other's tokens
    if last_a != last_b:
        return True

    # If surnames match, check if first names explicitly conflict (e.g. John Smith vs Adam Smith)
    if first_a and first_b and first_a != first_b:
        return True

    return False


def match_person_entity(
    target_name: str,
    candidate_text: str,
    candidate_guest_name: Optional[str] = None,
    guest_aliases: Optional[Dict[str, str]] = None
) -> Tuple[bool, float, str]:
    """
    Evaluates whether candidate evidence (text + optional structured guest metadata)
    authentically matches the target entity.

    Returns:
        (is_match: bool, score: float, match_reason: str)
        score is in the range [0.0, 1.0].
    """
    if not target_name or not target_name.strip():
        return False, 0.0, "empty_target"

    norm_target = normalize_entity_name(target_name)
    target_tokens = get_name_tokens(target_name)
    if not target_tokens:
        return False, 0.0, "no_target_tokens"

    aliases = guest_aliases or GUEST_ALIASES
    first_target, last_target = get_first_and_last_names(target_name)
    haystack = candidate_text.lower() if candidate_text else ""

    # Collect known aliases / variations for target
    target_variants = {target_name.lower(), norm_target}
    for alias_k, canonical_v in aliases.items():
        if normalize_entity_name(canonical_v) == norm_target or canonical_v.lower() == target_name.lower():
            target_variants.add(alias_k.lower())
            target_variants.add(normalize_entity_name(alias_k))
        elif normalize_entity_name(alias_k) == norm_target or alias_k.lower() == target_name.lower():
            target_variants.add(canonical_v.lower())
            target_variants.add(normalize_entity_name(canonical_v))

    # 1. Structured metadata check (highest precision)
    if candidate_guest_name and candidate_guest_name.strip():
        norm_cand_guest = normalize_entity_name(candidate_guest_name)
        cand_tokens = get_name_tokens(candidate_guest_name)
        first_cand, last_cand = get_first_and_last_names(candidate_guest_name)
        
        # Check if candidate_guest_name is an alias of target_name or vice-versa
        is_known_alias = (
            norm_cand_guest in target_variants
            or aliases.get(candidate_guest_name.lower()) == target_name
            or aliases.get(norm_cand_guest) == target_name
        )

        # Check for explicit person conflict (only if not a known alias)
        if not is_known_alias and names_conflict(target_name, candidate_guest_name):
            return False, 0.0, f"conflict_guest_meta: '{candidate_guest_name}' != '{target_name}'"

        # Exact normalized match or alias match
        if norm_cand_guest == norm_target or is_known_alias:
            return True, 1.0, "exact_guest_metadata"

        # Candidate metadata contains target name (e.g. target="Scott Brinker", cand="Scott Brinker (VP)")
        if len(target_tokens) >= 2 and all(t in cand_tokens for t in target_tokens):
            return True, 0.98, "subsumed_guest_metadata"

        # Middle name / initial variation (e.g. target="Olga Mack", cand="Olga V. Mack")
        if first_cand and last_cand and first_target and last_target:
            if first_cand == first_target and last_cand == last_target:
                return True, 0.95, "initial_variation_guest_metadata"

        # Single-token target name against candidate metadata (conservative)
        if len(target_tokens) == 1 and target_tokens[0] in cand_tokens:
            return True, 0.60, "single_token_guest_metadata"

    # 2. Text / content check
    # Check if target or any multi-word alias appears as an exact phrase in text
    for variant in target_variants:
        v_tokens = [t for t in variant.split() if len(t) >= 2]
        if len(v_tokens) >= 2:
            pattern = rf'\b{re.escape(v_tokens[0])}\s+(?:[a-z]\.?\s+)?{re.escape(v_tokens[-1])}\b'
            if re.search(pattern, haystack):
                return True, 0.90, f"exact_name_or_alias_in_text: {variant}"
            # Reversed format (e.g. "Brinker, Scott")
            pattern_rev = rf'\b{re.escape(v_tokens[-1])},\s*{re.escape(v_tokens[0])}\b'
            if re.search(pattern_rev, haystack):
                return True, 0.90, f"reversed_name_or_alias_in_text: {variant}"
            if all(re.search(rf'\b{re.escape(t)}\b', haystack) for t in v_tokens):
                return True, 0.85, f"all_tokens_in_text: {variant}"

    if last_target:
        # Check if full target name phrase appears in text
        pattern_full = rf'\b{re.escape(target_tokens[0])}\s+(?:[a-z]\.?\s+)?{re.escape(target_tokens[-1])}\b'
        if re.search(pattern_full, haystack):
            return True, 0.90, "exact_full_name_in_text"

        pattern_rev = rf'\b{re.escape(target_tokens[-1])},\s*{re.escape(target_tokens[0])}\b'
        if re.search(pattern_rev, haystack):
            return True, 0.90, "reversed_full_name_in_text"

        all_tokens_present = all(re.search(rf'\b{re.escape(t)}\b', haystack) for t in target_tokens)
        if all_tokens_present:
            return True, 0.85, "all_tokens_in_text"

        # Surnames of target and variants
        candidate_surnames = {last_target}
        for v in target_variants:
            _, l_v = get_first_and_last_names(v)
            if l_v:
                candidate_surnames.add(l_v)

        surname_present = any(re.search(rf'\b{re.escape(s)}\b', haystack) for s in candidate_surnames)
        if not surname_present:
            return False, 0.0, f"missing_surname: '{last_target}' not found in text"

    else:
        # Single-token target name (conservative matching)
        single_tok = target_tokens[0]
        if re.search(rf'\b{re.escape(single_tok)}\b', haystack):
            return True, 0.50, "single_token_in_text"

    return False, 0.0, "no_match"


def detect_query_entities(
    query_text: str,
    known_guests: List[str],
    guest_aliases: Dict[str, str]
) -> List[str]:
    """
    Detects ALL distinct entities present in the user query without stopping at the first match.
    Preserves canonical identities and deduplicates aliases.
    E.g.: 'Compare Scott Brinker and Scott Berg' -> ['Scott Brinker', 'Scott Berg']
    """
    if not query_text:
        return []

    q_lower = query_text.lower()
    matched_canonical: List[str] = []
    seen_canonical: Set[str] = set()

    # Sort aliases and known guests by length descending so longer/more specific names match first
    # e.g., "scott brinker" before "brinker"
    sorted_aliases = sorted(guest_aliases.items(), key=lambda x: len(x[0]), reverse=True)
    sorted_guests = sorted(known_guests, key=lambda x: len(x), reverse=True)

    # Track matched spans to avoid treating sub-parts as separate entities
    matched_spans: List[Tuple[int, int]] = []

    def span_overlaps(start: int, end: int) -> bool:
        for s, e in matched_spans:
            if max(start, s) < min(end, e):
                return True
        return False

    # 1. Match aliases
    for alias, canonical in sorted_aliases:
        # Use word boundaries
        pattern = rf'\b{re.escape(alias.lower())}\b'
        for m in re.finditer(pattern, q_lower):
            start, end = m.span()
            if not span_overlaps(start, end):
                matched_spans.append((start, end))
                if canonical not in seen_canonical:
                    seen_canonical.add(canonical)
                    matched_canonical.append(canonical)

    # 2. Match known guests
    for g in sorted_guests:
        pattern = rf'\b{re.escape(g.lower())}\b'
        for m in re.finditer(pattern, q_lower):
            start, end = m.span()
            if not span_overlaps(start, end):
                matched_spans.append((start, end))
                # Canonicalize if in aliases
                canonical = guest_aliases.get(g.lower(), g)
                if canonical not in seen_canonical:
                    seen_canonical.add(canonical)
                    matched_canonical.append(canonical)

    # 3. Candidate extraction from question verbs if no entity matched yet
    if not matched_canonical:
        m_who = re.search(
            r'\b(?:who\s+(?:is|was)|tell\s+me\s+about|guest|guests|speaker|speakers|appear|present|episode\s+with|podcast\s+with|interview\s+with)\s+([A-Za-z\.\s]{2,35})\??',
            query_text,
            re.IGNORECASE
        )
        if m_who:
            candidate = m_who.group(1).strip()
            candidate = re.sub(r'\s+(?:on|in|with|from|does|did|has|and)\b.*$', '', candidate, flags=re.IGNORECASE).strip()
            generic_non_persons = {
                "nav", "thethi", "nav thethi", "ivan", "you", "the show", "the podcast",
                "the latest guest", "latest guest", "the last guest", "last guest",
                "the recent guest", "recent guest", "the newest guest", "newest guest",
                "the guest", "guest", "the speaker", "speaker", "the host", "host",
                "the episode", "episode"
            }
            if candidate.lower() not in generic_non_persons:
                canonical = guest_aliases.get(candidate.lower(), candidate)
                matched_canonical.append(canonical)

    return matched_canonical


def build_guest_aliases(
    known_guests: List[str],
    custom_aliases: Optional[Dict[str, str]] = None
) -> Dict[str, str]:
    """
    Builds a comprehensive alias mapping from explicit aliases and unique surnames.
    Ensures that shared first names alone are NEVER aliased, while unique surnames
    safely map to their canonical identities.
    """
    from collections import Counter
    aliases: Dict[str, str] = dict(custom_aliases or {})

    surname_counts: Counter = Counter()
    guest_by_surname: Dict[str, str] = {}
    for g in known_guests:
        norm_g = normalize_entity_name(g)
        if g.lower() not in aliases:
            aliases[g.lower()] = g
        if norm_g not in aliases:
            aliases[norm_g] = g

        _, last_name = get_first_and_last_names(g)
        if last_name and len(last_name) >= 3:
            surname_counts[last_name] += 1
            guest_by_surname[last_name] = g

    for surname, count in surname_counts.items():
        if count == 1:
            canonical = guest_by_surname[surname]
            if surname.lower() not in aliases:
                aliases[surname.lower()] = canonical

    return aliases


KNOWN_GUESTS = [
    # The Nav Thethi Show
    "Zachary Lynde", "Gary Lyng", "Antonio Nieto-Rodriguez",
    "Olga V. Mack", "Olga Mack", "Justin Robbins", "Tom Kaneshige",
    "Geoff Rego", "Thomas Fox", "Tom Fox", "Kailash Upadhay",
    "Russ Finney", "Christine Heckart", "Dr. Dennis Cummins", "Dennis Cummins",
    "Elizabeth Maxson", "Samta Bansal", "Michael Baum", "Nate Brown",
    "Jim Britt", "Scott Berg", "Jeffrey Hayzlett", "Justin Bean",
    "Jarryd McDonald", "Sharif Silmi", "Rich Kozak", "Dr. David Gruder", "David Gruder",
    # Cracking the Maturity Code (CTMC)
    "Zack Hamilton", "Tabitha Dunn", "Bill Schmarzo", "Hong Yi Lim",
    "Germain St-Denis", "Greg Melia", "Rhona Bradshaw", "Scott Brinker",
    "Jaslyin Qiyu", "Dr. Jaslyin Qiyu", "Dr. Sal", "Hari Pudipeddi",
    "Corinna Zennig", "Kerry Chrapliwy", "Mike Foley", "Christelle El Metni",
    "Ralph Vasami", "Jason LeGunn", "Jason Lewood", "Jason Lagon",
    "Rohit Prabhakar", "Tricia Benn", "Bill Sanders"
]

BASE_GUEST_ALIASES = {
    "jason legunn": "Jason LeGunn",
    "jason lewood": "Jason LeGunn",
    "jason lagon": "Jason LeGunn",
    "legunn": "Jason LeGunn",
    "hang yi lim": "Hong Yi Lim",
    "hang yi": "Hong Yi Lim",
    "hong yi lim": "Hong Yi Lim",
    "hong yi": "Hong Yi Lim",
    "zack lynde": "Zachary Lynde",
    "zach lynde": "Zachary Lynde",
    "zachary lynde": "Zachary Lynde",
    "lynde": "Zachary Lynde",
    "tom fox": "Thomas Fox",
    "thomas fox": "Thomas Fox",
    "olga mack": "Olga V. Mack",
    "olga v mack": "Olga V. Mack",
    "antonio nieto": "Antonio Nieto-Rodriguez",
    "nieto-rodriguez": "Antonio Nieto-Rodriguez",
    "nieto": "Antonio Nieto-Rodriguez",
    "schmarzo": "Bill Schmarzo",
    "bill schmarzo": "Bill Schmarzo",
    "heckart": "Christine Heckart",
    "christine heckart": "Christine Heckart",
    "gruder": "Dr. David Gruder",
    "david gruder": "Dr. David Gruder",
    "cummins": "Dr. Dennis Cummins",
    "dennis cummins": "Dr. Dennis Cummins",
    "maxson": "Elizabeth Maxson",
    "elizabeth maxson": "Elizabeth Maxson",
    "samta bansal": "Samta Bansal",
    "bansal": "Samta Bansal",
    "michael baum": "Michael Baum",
    "baum": "Michael Baum",
    "nate brown": "Nate Brown",
    "kaneshige": "Tom Kaneshige",
    "tom kaneshige": "Tom Kaneshige",
    "kailash upadhay": "Kailash Upadhay",
    "upadhay": "Kailash Upadhay",
    "russ finney": "Russ Finney",
    "finney": "Russ Finney",
    "geoff rego": "Geoff Rego",
    "rego": "Geoff Rego",
    "justin robbins": "Justin Robbins",
    "robbins": "Justin Robbins",
    "tabitha dunn": "Tabitha Dunn",
    "dunn": "Tabitha Dunn",
    "zack hamilton": "Zack Hamilton",
    "gary lyng": "Gary Lyng",
    "lyng": "Gary Lyng",
    "vasami": "Ralph Vasami",
    "ralph vasami": "Ralph Vasami",
    "chrapliwy": "Kerry Chrapliwy",
    "zennig": "Corinna Zennig",
    "corinna zennig": "Corinna Zennig",
    "el metni": "Christelle El Metni",
    "christelle el metni": "Christelle El Metni",
    "brinker": "Scott Brinker",
    "scott brinker": "Scott Brinker",
    "berg": "Scott Berg",
    "scott berg": "Scott Berg"
}

GUEST_ALIASES = build_guest_aliases(KNOWN_GUESTS, BASE_GUEST_ALIASES)


def resolve_coreference(
    current_query: str,
    recent_messages: List[Any],
    known_guests: Optional[List[str]] = None,
    guest_aliases: Optional[Dict[str, str]] = None
) -> Tuple[str, Optional[str], bool, List[str]]:
    """
    Resolves conversational pronouns and references using recent conversation messages
    inspected in reverse chronological order (newest to oldest).

    Returns:
        (resolved_query: str, resolved_entity: Optional[str], is_ambiguous: bool, candidate_entities: List[str])
    """
    guests = known_guests or KNOWN_GUESTS
    aliases = guest_aliases or GUEST_ALIASES

    # 1. Explicit entity in current message takes highest priority
    explicit_in_current = detect_query_entities(current_query, guests, aliases)
    if explicit_in_current:
        return current_query, explicit_in_current[0], False, explicit_in_current

    # 2. Check for pronouns or relative references
    pronoun_match = re.search(
        r"\b(?:"
        r"he|him|his|"
        r"she|her|hers|"
        r"they|them|their|theirs|"
        r"this\s+person|that\s+person|the\s+person|"
        r"this\s+guest|that\s+guest|the\s+guest|"
        r"this\s+speaker|that\s+speaker|the\s+speaker|"
        r"this\s+individual|that\s+individual|the\s+individual|"
        r"the\s+other\s+individual|the\s+other\s+person|the\s+other\s+guest|the\s+other\s+speaker"
        r")\b",
        current_query,
        re.IGNORECASE
    )
    is_takeaways_or_summary = bool(re.search(
        r"\b(?:what\s+did\s+(?:they|he|she)\s+discuss|what\s+were\s+(?:their|his|her)\s+takeaways|"
        r"takeaways|main\s+takeaways|what\s+did\s+(?:they|he|she)\s+say|summarize\s+(?:his|her|their)\s+discussion)\b",
        current_query,
        re.IGNORECASE
    ))

    if not pronoun_match and not is_takeaways_or_summary:
        return current_query, None, False, []

    if not recent_messages:
        return current_query, None, False, []

    pronoun_word = pronoun_match.group(0).lower() if pronoun_match else ""

    # Special handling for "the other individual / person / guest" contrasting against active subject
    is_other_ref = bool(re.search(
        r"\bthe\s+other\s+(?:individual|person|guest|speaker|expert)\b",
        current_query,
        re.IGNORECASE
    ))

    if is_other_ref:
        active_subject = None
        all_prior_entities: List[str] = []
        seen_entities: Set[str] = set()

        for msg in reversed(recent_messages):
            content = getattr(msg, "content", "") if hasattr(msg, "content") else (msg.get("content", "") if isinstance(msg, dict) else str(msg))
            if not content:
                continue
            turn_entities = detect_query_entities(content, guests, aliases)
            if not turn_entities:
                continue
            if active_subject is None:
                active_subject = turn_entities[0]
            for e in turn_entities:
                norm_e = normalize_entity_name(e)
                if norm_e not in seen_entities:
                    seen_entities.add(norm_e)
                    all_prior_entities.append(e)

        if active_subject:
            other_candidates = [
                e for e in all_prior_entities
                if normalize_entity_name(e) != normalize_entity_name(active_subject)
            ]
            if len(other_candidates) == 1:
                target_entity = other_candidates[0]
                resolved = _substitute_entity_references(current_query, target_entity, pronoun_word)
                return resolved, target_entity, False, [target_entity]
            elif len(other_candidates) > 1:
                return current_query, None, True, other_candidates

        return current_query, None, False, []

    # 3. Structure conversation into turns (inspecting in reverse order)
    # Each turn has user_content, assistant_content
    turns = []
    curr_turn = {"user": None, "assistant": None}
    for msg in reversed(recent_messages):
        role = getattr(msg, "role", "user") if hasattr(msg, "role") else (msg.get("role", "user") if isinstance(msg, dict) else "user")
        content = getattr(msg, "content", "") if hasattr(msg, "content") else (msg.get("content", "") if isinstance(msg, dict) else str(msg))
        if not content:
            continue
        if role == "assistant":
            if curr_turn["assistant"] is not None and curr_turn["user"] is not None:
                turns.append(curr_turn)
                curr_turn = {"user": None, "assistant": content}
            else:
                curr_turn["assistant"] = content
        elif role == "user":
            curr_turn["user"] = content
            turns.append(curr_turn)
            curr_turn = {"user": None, "assistant": None}
    if curr_turn["user"] or curr_turn["assistant"]:
        turns.append(curr_turn)

    female_guests = {
        "rhona bradshaw", "olga v. mack", "olga mack", "christine heckart",
        "elizabeth maxson", "samta bansal", "corinna zennig", "christelle el metni",
        "jaslyin qiyu", "tabitha dunn", "tricia benn"
    }

    for turn in turns:
        u_text = turn.get("user") or ""
        a_text = turn.get("assistant") or ""

        u_entities = detect_query_entities(u_text, guests, aliases) if u_text else []
        a_entities = detect_query_entities(a_text, guests, aliases) if a_text else []

        # Determine turn subject:
        # If user explicitly asked about an entity, user's query set the subject
        if u_entities:
            turn_subject = u_entities
        elif a_entities:
            turn_subject = a_entities
        else:
            continue

        # Found the active subject in this turn
        if len(turn_subject) == 1:
            target_entity = turn_subject[0]
            resolved = _substitute_entity_references(current_query, target_entity, pronoun_word)
            return resolved, target_entity, False, turn_subject

        # Multiple entities in this turn
        if pronoun_word in ("she", "her", "hers"):
            female_candidates = [e for e in turn_subject if normalize_entity_name(e) in female_guests]
            if len(female_candidates) == 1:
                resolved = _substitute_entity_references(current_query, female_candidates[0], pronoun_word)
                return resolved, female_candidates[0], False, [female_candidates[0]]
            elif len(female_candidates) > 1:
                return current_query, None, True, female_candidates

        elif pronoun_word in ("he", "him", "his"):
            male_candidates = [e for e in turn_subject if normalize_entity_name(e) not in female_guests]
            if len(male_candidates) == 1:
                resolved = _substitute_entity_references(current_query, male_candidates[0], pronoun_word)
                return resolved, male_candidates[0], False, [male_candidates[0]]
            elif len(male_candidates) > 1:
                return current_query, None, True, male_candidates

        # If they/their or unresolvable multi-entity reference
        return current_query, None, True, turn_subject

    return current_query, None, False, []


def _substitute_entity_references(query: str, entity_name: str, pronoun: str) -> str:
    """Substitutes pronouns or relative terms with the resolved entity name."""
    if not pronoun:
        return f"{query} {entity_name}"

    if pronoun == "his":
        return re.sub(r"\bhis\b", f"{entity_name}'s", query, flags=re.IGNORECASE)
    elif pronoun == "her":
        if re.search(r"\bher\s+[a-zA-Z]+", query, re.IGNORECASE):
            return re.sub(r"\bher\b", f"{entity_name}'s", query, count=1, flags=re.IGNORECASE)
        else:
            return re.sub(r"\bher\b", entity_name, query, count=1, flags=re.IGNORECASE)
    elif pronoun in ("he", "him", "she", "they", "them"):
        return re.sub(rf"\b{re.escape(pronoun)}\b", entity_name, query, count=1, flags=re.IGNORECASE)
    elif pronoun == "their":
        return re.sub(r"\btheir\b", f"{entity_name}'s", query, count=1, flags=re.IGNORECASE)
    elif "guest" in pronoun or "person" in pronoun or "speaker" in pronoun or "individual" in pronoun:
        return re.sub(rf"\b{re.escape(pronoun)}\b", entity_name, query, count=1, flags=re.IGNORECASE)

    return f"{query} {entity_name}"
