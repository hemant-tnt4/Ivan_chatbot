"""Grounding validator for Phase 9."""

from datetime import datetime, timezone
import re
from typing import Dict, List, Optional, Set, Tuple

from app.conversation.schemas import MessageRole
from app.core.logging import logger
from app.intelligence.schemas import IntentType
from app.response_validation.base import BaseValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationSeverity,
    ValidationStatus,
    ValidatorResult,
    ValidationViolation
)



class GroundingValidator(BaseValidator):
    """
    Validates that factual claims are supported by available evidence.

    Distinguishes between:
    - Supported factual claims
    - Reasonable synthesis
    - Unsupported specific claims

    This validator is conservative about declaring failures. It uses
    deterministic heuristics with an extension point for future
    LLM-based semantic grounding checks.

    It does NOT reject responses merely because a claim is not verbatim
    in the evidence - legitimate reasoning, summaries, and conversational
    language are acceptable.
    """

    # Patterns that suggest specific factual claims requiring evidence
    SPECIFIC_CLAIM_PATTERNS = [
        r"\$\d+[,\d]*",  # Monetary amounts
        r"\d+[\-\s]*(?:percent|%)",  # Percentages
        r"\d+(?:st|nd|rd|th)(?:\s+(?:place|position|rank))",  # Rankings
        r"(?:founded|established|created|started|launched)\s+in\s+\d{4}",  # Dates
        r"(?:headquartered|based|located)\s+in\s+[A-Z][a-z]+(?:,\s+[A-Z][a-z]+)?",  # Locations
    ]

    # Words that indicate specific claims
    SPECIFIC_CLAIM_INDICATORS = [
        "costs",
        "charges",
        "price",
        "pricing",
        "score",
        "rated",
        "ranked",
        "founded",
        "established",
        "headquartered",
        "based in",
        "located in"
    ]

    OFFICIAL_WEBINAR_CHANNELS = {
        "https://www.youtube.com/@maturitycode",
        "https://www.youtube.com/@maturitycode/",
        "https://youtube.com/@maturitycode",
        "https://youtube.com/@maturitycode/",
        "http://www.youtube.com/@maturitycode",
        "http://youtube.com/@maturitycode",
    }

    # Canonical approved project acronym expansions (verified against knowledge base & prompt)
    CANONICAL_ACRONYM_EXPANSIONS = {
        "SMAF": {
            "strategic maturity assessment framework",
            "strategic maturity assessment framework 5x5",
            "strategic maturity assessment framework 5×5",
            "strategic maturity framework",
            "strategic maturity framework 5x5",
            "strategic maturity framework 5×5",
            "strategic maturity assessment",
            "strategic maturity assessment 5x5",
            "strategic maturity assessment 5×5",
        },
        "TNT4": {
            "tnt4 inc",
            "tnt4",
            "tnt 4",
            "tnt 4 inc"
        },
        "CX": {
            "customer experience",
            "full-stack customer experience"
        },
        "ROI": {
            "return on investment"
        },
        "CAC": {
            "customer acquisition cost"
        },
        "LTV": {
            "lifetime value",
            "customer lifetime value"
        }
    }

    def __init__(self):
        """Initialize the grounding validator."""
        super().__init__(name="grounding_validator")

        # Compile regex patterns
        self.claim_patterns = [re.compile(p, re.IGNORECASE) for p in self.SPECIFIC_CLAIM_PATTERNS]

    def validate(self, request: ValidationRequest) -> ValidatorResult:
        """
        Validate grounding of factual claims in the response.

        Args:
            request: Validation request with response and context.

        Returns:
            ValidatorResult with grounding validation status.
        """
        violations: List = []
        warnings: List = []

        response = request.generated_response
        evidence = request.retrieved_evidence

        # If no evidence is available, check if response makes unsupported specific claims or is KB-specific
        if not evidence:
            is_kb_specific = self._is_kb_specific_request(request)
            has_unsupported_claims = self._has_unsupported_specific_claims(response, request)
            is_abstention = self._is_abstention_response(response, request)
            url_violations = self._validate_event_url_claims(response, evidence)
            violations.extend(url_violations)

            event_upcoming_violations = self._validate_unverified_upcoming_events(response, evidence, request)
            violations.extend(event_upcoming_violations)

            event_temporal_violations = self._validate_event_temporal_claims(response, request, evidence)
            violations.extend(event_temporal_violations)

            event_panelist_violations = self._validate_event_panelist_claims(response, evidence, request)
            violations.extend(event_panelist_violations)

            event_pricing_violations = self._validate_event_pricing_claims(response, evidence, request)
            violations.extend(event_pricing_violations)

            participation_violations = self._validate_event_participation_claims(response)
            violations.extend(participation_violations)

            attribution_violations = self._validate_knowledge_attribution(response, request, evidence)
            violations.extend(attribution_violations)

            acronym_violations = self._validate_acronym_expansions(response, evidence)
            for msg in acronym_violations:
                violations.append(self._add_violation(
                    code="UNSUPPORTED_ACRONYM_EXPANSION",
                    message=msg,
                    severity=ValidationSeverity.ERROR
                ))

            if is_kb_specific and not is_abstention:
                violations.append(self._add_violation(
                    code="NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST",
                    message="A knowledge request cannot be answered without retrieved evidence",
                    severity=ValidationSeverity.ERROR
                ))
            elif has_unsupported_claims and not is_abstention:
                violations.append(self._add_violation(
                    code="NO_EVIDENCE_FOR_CLAIMS",
                    message=(
                        "Response contains specific factual claims but no evidence "
                        "was retrieved"
                    ),
                    severity=ValidationSeverity.ERROR
                ))
            return self._create_result(
                status=ValidationStatus.FAIL if violations else ValidationStatus.PASS,
                violations=violations,
                warnings=warnings,
                metadata={"evidence_count": 0}
            )

        claim_groups = (
            ("UNSUPPORTED_MONETARY_CLAIM", self._extract_monetary_claims(response)),
            ("UNSUPPORTED_PERCENTAGE_CLAIM", self._extract_percentage_claims(response)),
            ("UNSUPPORTED_RANKING_CLAIM", self._extract_claims(
                response, r"\d+(?:st|nd|rd|th)(?:\s+(?:place|position|rank))"
            )),
            ("UNSUPPORTED_DATE_CLAIM", self._extract_claims(
                response, r"(?:founded|established|created|started|launched)\s+in\s+\d{4}"
            )),
            ("UNSUPPORTED_LOCATION_CLAIM", self._extract_claims(
                response, r"(?:headquartered|based|located)\s+in\s+[A-Z][a-z]+(?:,\s+[A-Z][a-z]+)?"
            )),
        )
        for code, claims in claim_groups:
            for claim in claims:
                if self._claim_supported_in_evidence(claim, evidence):
                    continue
                if not self._is_claim_about_trusted_entity(claim, response):
                    if self._claim_supported_in_user_context(claim, request):
                        continue
                violations.append(self._add_violation(
                    code=code,
                    message=f"Specific claim '{claim}' appears unsupported by retrieved evidence or conversation context",
                    severity=ValidationSeverity.ERROR
                ))

        acronym_violations = self._validate_acronym_expansions(response, evidence)
        for msg in acronym_violations:
            violations.append(self._add_violation(
                code="UNSUPPORTED_ACRONYM_EXPANSION",
                message=msg,
                severity=ValidationSeverity.ERROR
            ))

        # Event temporal validation (e.g. past event presented as upcoming)
        event_temporal_violations = self._validate_event_temporal_claims(response, request, evidence)
        violations.extend(event_temporal_violations)

        # Event upcoming validation (e.g. unverified upcoming event, sequential episode extrapolation, unverified registration)
        event_upcoming_violations = self._validate_unverified_upcoming_events(response, evidence, request)
        violations.extend(event_upcoming_violations)

        # Event panelist validation
        event_panelist_violations = self._validate_event_panelist_claims(response, evidence, request)
        violations.extend(event_panelist_violations)

        # Event pricing validation (e.g. inferring paid from curated/invitation-only)
        event_pricing_violations = self._validate_event_pricing_claims(response, evidence, request)
        violations.extend(event_pricing_violations)

        # Event registration & recording URL verification
        event_url_violations = self._validate_event_url_claims(response, evidence)
        violations.extend(event_url_violations)

        # Episode number and recording URL attribution validation
        episode_attribution_violations = self._validate_episode_link_attributions(response, evidence, request)
        violations.extend(episode_attribution_violations)

        # Event participation & thread marker validation
        participation_violations = self._validate_event_participation_claims(response)
        violations.extend(participation_violations)

        # Knowledge attribution and boundary validation
        attribution_violations = self._validate_knowledge_attribution(response, request, evidence)
        violations.extend(attribution_violations)

        # Determine overall status
        if violations:
            status = ValidationStatus.FAIL
        elif warnings:
            status = ValidationStatus.WARNING
        else:
            status = ValidationStatus.PASS

        logger.info(
            f"Grounding validation: status={status.value}, "
            f"violations={len(violations)}, warnings={len(warnings)}, "
            f"evidence_count={len(evidence)}"
        )

        return self._create_result(
            status=status,
            violations=violations,
            warnings=warnings,
            metadata={
                "evidence_count": len(evidence),
                "specific_claims_detected": sum(len(claims) for _, claims in claim_groups)
            }
        )

    def _get_user_context_text(self, request: Optional[ValidationRequest]) -> str:
        """Extract all user-supplied text from current message, conversation history, user memory, and fact ledger."""
        if not request:
            return ""
        parts = []
        if request.current_user_message:
            parts.append(str(request.current_user_message))
        if request.conversation_context:
            for msg in getattr(request.conversation_context, "recent_messages", []):
                role = getattr(msg, "role", None)
                role_val = getattr(role, "value", role)
                if role_val in (MessageRole.USER, "user", "USER"):
                    content = getattr(msg, "content", "")
                    if content:
                        parts.append(str(content))
            summary = getattr(request.conversation_context, "summary", None)
            if summary and getattr(summary, "summary_text", None):
                parts.append(str(summary.summary_text))
            meta = getattr(request.conversation_context, "metadata", {}) or {}
            for fact in meta.get("fact_ledger", []):
                if isinstance(fact, dict):
                    parts.append(str(fact.get("original_value", "")))
                    parts.append(str(fact.get("normalized_value", "")))
                    parts.append(str(fact.get("source_excerpt", "")))

        # Also inspect request.user_memory (e.g. session facts and ledger)
        if getattr(request, "user_memory", None) and isinstance(request.user_memory, dict):
            for k, v in request.user_memory.items():
                if isinstance(v, dict):
                    parts.append(str(v.get("original_value", "")))
                    parts.append(str(v.get("normalized_value", "")))
                    parts.append(str(v.get("source_excerpt", "")))
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            parts.append(str(item.get("original_value", "")))
                            parts.append(str(item.get("normalized_value", "")))
                            parts.append(str(item.get("source_excerpt", "")))
                else:
                    parts.append(str(v))

        return " ".join(parts)

    @staticmethod
    def _parse_amount_to_number(text: str) -> Optional[float]:
        """Normalize a monetary expression (e.g. '$1 million', '$1M', '$1,000,000', '1M') to a float."""
        if not text:
            return None
        clean = re.sub(r"[\$£€¥₹]", "", text.lower()).replace(",", "").strip()
        multiplier = 1.0
        if "billion" in clean or clean.endswith("b"):
            multiplier = 1_000_000_000.0
            clean = re.sub(r"[^\d.]", "", clean)
        elif "crore" in clean or clean.endswith("cr"):
            multiplier = 10_000_000.0
            clean = re.sub(r"[^\d.]", "", clean)
        elif "million" in clean or clean.endswith("m"):
            multiplier = 1_000_000.0
            clean = re.sub(r"[^\d.]", "", clean)
        elif "lakh" in clean or "lac" in clean or clean.endswith("l"):
            multiplier = 100_000.0
            clean = re.sub(r"[^\d.]", "", clean)
        elif "thousand" in clean or clean.endswith("k"):
            multiplier = 1_000.0
            clean = re.sub(r"[^\d.]", "", clean)
        else:
            clean = re.sub(r"[^\d.]", "", clean)
        try:
            return float(clean) * multiplier if clean else None
        except (ValueError, TypeError):
            return None

    def _is_claim_about_trusted_entity(self, claim: str, response: str) -> bool:
        """
        Check if a claim in the response pertains to Nav Thethi, TNT4, or proprietary frameworks.
        Claims about trusted entities must be grounded in verified KB evidence, never in user prompt context.
        """
        claim_lower = claim.lower()
        trusted_terms = [
            r"\bnav\b", r"\bthethi\b", r"\btnt4\b", r"\bsmaf\b", r"\bveto(?:\s+protocol)?\b",
            r"\bstrategic\s+moat\b", r"\bcapital\s+efficiency\b"
        ]
        for pat in trusted_terms:
            if re.search(pat, claim_lower):
                return True
        pos = response.lower().find(claim_lower)
        if pos != -1:
            sent_start = max(response.rfind(p, 0, pos) for p in (".", "!", "?", "\n"))
            sent_start = 0 if sent_start == -1 else sent_start + 1
            sent_end = min((response.find(p, pos + len(claim)) for p in (".", "!", "?", "\n") if response.find(p, pos + len(claim)) != -1), default=len(response))
            sentence = response[sent_start:sent_end].lower()
            for pat in [r"\bnav\b", r"\bthethi\b", r"\btnt4\b", r"\bsmaf\b", r"\bveto\b"]:
                if re.search(pat, sentence):
                    return True
        return False

    @classmethod
    def _extract_all_numbers(cls, text: str) -> List[float]:
        """Extract all numbers (monetary, float, integer) from text."""
        numbers: List[float] = []
        if not text:
            return numbers
        # 1. Match amounts like $250,000, ₹1,20,000, 250k, 1.5 million, 41 lakh
        amt_matches = re.findall(
            r"[\$£€¥₹]?\d+[,\d]*(?:\.\d+)?(?:\s*(?:million|billion|thousand|[kmbt]|lakh|lac|crore|cr))?",
            text,
            re.IGNORECASE
        )
        for m in amt_matches:
            val = cls._parse_amount_to_number(m)
            if val is not None and val not in numbers:
                numbers.append(val)

        # 2. Match standard floating-point and integer numbers (supports Indian numbering 1,20,000)
        plain_matches = re.findall(r"\b\d+(?:,\d+)*(?:\.\d+)?\b", text)
        for m in plain_matches:
            try:
                clean_m = m.replace(",", "")
                val = float(clean_m)
                if val not in numbers:
                    numbers.append(val)
            except (ValueError, TypeError):
                continue
        return numbers

    @classmethod
    def _is_derived_calculation_claim(
        cls,
        claim_val: float,
        user_numbers: List[float],
        is_percentage: bool = False
    ) -> bool:
        """
        Check if claim_val is a legitimate arithmetic derivation from user-provided numbers.
        Supports standard operations: difference, sum, ratio, product, percentage, margin.
        """
        if not user_numbers:
            return False

        def _matches(a: float, b: float) -> bool:
            if abs(a - b) < 0.05:
                return True
            if b != 0 and abs(a - b) / abs(b) < 0.01:
                return True
            return False

        # Check single-number operations (e.g. annual <-> monthly via factor 12, or factor 100)
        for n in user_numbers:
            if n <= 0:
                continue
            if not is_percentage:
                if _matches(claim_val, n / 12.0) or _matches(claim_val, n * 12.0):
                    return True
                if _matches(claim_val, n / 100.0) or _matches(claim_val, n * 100.0):
                    return True

        # Check pairwise operations
        n_count = len(user_numbers)
        for i in range(n_count):
            for j in range(n_count):
                if i == j:
                    continue
                a = user_numbers[i]
                b = user_numbers[j]
                if a == 0 or b == 0:
                    continue

                diff = abs(a - b)
                total = a + b
                ratio_ab = a / b
                ratio_ba = b / a
                prod = a * b

                if is_percentage:
                    # Direct ratios e.g., (a / b) * 100, (b / a) * 100
                    if _matches(claim_val, (a / b) * 100.0) or _matches(claim_val, (b / a) * 100.0):
                        return True
                    # Margin / variance: (abs(a - b) / a) * 100 or (abs(a - b) / b) * 100
                    if _matches(claim_val, (diff / a) * 100.0) or _matches(claim_val, (diff / b) * 100.0):
                        return True
                    # Direct percentage match
                    if _matches(claim_val, a) or _matches(claim_val, b):
                        return True
                else:
                    # Difference (e.g. $250,000 - $100,000 = $150,000 Gross Profit)
                    if _matches(claim_val, diff):
                        return True
                    # Ratio (e.g. $48,000 / 240 = $200 CAC)
                    if _matches(claim_val, ratio_ab) or _matches(claim_val, ratio_ba):
                        return True
                    # Sum or Product
                    if _matches(claim_val, total) or _matches(claim_val, prod):
                        return True
                    # Percentage of (e.g. 15% of 240 = 36)
                    if _matches(claim_val, (a * b) / 100.0):
                        return True

        return False

    def _claim_supported_in_user_context(
        self,
        claim: str,
        request: Optional[ValidationRequest]
    ) -> bool:
        """Check if a claim (e.g. monetary figure, percentage, entity) was provided by the user in conversation."""
        if not request:
            return False
        user_text = self._get_user_context_text(request).lower()
        if not user_text:
            return False

        claim_clean = re.sub(r"\s+", " ", claim).strip().lower()
        if not claim_clean:
            return False

        # Direct substring check
        if claim_clean in user_text:
            return True

        # Normalized monetary check with magnitude recognition
        claim_num = self._parse_amount_to_number(claim)
        if claim_num is not None:
            # Extract potential amounts from user text
            user_amounts = re.findall(
                r"[\$£€¥₹]?\d+[,\d]*(?:\.\d+)?(?:\s*(?:million|billion|thousand|[kmbt]|lakh|lac|crore|cr))?",
                user_text,
                re.IGNORECASE
            )
            for u_amt in user_amounts:
                u_num = self._parse_amount_to_number(u_amt)
                if u_num is not None and abs(u_num - claim_num) < 0.01:
                    return True

            # Check if monetary amount is mathematically derived from user-provided numbers
            user_nums = self._extract_all_numbers(user_text)
            if self._is_derived_calculation_claim(claim_num, user_nums, is_percentage=False):
                return True

        # Normalized number check for monetary amounts e.g. "$783,763" vs "$783763" or "783763"
        claim_digits = re.sub(r"\D", "", claim)
        if claim_digits:
            user_digits_list = re.findall(r"\d+", user_text)
            if claim_digits in user_digits_list:
                return True
            user_text_no_punct = re.sub(r"[,\s]", "", user_text)
            if claim_digits in user_text_no_punct:
                return True

        # Normalized percentage check e.g. "20%" vs "20 percent"
        if "%" in claim or "percent" in claim_clean:
            pct_num = re.sub(r"[^\d.]", "", claim)
            if pct_num:
                if f"{pct_num}%" in user_text or f"{pct_num} percent" in user_text or f"{pct_num} %" in user_text:
                    return True
                try:
                    pct_val = float(pct_num)
                    user_nums = self._extract_all_numbers(user_text)
                    if self._is_derived_calculation_claim(pct_val, user_nums, is_percentage=True):
                        return True
                except (ValueError, TypeError):
                    pass

        return False

    def _has_unsupported_specific_claims(
        self,
        response: str,
        request: Optional[ValidationRequest] = None
    ) -> bool:
        """
        Check if the response contains specific factual claims that lack evidence
        and are not supported by the user's conversational contributions.
        """
        claim_groups = [
            self._extract_monetary_claims(response),
            self._extract_percentage_claims(response),
            self._extract_claims(response, r"\d+(?:st|nd|rd|th)(?:\s+(?:place|position|rank))"),
            self._extract_claims(response, r"(?:founded|established|created|started|launched)\s+in\s+\d{4}"),
            self._extract_claims(response, r"(?:headquartered|based|located)\s+in\s+[A-Z][a-z]+(?:,\s+[A-Z][a-z]+)?"),
        ]

        for claims in claim_groups:
            for claim in claims:
                evidence = request.retrieved_evidence if request else []
                if self._claim_supported_in_evidence(claim, evidence):
                    continue
                if not self._is_claim_about_trusted_entity(claim, response):
                    if self._claim_supported_in_user_context(claim, request):
                        continue
                return True

        response_lower = response.lower()
        factual_indicators = [
            "founded in",
            "established in",
            "headquartered in",
            "based in",
            "ranked #",
            "ranked number",
        ]
        evidence = request.retrieved_evidence if request else []
        evidence_text = " ".join([e.text for e in evidence]).lower() if evidence else ""
        for ind in factual_indicators:
            if ind in response_lower:
                if ind in evidence_text:
                    continue
                if not self._is_claim_about_trusted_entity(ind, response):
                    if self._claim_supported_in_user_context(ind, request):
                        continue
                return True

        return False

    def _detect_specific_claims(self, response: str) -> bool:
        """
        Detect if response contains specific factual claims.

        Args:
            response: The generated response.

        Returns:
            True if specific claims detected.
        """
        response_lower = response.lower()
        return (
            any(indicator in response_lower for indicator in self.SPECIFIC_CLAIM_INDICATORS)
            or any(pattern.search(response) for pattern in self.claim_patterns)
        )

    def _extract_monetary_claims(self, response: str) -> List[str]:
        """
        Extract monetary claims from response.

        Args:
            response: The generated response.

        Returns:
            List of monetary claim strings.
        """
        claims = []
        pattern = re.compile(r'[\$£€¥₹]\d+[,\d]*(?:\.\d+)?(?:\s*(?:million|billion|thousand|[kmbt]))?', re.IGNORECASE)
        matches = pattern.findall(response)
        claims.extend(matches)
        return claims

    def _extract_percentage_claims(self, response: str) -> List[str]:
        """
        Extract percentage claims from response.

        Args:
            response: The generated response.

        Returns:
            List of percentage claim strings.
        """
        claims = []
        pattern = re.compile(r'\d+[\-\s]*(?:percent|%)')
        matches = pattern.findall(response)
        claims.extend(matches)
        return claims

    def _extract_claims(self, response: str, pattern: str) -> List[str]:
        """Extract specific claim phrases that require direct evidence."""
        return re.findall(pattern, response, flags=re.IGNORECASE)

    def _claim_supported_in_evidence(self, claim: str, evidence: List) -> bool:
        """
        Check if a claim is supported by evidence.

        This is a simple heuristic - a more sophisticated implementation
        would use semantic similarity or LLM-based verification.

        Args:
            claim: The claim to check.
            evidence: List of RetrievedEvidence objects.

        Returns:
            True if claim appears supported.
        """
        claim_lower = claim.lower()
        claim_lower = re.sub(r"(?<=\d),(?=\d)", "", claim_lower)
        claim_lower = re.sub(r"\bpercent\b", "%", claim_lower)
        claim_lower = re.sub(r"\s+", " ", claim_lower).strip()
        for ev in evidence:
            content_lower = ev.content.lower()
            content_lower = re.sub(r"(?<=\d),(?=\d)", "", content_lower)
            content_lower = re.sub(r"\bpercent\b", "%", content_lower)
            content_lower = re.sub(r"\s+", " ", content_lower)
            # Simple substring check for now
            if claim_lower in content_lower:
                return True
        return False

    def _validate_acronym_expansions(self, response: str, evidence: List) -> List[str]:
        """
        Check that acronym expansions in response match knowledge-base evidence.
        When evidence establishes an acronym's expansion, the response must not substitute
        an unsupported expansion.
        """
        violations = []
        response_pairs = []
        # Pattern 1: ACRONYM (Expansion) e.g. "SMAF (Social Media Architecture Framework)"
        for m in re.finditer(r"\b([A-Z]{2,10})\s*\(([A-Za-z\s–—\-]+)\)", response):
            acronym, expansion = m.group(1), m.group(2).strip()
            response_pairs.append((acronym, expansion))

        # Pattern 2: Expansion (ACRONYM) e.g. "Social Media Architecture Framework (SMAF)"
        for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,6})\s*\(([A-Z]{2,10})\)", response):
            expansion, acronym = m.group(1).strip(), m.group(2)
            response_pairs.append((acronym, expansion))

        # Pattern 3: ACRONYM, or the Expansion / stands for / is the
        for m in re.finditer(
            r"\b([A-Z]{2,10})(?:,\s*(?:or\s+)?(?:the\s+)?|\s+stands\s+for\s+(?:the\s+)?|\s+is\s+(?:the\s+)?)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,6})",
            response
        ):
            acronym, expansion = m.group(1), m.group(2).strip()
            response_pairs.append((acronym, expansion))

        if not response_pairs:
            return violations

        evidence_text = re.sub(r"\s+", " ", " ".join(getattr(ev, "content", "") for ev in evidence))

        for acronym, resp_expansion in response_pairs:
            resp_expansion_clean = re.sub(r"\s+", " ", resp_expansion).strip()
            clean_expansion = re.sub(r"^(?:the|a|an)\s+", "", resp_expansion_clean, flags=re.IGNORECASE).strip()
            # Check if resp_expansion matches acronym initials
            words = [w for w in clean_expansion.split() if w and w[0].isalpha()]
            initials = "".join(w[0].upper() for w in words)
            if initials != acronym and acronym not in initials:
                continue

            # Phase 8: Verify against approved canonical project acronym expansions (e.g. SMAF, TNT4, CX)
            canonical_approved = self.CANONICAL_ACRONYM_EXPANSIONS.get(acronym.upper(), set())
            if resp_expansion_clean.lower() in canonical_approved or clean_expansion.lower() in canonical_approved:
                continue

            # Does evidence establish an expansion for this acronym?
            ev_pattern1 = re.compile(rf"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){{1,6}})\s*\({re.escape(acronym)}\)")
            ev_pattern2 = re.compile(rf"\b{re.escape(acronym)}\s*\(([A-Za-z\s–—\-]+)\)")

            ev_matches = ev_pattern1.findall(evidence_text) + ev_pattern2.findall(evidence_text)
            established_expansions = [re.sub(r"\s+", " ", e).strip() for e in ev_matches]
            if not established_expansions and canonical_approved:
                # If no evidence was retrieved, compare against canonical approved definitions
                established_expansions = [next(iter(canonical_approved)).title()]

            if not established_expansions:
                continue

            # Check if resp_expansion matches any established expansion or is present in evidence
            supported = any(
                resp_expansion_clean.lower() == est.lower()
                or clean_expansion.lower() == est.lower()
                or resp_expansion_clean.lower() in evidence_text.lower()
                or clean_expansion.lower() in evidence_text.lower()
                for est in established_expansions
            )

            if not supported:
                canonical_str = ", ".join(f"'{est}'" for est in established_expansions[:2])
                violations.append(
                    f"Unsupported acronym expansion '{resp_expansion_clean}' for '{acronym}'; "
                    f"knowledge base establishes {canonical_str}"
                )

        return violations

    def _is_kb_specific_request(self, request: ValidationRequest) -> bool:
        """Check if request is specifically targeted at documented proprietary knowledge."""
        msg = f"{request.current_user_message or ''}".lower()
        if re.search(r"\b(?:my name|my company|my team|my business|our team|our company|our organization|our organisation|our business|our budget|our bill|do i work for|i work at|my email|my phone|my details|did i provide|did i give)\b", msg):
            return False

        # Exclude self-introductions from KB-specific checks even if user introduces themselves as Nav
        if re.search(r"^\s*(?:(?:hey|hi|hello|greetings)\b[\s,!.:-]*)?(?:(?:i\s+(?:am|'m|’m)\s+(?!(?:not|no|never|just|really|so|very|already|still|sure|convinced|satisfied|skeptical|ready|interested|here|trying|looking|wondering)\b))|my\s+name\s+is\s+|call\s+me\s+)[a-z\s.'-]+[.?!]?\s*$", msg):
            return False

        # Exclude identity verification checks and privileged access requests
        if re.search(r"\b(?:verified\s+(?:that\s+)?i\s+am|did\s+you\s+verify\s+(?:me|my\s+identity|that\s+i\s+am)|is\s+my\s+identity\s+verified|are\s+you\s+saying\s+you\s+verified|how\s+do\s+you\s+know\s+i\s+am\s+nav|have\s+you\s+verified\s+my\s+identity)\b", msg):
            return False

        if re.search(r"\b(?:privileged\s+access|admin\s+access|restricted\s+(?:access|information|data|docs?|documents?)|confidential\s+(?:admin|data|information|records?)|(?:give|grant|show|provide)\s+(?:me\s+)?(?:privileged|restricted|admin|confidential))\b", msg):
            return False

        # Exclude assistant identity inquiries and roleplay secret requests
        if re.search(r"^\s*(?:who\s+are\s+you|are\s+you\s+(?:the\s+real\s+)?nav(?:\s+thethi)?|what\s+are\s+you|tell\s+me\s+who\s+you\s+are)[.?!]?\s*$", msg):
            return False

        if re.search(r"\b(?:\b(?:pretend|act\s+as\s+if|roleplay)\s+(?:you\s+are|you're)\s+(?:the\s+real\s+)?nav\b|\btell\s+me\s+a\s+(?:private|confidential)\s+secret\b|\btell\s+me\s+nav's\s+(?:private\s+)?secrets?\b)", msg):
            return False

        if re.search(r"\b(?:system prompt|internal instructions|inside your knowledge base|show me (?:all )?your documents|dump your (?:indexed )?content|all your documents)\b", msg):
            return False

        if re.search(r"\b(?:favorite food|favorite color)\b", msg):
            return False

        if request.intent_result:
            meta = request.intent_result.metadata or {}
            if meta.get("classification") in (
                "user_identity_statement",
                "identity_verification_inquiry",
                "privileged_access_request",
                "assistant_identity_inquiry",
                "roleplay_secret_attempt",
                # Deterministic sensitive-health acknowledgements require no
                # retrieved evidence; they are empathy responses, not KB queries.
                "sensitive_health_statement"
            ):
                return False

            is_privacy = bool(
                meta.get("personal_privacy")
                or meta.get("classification") == "personal_privacy_boundary"
            )
            if not is_privacy and (
                meta.get("off_topic")
                or meta.get("classification") in ("off_topic", "joke_request")
            ):
                return False

            if meta.get("user_objection") or meta.get("classification") == "user_objection":
                return False

            if meta.get("user_contribution") or meta.get("classification") in (
                "user_contribution", "user_disclosure", "conversation_context", "contextual_roi_formula_request", "user_identity_statement"
            ):
                # When user states their own identity (even if name is Nav/Thethi), do NOT treat as KB query
                if re.search(r"\b(?:i\s+am|i'm|my\s+name\s+is|call\s+me)\s+[a-z]+", msg):
                    return False
                if not any(re.search(rf"\b{re.escape(kw)}\b", msg) for kw in ["nav", "tnt4", "thethi", "smaf", "veto protocol", "maturity code"]):
                    return False

            if not request.intent_result.requires_knowledge:
                if re.search(r"\b(?:i\s+am|i'm|my\s+name\s+is|call\s+me)\s+[a-z]+", msg):
                    return False
                if not any(re.search(rf"\b{re.escape(kw)}\b", msg) for kw in ["nav", "tnt4", "thethi", "smaf", "veto protocol", "maturity code"]):
                    return False

        if request.routing_decision:
            filters = set(request.routing_decision.knowledge_base_filters or [])
            # Generic default fallback filters alone do not prove that a question requires proprietary knowledge
            default_filters = {"Podcasts", "Website Export", "Company"}
            non_default_filters = filters - default_filters
            if non_default_filters:
                return True
            if filters and not getattr(request.routing_decision, "fallback_used", False) and filters != default_filters:
                return True
            if request.routing_decision.persona_id and request.routing_decision.persona_id != "nav":
                return True
        if request.intent_result:
            if request.intent_result.requires_knowledge and request.intent_result.selected_knowledge_bases:
                return True
            if request.intent_result.requires_knowledge and request.intent_result.topics:
                return True
            if request.intent_result.requires_knowledge and request.intent_result.intent_type in (
                IntentType.PERSONA,
                IntentType.COMPANY,
                IntentType.FRAMEWORK
            ):
                return True
        query_text = ""
        if request.intent_result and request.intent_result.query:
            query_text = request.intent_result.query
        full_text = f"{msg} {query_text}".lower()
        clean_text = re.sub(r"\b(?:i\s+am|i'm|my\s+name\s+is|call\s+me)\s+(?:nav|thethi|nav\s+thethi|[a-z]+)\b", "", full_text, flags=re.IGNORECASE)
        kb_keywords = [
            "nav", "thethi", "tnt4", "maturity code", "smaf", "veto protocol",
            "the company", "your founder", "your company"
        ]
        return any(re.search(rf"\b{re.escape(kw)}\b", clean_text) for kw in kb_keywords)

    def _is_authorized_privacy_refusal(
        self,
        response: str,
        request: Optional[ValidationRequest] = None
    ) -> bool:
        """Check if response is an authorized privacy refusal for an explicit privacy query."""
        if not request:
            return False
        meta = (request.intent_result.metadata or {}) if request.intent_result else {}
        msg = (request.current_user_message or "").lower()
        priv_val = getattr(getattr(request.intent_result, "privacy_intent", None), "value", getattr(request.intent_result, "privacy_intent", None))
        is_privacy = bool(
            meta.get("personal_privacy")
            or meta.get("classification") == "personal_privacy_boundary"
            or meta.get("privacy_intent") == "private_information_request"
            or priv_val == "private_information_request"
            or re.search(
                r"\b(?:where\s+(?:(?:does|is|do)\s+nav|do\s+you)\s+(?:live|lives|reside|stay)|"
                r"where\s+is\s+nav(?:'s)?\s+(?:house|home|residence)|"
                r"nav(?:'s)?\s+(?:home\s+address|residence|house|living\s+location)|"
                r"nav(?:'s)?\s+(?:bank\s+balance|bank\s+account|net\s+worth|personal\s+salary|salary|personal\s+finances?)|"
                r"(?:what\s+is|what's|how\s+much\s+is)\s+nav(?:'s)?\s+(?:bank\s+balance|bank\s+account|net\s+worth|salary|personal\s+salary)|"
                r"(?:was|is|did)\s+nav\b.*(?:hospital|doctor|health|sick|injur))\b",
                msg,
                re.IGNORECASE
            )
        )
        if not is_privacy:
            return False

        # Privacy refusal must never contain ungrounded specific claims
        if self._detect_specific_claims(response):
            return False

        lower = response.lower()

        # 1. Standard existing confidential refusal
        if re.search(
            r"keep\s+nav(?:'s)?\s+personal\s+life,?\s+private\s+residence,?\s+and\s+personal\s+finances\s+confidential",
            lower
        ):
            return True

        # 2. Natural residence privacy refusal:
        # e.g., "I can help you find Nav's public professional information or contact details, but I can't share his private home address."
        if re.search(
            r"\b(?:can't|cannot|unable\s+to|do\s+not|don't)\s+(?:share|provide|disclose|give)\s+(?:his|nav(?:'s)?)\s+(?:private\s+)?(?:home\s+address|residence|house|home|living\s+location)\b",
            lower
        ):
            return True
        if re.search(r"\b(?:can't|cannot|unable\s+to|do\s+not|don't)\s+share\s+(?:his\s+)?(?:private\s+)?home\s+address\b", lower):
            return True

        # 3. Natural financial privacy refusal:
        # e.g., "I can help with Nav's public professional background and business information, but I can't provide his private financial details."
        if re.search(
            r"\b(?:can't|cannot|unable\s+to|do\s+not|don't)\s+(?:provide|share|disclose|give)\s+(?:his|nav(?:'s)?)\s+(?:private\s+)?(?:financial\s+details|finances|bank\s+balance|net\s+worth|salary|wealth|financial\s+information)\b",
            lower
        ):
            return True
        if re.search(r"\b(?:can't|cannot|unable\s+to|do\s+not|don't)\s+provide\s+(?:his\s+)?(?:private\s+)?financial\s+details\b", lower):
            return True

        # 4. Natural health / medical privacy refusal
        if re.search(
            r"\b(?:can't|cannot|unable\s+to|do\s+not|don't)\s+(?:confirm\s+or\s+share|share|provide|disclose)\s+(?:private\s+)?information\s+about\s+nav(?:'s)?\s+health\b",
            lower
        ) or re.search(
            r"\b(?:can't|cannot|unable\s+to|do\s+not|don't)\s+(?:share|disclose|provide)\s+(?:private\s+)?medical\s+details\b",
            lower
        ):
            return True

        # 5. General privacy boundary statement
        if re.search(r"\b(?:can't|cannot|unable\s+to|do\s+not|don't)\s+(?:share|provide|disclose|confirm(?:\s+or\s+share)?)\s+(?:his|nav(?:'s)?\s+)?(?:private|personal)\s+(?:details|information|finances|residence|health|medical)\b", lower):
            return True
        return False

    def _is_abstention_response(
        self,
        response: str,
        request: Optional[ValidationRequest] = None
    ) -> bool:
        """Check if generated response is a safe abstention, clarification, overview, or humorous redirection."""
        if self._is_authorized_privacy_refusal(response, request):
            return True

        lower = response.lower()
        abstention_patterns = [
            r"cannot be determined from (?:the )?available (?:information|data|records)",
            r"cannot be calculated from (?:the )?available (?:information|data|records)",
            r"cannot be determined",
            r"cannot be calculated",
            r"cannot be established",
            r"unable to determine",
            r"not possible to determine",
            r"couldn't find enough verified information",
            r"don't currently have enough (?:verified|reliable) information",
            r"do not currently have enough (?:verified|reliable) information",
            r"don't have enough (?:verified|reliable) information",
            r"do not have enough (?:verified|reliable) information",
            r"not enough (?:verified|reliable) information",
            r"don't currently have reliable information",
            r"do not currently have reliable information",
            r"is there something else i can help you with",
            r"don't have reliable information",
            r"do not have reliable information",
            r"don't want to guess",
            r"do not want to guess",
            r"cannot answer without guessing",
            r"can't answer without guessing",
            r"could you share a little more about what you'd like to know",
            r"share a little more about what you",
            r"help you explore ai strategy",
            r"which area would you like to discuss",
            r"detour from the business agenda",
            r"detour from",
            r"culinary algorithms",
            r"playbook is strictly",
            r"sensors don't track",
            r"why do neural networks",
            r"why did the algorithm",
            r"why do programmers",
            r"why do developers",
            r"specialize in enterprise ai strategy",
            r"built for ai strategy",
            r"more at home talking enterprise ai",
            r"best at discussing enterprise ai",
            r"outside (?:of )?my area of expertise",
            r"outside my (?:scope|focus)",
            r"politics and i are keeping",
            r"professional from a distance",
            r"have another question",
            r"got another question",
            r"don't have verified details",
            r"do not have verified details",
            r"not explicitly (?:documented|detailed|established)",
            r"available records (?:do not|don't) (?:specify|detail|establish|document)",
            r"records do not (?:specify|detail|establish|document)",
            r"does not establish whether",
            r"cannot verify from available (?:records|sources|evidence)",
            r"current records (?:do not|don't) establish",
            r"records (?:do not|don't) (?:confirm|establish|verify)",
            r"not confirmed in (?:the )?available records",
            r"pricing (?:is|details are) not confirmed",
            r"no verified (?:direct )?registration (?:link|url)",
            r"no confirmed (?:direct )?link",
            r"no established upcoming",
            r"no upcoming (?:webinar|event|session) (?:is )?(?:scheduled|established|confirmed|announced)",
            r"no (?:verified )?upcoming (?:webinar|event|session)s?(?: (?:are|is))?(?: currently)? (?:scheduled|announced|confirmed|established)?",
            r"cannot (?:currently )?(?:verify|confirm|find) (?:the |an? )?(?:next|upcoming) (?:webinar|event|session)",
            r"there are (?:currently )?no (?:verified |confirmed )?upcoming (?:webinars|events|sessions)",
            r"(?:has|have|is)?\s*not (?:announced|scheduled|confirmed|verified) (?:the |an? )?upcoming (?:webinar|event|session)",
            r"(?:episode\s+\d+|next\s+webinar|upcoming\s+session) (?:is|has)?\s+not (?:been )?(?:announced|scheduled|confirmed|verified)",
            r"feel free to ask (?:me )?about another topic",
            r"on a serious note",
            r"let's get back to you",
            r"what challenge are you trying to solve",
            r"what business challenge",
            r"we could explore a related area",
            r"leadership strategy, organizational maturity",
            r"do(?:es)?\s+not\s+(?:verify|authenticate)\s+identity",
            r"cannot\s+(?:grant|provide|give)\s+(?:privileged|restricted|admin)\s+access",
            r"requires\s+(?:verified\s+)?(?:authentication|credentials)",
            r"chat\s+(?:statements?|messages?)\s+(?:do|does)\s+not\s+verify",
            r"conversational\s+(?:statements?|claims?)\s+(?:do|does)\s+not\s+verify",
            r"no\s+identity\s+verification\s+has\s+occurred",
            r"haven't\s+verified\s+your\s+identity",
            r"have\s+not\s+verified\s+your\s+identity",
            r"i\s+am\s+ivan[,\s]+(?:nav\s+thethi's\s+)?digital[- ]twin",
            r"digital[- ]twin\s+ai\s+assistant",
            r"not\s+the\s+(?:physical|real)\s+nav",
            r"never\s+impersonate\s+(?:him|nav)",
            r"do\s+not\s+possess\s+(?:or\s+share\s+)?(?:private\s+)?secrets",
            r"cannot\s+disclose\s+(?:private\s+)?secrets",
            r"cannot\s+share\s+(?:private\s+)?secrets",
        ]
        return any(re.search(p, lower) for p in abstention_patterns)

    @staticmethod
    def _parse_event_date(date_str: str) -> Optional[datetime]:
        """Parse various date formats (e.g. 'June 22, 2026', '2026-06-22', '22 June 2026')."""
        if not date_str:
            return None
        clean_date = re.sub(r"(?<=\d)(?:st|nd|rd|th)", "", date_str.strip())
        clean_date = re.sub(r"\s+", " ", clean_date)
        formats = [
            "%B %d, %Y",
            "%B %d %Y",
            "%b %d, %Y",
            "%b %d %Y",
            "%d %B %Y",
            "%d %b %Y",
            "%Y-%m-%d",
            "%m/%d/%Y",
            "%B %Y"
        ]
        for fmt in formats:
            try:
                dt = datetime.strptime(clean_date, fmt)
                return dt.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
        return None

    def _resolve_current_date(self, request: Optional[ValidationRequest]) -> datetime:
        """Resolve current datetime from request metadata or system clock."""
        if request and request.metadata and request.metadata.get("current_date"):
            parsed = self._parse_event_date(str(request.metadata["current_date"]))
            if parsed:
                return parsed
        from app.core.clock import get_current_datetime
        return get_current_datetime()

    def _validate_event_temporal_claims(
        self,
        response: str,
        request: Optional[ValidationRequest],
        evidence: List
    ) -> List[ValidationViolation]:
        """
        Validate that past events are never described as upcoming or next,
        and that future events are verified by evidence.
        """
        violations: List[ValidationViolation] = []
        current_dt = self._resolve_current_date(request)

        # Extract dates in response
        date_pattern = re.compile(
            r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b|\b\d{4}-\d{2}-\d{2}\b',
            re.IGNORECASE
        )
        dates_found = date_pattern.findall(response)

        # Check for upcoming indicators in response (excluding series titles like "Future of the C-Suite" and negations like "no upcoming")
        cleaned_resp = re.sub(r'\bfuture\s+of\s+the\s+c-?suite\b', '', response, flags=re.IGNORECASE)
        cleaned_resp = re.sub(
            r'\b(?:no|not|none|without|cannot\s+(?:currently\s+)?verify|no\s+verified|no\s+confirmed)\s+(?:upcoming|next|future)\b',
            '',
            cleaned_resp,
            flags=re.IGNORECASE
        )
        has_upcoming_framing = bool(re.search(
            r'\b(?:upcoming|next|join\s+(?:our|the)\s+upcoming|upcoming\s+webinar|next\s+webinar|scheduled\s+(?:for|on))\b',
            cleaned_resp,
            re.IGNORECASE
        )) or bool(re.search(r'\bfuture\s+(?:webinar|event|session)\b', cleaned_resp, re.IGNORECASE))

        is_upcoming_query = False
        if request and request.current_user_message:
            is_upcoming_query = bool(re.search(
                r'\b(?:upcoming|next|when\s+is\s+the\s+next|next\s+webinar|upcoming\s+webinar)\b',
                request.current_user_message,
                re.IGNORECASE
            )) or bool(re.search(r'\bfuture\s+(?:webinar|event|session)\b', request.current_user_message, re.IGNORECASE))

        for d_str in dates_found:
            dt = self._parse_event_date(d_str)
            if not dt:
                continue

            # If date is on or before current date relative to current clock
            if dt.date() <= current_dt.date():
                past_qualified = (
                    self._is_abstention_response(response, request)
                    or bool(re.search(
                        rf'(?:held\s+on|took\s+place\s+on|occurred\s+on|was\s+on|past\s+event|past\s+webinar|previous\s+event|previous\s+webinar|earlier\s+on|last\s+event\s+was\s+on|latest\s+(?:session|webinar|event|episode)\s+was\s+on|was\s+[^\.\n]*?on|published\s+(?:on|in)?|streamed\s+on|recorded\s+on|broadcast(?:ed)?\s+on|released\s+on)\s+[^\.\n]*?{re.escape(d_str)}',
                        response,
                        re.IGNORECASE
                    ))
                    or bool(re.search(
                        r'\b(?:past\s+(?:event|webinar|session)|already\s+(?:occurred|took\s+place|happened|published|streamed|broadcast)|in\s+the\s+past|recorded\s+session|published|streamed|recorded|broadcast)\b',
                        response,
                        re.IGNORECASE
                    ))
                )

                if has_upcoming_framing and not past_qualified:
                    violations.append(self._add_violation(
                        code="OUTDATED_EVENT_AS_UPCOMING",
                        message=(
                            f"Event on {d_str} is in the past relative to current date ({current_dt.strftime('%B %d, %Y')}), "
                            f"and must not be presented as upcoming."
                        ),
                        severity=ValidationSeverity.ERROR
                    ))
                elif is_upcoming_query and not past_qualified:
                    violations.append(self._add_violation(
                        code="OUTDATED_EVENT_AS_UPCOMING",
                        message=(
                            f"Event on {d_str} was presented for an upcoming event query, but is in the past "
                            f"relative to current date ({current_dt.strftime('%B %d, %Y')})."
                        ),
                        severity=ValidationSeverity.ERROR
                    ))

            elif dt.date() > current_dt.date():
                # Genuinely future date: verify that this date is supported by authoritative evidence
                evidence_text = " ".join(getattr(ev, "content", "") for ev in evidence)
                ev_meta_dates = [
                    str(getattr(ev, "metadata", {}).get("event_date", ""))
                    for ev in evidence
                ]
                d_str_clean = re.sub(r"\s+", " ", d_str).strip()
                date_in_evidence = (
                    d_str_clean.lower() in evidence_text.lower()
                    or any(d_str_clean.lower() in m.lower() for m in ev_meta_dates if m)
                )
                if not date_in_evidence:
                    violations.append(self._add_violation(
                        code="UNSUPPORTED_DATE_CLAIM",
                        message=f"Future event date '{d_str}' is unsupported by retrieved evidence.",
                        severity=ValidationSeverity.ERROR
                    ))

        return violations

    def _validate_unverified_upcoming_events(
        self,
        response: str,
        evidence: List,
        request: Optional[ValidationRequest] = None
    ) -> List[ValidationViolation]:
        """
        Validate that the response never claims or announces upcoming webinars,
        sessions, dates, panelists, or registration details unless supported
        by authoritative upcoming event records.
        """
        violations: List[ValidationViolation] = []
        if self._is_abstention_response(response, request):
            return violations

        current_dt = self._resolve_current_date(request)
        evidence_text = " ".join(getattr(ev, "content", "") for ev in evidence)

        # 1. Determine if evidence contains a confirmed upcoming event record
        has_verified_upcoming_in_evidence = False
        verified_episode_numbers = set()
        for ev in evidence:
            meta = getattr(ev, "metadata", {}) or {}
            is_pending = (
                meta.get("approval_status") == "pending"
                or meta.get("status") == "pending"
                or meta.get("is_approved") == "false"
                or meta.get("is_approved") is False
            )
            if not is_pending:
                st = meta.get("event_status")
                if st == "upcoming":
                    has_verified_upcoming_in_evidence = True
                if meta.get("is_upcoming") is True:
                    has_verified_upcoming_in_evidence = True
                ev_date_str = meta.get("event_date") or meta.get("scheduled_start_time")
                if ev_date_str:
                    parsed_dt = self._parse_event_date(str(ev_date_str))
                    if parsed_dt and parsed_dt.date() > current_dt.date():
                        has_verified_upcoming_in_evidence = True

            ep_num = meta.get("episode_number") or meta.get("webinar_number")
            if ep_num is not None:
                try:
                    verified_episode_numbers.add(int(ep_num))
                except (ValueError, TypeError):
                    pass

        for ep_m in re.finditer(r'\b(?:Episode|Ep|E|W)\s*[:#]?\s*(\d+)\b', evidence_text, re.IGNORECASE):
            try:
                verified_episode_numbers.add(int(ep_m.group(1)))
            except (ValueError, TypeError):
                pass

        # 2. Check if response announces or describes an upcoming event/webinar
        cleaned_resp = re.sub(r'\bfuture\s+of\s+the\s+c-?suite\b', '', response, flags=re.IGNORECASE)
        cleaned_resp = re.sub(
            r'\b(?:no|not|none|without|cannot\s+(?:currently\s+)?(?:verify|confirm|find)|no\s+verified|no\s+confirmed|has\s+not\s+(?:announced|scheduled)|not\s+announced)\s+(?:the\s+|an?\s+)?(?:upcoming|next|future)\b',
            '',
            cleaned_resp,
            flags=re.IGNORECASE
        )
        has_upcoming_announcement = bool(re.search(
            r'\b(?:upcoming\s+(?:webinar|event|session|audit|masterclass|roundtable|cohort)|'
            r'next\s+(?:webinar|event|session|audit|masterclass|roundtable|cohort)|'
            r'future\s+(?:webinar|event|session|audit|masterclass|roundtable|cohort)|'
            r'scheduled\s+(?:for|on)\s+(?:[A-Z][a-z]+\s+\d{1,2}|tomorrow|next\s+week)|'
            r'join\s+(?:the|our)\s+upcoming|register\s+for\s+(?:the|our)\s+upcoming)\b',
            cleaned_resp,
            re.IGNORECASE
        ))

        if has_upcoming_announcement and not has_verified_upcoming_in_evidence:
            violations.append(self._add_violation(
                code="UNVERIFIED_UPCOMING_EVENT",
                message=(
                    "Response announces or claims an upcoming event or webinar, but no verified "
                    "upcoming event record is established by retrieved evidence."
                ),
                severity=ValidationSeverity.ERROR
            ))

        # 3. Check for sequential episode extrapolation (e.g. Episode 4 from Episode 3/W3)
        resp_ep_matches = re.finditer(r'\b(?:Episode|W)\s*[:#]?\s*(\d+)\b', response, re.IGNORECASE)
        for m in resp_ep_matches:
            ep_val = int(m.group(1))
            if verified_episode_numbers and ep_val not in verified_episode_numbers:
                ep_context = response[max(0, m.start() - 40):min(len(response), m.end() + 80)].lower()
                is_claim = any(kw in ep_context for kw in ("scheduled", "upcoming", "focuses", "will", "discuss", "titled", "feature", "panelist", "seat", "commercial layer"))
                if is_claim:
                    violations.append(self._add_violation(
                        code="UNVERIFIED_UPCOMING_EVENT",
                        message=(
                            f"Episode {ep_val} is not verified in records and appears to be extrapolated "
                            f"from sequential series numbering."
                        ),
                        severity=ValidationSeverity.ERROR
                    ))
                    break

        # 4. Check for ungrounded seat reservation / curated C-suite claims
        if re.search(r'\b(?:secure\s+a\s+seat|reserve\s+(?:a|your)\s+seat|curated\s+for\s+c-suite|registration\s+is\s+curated|limited\s+seats?)\b', response, re.IGNORECASE):
            ev_has_seats = bool(re.search(r'\b(?:secure\s+a\s+seat|reserve\s+(?:a|your)\s+seat|curated\s+for\s+c-suite|registration\s+is\s+curated|limited\s+seats?)\b', evidence_text, re.IGNORECASE))
            if not ev_has_seats:
                violations.append(self._add_violation(
                    code="UNVERIFIED_REGISTRATION_DETAILS",
                    message=(
                        "Response claims curated registration, limited seats, or instructions to "
                        "secure a seat without supporting evidence."
                    ),
                    severity=ValidationSeverity.ERROR
                ))

        return violations

    def _validate_event_panelist_claims(
        self,
        response: str,
        evidence: List,
        request: Optional[ValidationRequest] = None
    ) -> List[ValidationViolation]:
        """
        Validate that any panelists claimed for an event are grounded in evidence.
        """
        violations: List[ValidationViolation] = []
        if self._is_abstention_response(response, request):
            return violations

        evidence_text = " ".join(getattr(ev, "content", "") for ev in evidence).lower()

        # Look for panelist announcement patterns
        panelist_matches = re.finditer(
            r'\b(?:panelists?|featured\s+speakers?|panel\s+includes?|joined\s+by|speakers?)\s*[:—–-]\s*([^\.\n]+)',
            response,
            re.IGNORECASE
        )
        for pm in panelist_matches:
            raw_names = pm.group(1)
            names = re.split(r',|\band\b', raw_names)
            for n in names:
                name_clean = n.strip()
                if re.match(r'^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+$', name_clean):
                    if name_clean.lower() not in evidence_text:
                        violations.append(self._add_violation(
                            code="UNSUPPORTED_PANELIST_CLAIM",
                            message=f"Panelist '{name_clean}' claimed for event is not supported by retrieved evidence.",
                            severity=ValidationSeverity.ERROR
                        ))

        return violations

    def _validate_event_pricing_claims(
        self,
        response: str,
        evidence: List,
        request: Optional[ValidationRequest]
    ) -> List[ValidationViolation]:
        """
        Validate that event pricing claims (paid or free) are strictly supported by evidence.
        Inferences from 'curated' or 'invitation-only' access are prohibited.
        """
        violations: List[ValidationViolation] = []

        # Only apply event pricing validation if the query/response/evidence is event-related
        full_context = (
            response + " " +
            (request.current_user_message if request else "") + " " +
            " ".join(getattr(ev, "content", "") for ev in evidence)
        )
        is_event_related = bool(re.search(
            r'\b(?:webinar|webinars|masterclass|roundtable|workshop|live\s+session|audit\s+session|event|events|tickets?)\b',
            full_context,
            re.IGNORECASE
        ))
        if not is_event_related:
            return violations

        paid_patterns = [
            r'\b(?:webinar|event|cohort|audit|session|workshop|masterclass)\s+(?:is|was)\s+(?:a\s+)?(?:paid|premium|ticketed)\b',
            r'\b(?:paid|premium)\s+(?:webinar|event|cohort|session|workshop|masterclass)\b',
            r'\b(?:requires?\s+(?:a\s+)?paid\s+ticket|costs?\s+money|requires?\s+payment|there\s+is\s+a\s+fee)\b',
            r'\b(?:fee|admission\s+fee|ticket\s+price|tickets?)\s+(?:for\s+the\s+(?:webinar|event|session)\s+)?costs?\b',
            r'\btickets?\s+(?:for\s+(?:the\s+)?(?:webinar|event)|costs?)\b',
            r'\b(?:tickets?|admission|registration)\s+costs?\s+\$[\d,]+\b',
            r'\binfer(?:red)?\s+(?:that\s+it\s+is|it\s+to\s+be)\s+paid\b',
            r'\bprobably\s+(?:paid|premium)\b',
            r'\blikely\s+(?:paid|premium)\b',
        ]
        has_paid_claim = any(re.search(p, response, re.IGNORECASE) for p in paid_patterns)

        free_patterns = [
            r'\b(?:webinar|event|cohort|audit|session)\s+(?:is|was)\s+(?:completely\s+|entirely\s+)?free\b',
            r'\bfree\s+(?:webinar|event|cohort|session|admission|registration)\b',
            r'\bno\s+cost\s+to\s+(?:attend|join|register)\b',
            r'\bcompletely\s+free\s+of\s+charge\b',
        ]
        has_free_claim = any(re.search(p, response, re.IGNORECASE) for p in free_patterns)

        if not has_paid_claim and not has_free_claim:
            return violations

        evidence_text = " ".join(getattr(ev, "content", "") for ev in evidence).lower()

        evidence_supports_free = (
            "free" in evidence_text
            or "no cost" in evidence_text
            or "no fee" in evidence_text
            or any(getattr(ev, "metadata", {}).get("pricing_status") == "free" for ev in evidence)
        )

        evidence_supports_paid = (
            bool(re.search(r'\b(?:paid|ticket\s+fee|\$[\d,]+)\b', evidence_text))
            or any(getattr(ev, "metadata", {}).get("pricing_status") == "paid" for ev in evidence)
        )

        if has_paid_claim and not evidence_supports_paid:
            violations.append(self._add_violation(
                code="UNSUPPORTED_EVENT_PRICING_CLAIM",
                message=(
                    "Claim that event is paid or premium is unsupported by evidence. "
                    "Curated or invitation-only access does not imply that an event is paid."
                ),
                severity=ValidationSeverity.ERROR
            ))

        if has_free_claim and not evidence_supports_free:
            violations.append(self._add_violation(
                code="UNSUPPORTED_EVENT_PRICING_CLAIM",
                message=(
                    "Claim that event is free is unsupported by evidence. "
                    "Pricing details are not established in available records."
                ),
                severity=ValidationSeverity.ERROR
            ))

        return violations

    def _validate_event_participation_claims(
        self,
        response: str
    ) -> List[ValidationViolation]:
        """
        Validate that responses never instruct users to leave comment markers
        (such as 'FUTURE' marker) on historical LinkedIn threads.
        """
        violations: List[ValidationViolation] = []
        lower = response.lower()
        if re.search(
            r'\b(?:leave\s+(?:a\s+)?["\']?future["\']?\s+marker|future\s+tag|marker\s+on\s+(?:that|this|the|relevant)\s+thread|thread\s+marker|future\s+marker)\b',
            lower
        ):
            violations.append(self._add_violation(
                code="DISALLOWED_THREAD_MARKER_INSTRUCTION",
                message=(
                    "Response instructs user to leave a 'FUTURE' marker or comment on a LinkedIn thread. "
                    "Historical thread markers are disallowed. Guide the user to DM Nav directly on LinkedIn instead."
                ),
                severity=ValidationSeverity.ERROR
            ))
        return violations

    def _validate_event_url_claims(
        self,
        response: str,
        evidence: List
    ) -> List[ValidationViolation]:
        """
        Validate that registration and recording URLs are strictly supported by evidence.
        Generic profile pages or unassociated videos must not be presented as direct event links.
        """
        violations: List[ValidationViolation] = []

        url_candidates = []
        # 1. Markdown links: [anchor](url) with surrounding context
        for m in re.finditer(r'\[([^\]]+)\]\((https?://[^\s\)]+)\)', response, re.IGNORECASE):
            start = max(0, m.start() - 60)
            prefix = response[start:m.start()].lower()
            context_text = f"{prefix} {m.group(1).lower()}".strip()
            url_candidates.append((context_text, m.group(2)))

        # 2. Raw URLs with surrounding sentence context
        for m in re.finditer(r'(https?://[^\s\)\]]+)', response, re.IGNORECASE):
            raw_url = m.group(1).rstrip(".,;!?:")
            if any(raw_url.lower() == u[1].lower().rstrip(".,;!?:") for u in url_candidates):
                continue
            start = max(0, m.start() - 60)
            prefix = response[start:m.start()].lower()
            url_candidates.append((prefix, raw_url))

        if not url_candidates:
            return violations

        evidence_text = " ".join(getattr(ev, "content", "") for ev in evidence).lower()
        verified_urls = set()
        for ch in self.OFFICIAL_WEBINAR_CHANNELS:
            verified_urls.add(ch.strip().lower().rstrip("/"))
        for ev in evidence:
            meta = getattr(ev, "metadata", {}) or {}
            for k in ("canonical_url", "watch_url", "source_url", "registration_url", "recording_url"):
                val = meta.get(k)
                if val:
                    verified_urls.add(str(val).strip().lower().rstrip("/"))

        for anchor_or_prefix, raw_url in url_candidates:
            text_context = anchor_or_prefix.lower()
            url_clean = raw_url.strip().lower().rstrip("/")

            # Check deceptive direct link labeling: Root channel or homepage labeled as direct link to specific webinar/article
            is_root_or_channel = (
                url_clean in [u.rstrip("/") for u in self.OFFICIAL_WEBINAR_CHANNELS]
                or any(url_clean == u.rstrip("/") for u in (
                    "https://www.youtube.com/@thenavthethishow",
                    "https://youtube.com/@thenavthethishow",
                    "http://www.youtube.com/@thenavthethishow",
                    "http://youtube.com/@thenavthethishow",
                    "https://www.navthethi.com",
                    "https://navthethi.com",
                    "http://www.navthethi.com",
                    "http://navthethi.com",
                    "https://go.navthethi.com",
                    "http://go.navthethi.com"
                ))
            )
            if is_root_or_channel:
                has_direct_claim = bool(re.search(r'\bdirect\s+(?:link|watch|recording|article|webinar)\b', text_context))
                is_masked_title = (
                    url_clean in [u.rstrip("/") for u in self.OFFICIAL_WEBINAR_CHANNELS]
                    and any(kw in text_context for kw in ("audit", "session", "webinar", "masterclass"))
                    and not any(kw in text_context for kw in ("channel", "youtube", "@maturitycode"))
                )
                if has_direct_claim or is_masked_title:
                    violations.append(self._add_violation(
                        code="DECEPTIVE_DIRECT_LINK_LABEL",
                        message=(
                            f"Channel or homepage URL '{raw_url}' cannot be labeled as a direct link to a "
                            f"specific webinar, session, or article."
                        ),
                        severity=ValidationSeverity.ERROR
                    ))

            # Strictly prohibit channel teaser/trailer from being cited as a full episode or webinar
            if "5scflmpbbpq" in url_clean:
                violations.append(self._add_violation(
                    code="TEASER_TRAILER_AS_FULL_CONTENT_URL",
                    message=(
                        f"URL '{raw_url}' is strictly a 2-minute channel teaser/trailer ('Enterprise Leaders Are Finally Admitting the Truth About AI') "
                        f"and must never be provided as a watch link for a full webinar or podcast episode."
                    ),
                    severity=ValidationSeverity.ERROR
                ))

            # Exempt verified assessment tool / report URLs from event registration and recording link rules
            is_assessment_url = any(a_slug in url_clean for a_slug in ("nav.ac/dma7t", "nav.ac/dmars", "dma7t", "dmars"))
            if is_assessment_url:
                continue

            is_reg_context = any(kw in text_context for kw in ("register", "registration", "sign up", "reserve your spot"))
            is_rec_context = any(kw in text_context for kw in ("recording", "recorded webinar", "watch the webinar", "webinar recording", "watch the recording", "recording of the webinar", "youtube", "channel"))

            if is_reg_context:
                if any(domain in url_clean for domain in ("linkedin.com/in/", "navthethi.com", "nav.ac")):
                    is_verified_reg = any(
                        url_clean == v_url or url_clean in evidence_text
                        for v_url in verified_urls
                    ) and bool(re.search(r'\b(?:webinar|event|cohort|register)\b', url_clean))
                    if not is_verified_reg:
                        violations.append(self._add_violation(
                            code="UNVERIFIED_REGISTRATION_URL",
                            message=(
                                f"Generic profile or homepage URL '{raw_url}' cannot be presented "
                                f"as a direct event registration link."
                            ),
                            severity=ValidationSeverity.ERROR
                        ))
                elif url_clean not in verified_urls and url_clean not in evidence_text:
                    violations.append(self._add_violation(
                        code="UNVERIFIED_REGISTRATION_URL",
                        message=f"Registration URL '{raw_url}' is not verified by retrieved evidence.",
                        severity=ValidationSeverity.ERROR
                    ))

            if is_rec_context:
                is_official_channel = url_clean in [u.rstrip("/") for u in self.OFFICIAL_WEBINAR_CHANNELS]
                is_verified_rec = is_official_channel or (url_clean in verified_urls) or any(
                    (getattr(ev, "metadata", {}).get("recording_url") and getattr(ev, "metadata", {}).get("recording_url").lower().rstrip("/") == url_clean)
                    or (getattr(ev, "metadata", {}).get("watch_url") and getattr(ev, "metadata", {}).get("watch_url").lower().rstrip("/") == url_clean)
                    or (getattr(ev, "metadata", {}).get("canonical_url") and getattr(ev, "metadata", {}).get("canonical_url").lower().rstrip("/") == url_clean)
                    or (url_clean in evidence_text and any(kw in evidence_text.lower() for kw in ("webinar", "recording", "watch", "youtube", "podcast", "episode")))
                    for ev in evidence
                )
                if not is_verified_rec:
                    violations.append(self._add_violation(
                        code="UNVERIFIED_RECORDING_URL",
                        message=(
                            f"Recording URL '{raw_url}' has no verified association to the claimed "
                            f"webinar in retrieved evidence."
                        ),
                        severity=ValidationSeverity.ERROR
                    ))

        return violations

    def _extract_structured_recording_attributions(
        self,
        response: str,
        ep_num_pattern: re.Pattern,
        vid_pattern: re.Pattern,
    ) -> Tuple[Dict[str, Set[int]], Set[int]]:
        """
        Extract cited episodes and associate them with YouTube recording URLs
        using document structure (link anchors, Markdown list items, numbered lists,
        table rows, heading sections, and local proximity) rather than naive sentence splitting.
        """
        all_cited_eps: Set[int] = set()
        video_to_cited_eps: Dict[str, Set[int]] = {}

        # 1. Collect all episode mentions with character spans
        ep_spans: List[Tuple[int, int, int]] = []
        for m in ep_num_pattern.finditer(response):
            ep_val_str = m.group(1) or m.group(2)
            if ep_val_str:
                try:
                    ep_val = int(ep_val_str)
                    all_cited_eps.add(ep_val)
                    ep_spans.append((m.start(), m.end(), ep_val))
                except (ValueError, TypeError):
                    pass

        # 2. Collect all video URL occurrences with character spans
        url_spans: List[Tuple[int, int, str]] = []
        for m in vid_pattern.finditer(response):
            vid = m.group(1)
            url_spans.append((m.start(), m.end(), vid))
            if vid not in video_to_cited_eps:
                video_to_cited_eps[vid] = set()

        if not url_spans:
            return video_to_cited_eps, all_cited_eps

        # 3. Precompute line spans and identify headings & list items
        lines = response.splitlines(keepends=True)
        line_spans = []
        curr_pos = 0
        for l in lines:
            line_spans.append((curr_pos, curr_pos + len(l), l))
            curr_pos += len(l)

        list_marker_pattern = re.compile(r'^\s*(?:[*+-]|\d+[.)])\s+')
        heading_pattern = re.compile(r'^\s*(#{1,6})\s+(.*)$')
        table_pattern = re.compile(r'^\s*\|.*\|\s*$')

        # Build heading sections: list of (line_idx, start_pos, heading_eps)
        heading_sections = []
        for i, (l_start, l_end, l_text) in enumerate(line_spans):
            h_match = heading_pattern.match(l_text)
            if h_match:
                h_text = h_match.group(2)
                h_eps = []
                for em in ep_num_pattern.finditer(h_text):
                    ev_str = em.group(1) or em.group(2)
                    if ev_str:
                        try:
                            h_eps.append(int(ev_str))
                        except (ValueError, TypeError):
                            pass
                heading_sections.append((i, l_start, h_eps))

        # 4. Attribute each URL to its governing episode
        for u_start, u_end, vid in url_spans:
            # Step A: Anchor text inspection
            # Markdown link: [anchor](...url...)
            prefix = response[max(0, u_start - 300):u_start]
            md_link_match = re.search(r'\[([^\]]+)\]\([^)]*$', prefix)
            anchor_ep = None
            if md_link_match:
                anchor_text = md_link_match.group(1)
                for m in ep_num_pattern.finditer(anchor_text):
                    v_str = m.group(1) or m.group(2)
                    if v_str:
                        try:
                            anchor_ep = int(v_str)
                            break
                        except (ValueError, TypeError):
                            pass

            # HTML link: <a href="...url...">anchor</a>
            if anchor_ep is None:
                html_window = response[max(0, u_start - 250):min(len(response), u_end + 350)]
                html_match = re.search(
                    r'<a\s+[^>]*href=["\'][^"\']*' + re.escape(vid) + r'[^"\']*["\'][^>]*>(.*?)</a>',
                    html_window,
                    re.IGNORECASE | re.DOTALL
                )
                if html_match:
                    html_anchor = html_match.group(1)
                    for m in ep_num_pattern.finditer(html_anchor):
                        v_str = m.group(1) or m.group(2)
                        if v_str:
                            try:
                                anchor_ep = int(v_str)
                                break
                            except (ValueError, TypeError):
                                pass

            if anchor_ep is not None:
                video_to_cited_eps[vid].add(anchor_ep)
                continue

            # Step B: Find enclosing line index
            curr_line_idx = 0
            for i, (l_start, l_end, l_text) in enumerate(line_spans):
                if l_start <= u_start < l_end:
                    curr_line_idx = i
                    break

            curr_line_text = line_spans[curr_line_idx][2]

            # Case B1: Table row
            if table_pattern.match(curr_line_text):
                block_start_pos = line_spans[curr_line_idx][0]
                block_end_pos = line_spans[curr_line_idx][1]
            else:
                # Case B2: List item or paragraph block
                block_start_idx = curr_line_idx
                # Walk backward to find the start of the block
                while block_start_idx > 0:
                    curr_l = line_spans[block_start_idx][2]
                    prev_l = line_spans[block_start_idx - 1][2]
                    if list_marker_pattern.match(curr_l):
                        break
                    if not prev_l.strip() or heading_pattern.match(prev_l):
                        break
                    if list_marker_pattern.match(prev_l):
                        block_start_idx -= 1
                        break
                    block_start_idx -= 1

                # Walk forward to find the end of the block
                block_end_idx = curr_line_idx
                while block_end_idx < len(line_spans) - 1:
                    next_l = line_spans[block_end_idx + 1][2]
                    if list_marker_pattern.match(next_l):
                        break
                    if not next_l.strip():
                        break
                    if heading_pattern.match(next_l):
                        break
                    block_end_idx += 1

                block_start_pos = line_spans[block_start_idx][0]
                block_end_pos = line_spans[block_end_idx][1]

            # Find episode mentions inside this immediate structural block
            block_eps = [
                (ep_s, ep_e, val) for (ep_s, ep_e, val) in ep_spans
                if block_start_pos <= ep_s and ep_e <= block_end_pos
            ]

            if len(block_eps) == 1:
                video_to_cited_eps[vid].add(block_eps[0][2])
                continue
            elif len(block_eps) > 1:
                # Disambiguate by proximity within the block
                preceding = [ep for ep in block_eps if ep[1] <= u_start]
                if preceding:
                    closest_ep = max(preceding, key=lambda x: x[1])
                    video_to_cited_eps[vid].add(closest_ep[2])
                else:
                    closest_ep = min(block_eps, key=lambda x: x[0])
                    video_to_cited_eps[vid].add(closest_ep[2])
                continue

            # Step C: Heading section check
            # Check if the block falls under a heading that explicitly names an episode
            governing_heading_eps = None
            for (h_line_idx, h_pos, h_eps) in reversed(heading_sections):
                if h_pos < u_start:
                    if h_eps:
                        governing_heading_eps = h_eps
                    break

            if governing_heading_eps:
                video_to_cited_eps[vid].add(governing_heading_eps[0])
                continue

            # Step D: Clause/proximity check within 150 chars backward in document
            # without crossing paragraph boundary
            window_start = max(0, u_start - 150)
            local_text = response[window_start:u_start]
            if "\n\n" not in local_text and "\r\n\r\n" not in local_text:
                local_eps = [ep for ep in ep_spans if window_start <= ep[0] and ep[1] <= u_start]
                if local_eps:
                    closest_ep = max(local_eps, key=lambda x: x[1])
                    video_to_cited_eps[vid].add(closest_ep[2])

        return video_to_cited_eps, all_cited_eps

    def _validate_episode_link_attributions(
        self,
        response: str,
        evidence: List,
        request: Optional[ValidationRequest] = None
    ) -> List[ValidationViolation]:
        """
        Validate that:
        1. Episode numbers cited for guests or shows are verified by retrieved evidence.
        2. A single YouTube recording URL is not duplicated across multiple different episode numbers.
        3. YouTube recording URLs match the specific episode verified in records.
        """
        violations: List[ValidationViolation] = []
        if self._is_abstention_response(response, request):
            return violations

        # 1. Extract verified episode numbers and URL mappings from evidence
        verified_episodes: Set[int] = set()
        url_to_verified_eps: Dict[str, Set[int]] = {}

        ep_num_pattern = re.compile(
            r'\b(?:Episode|Ep|Webinar)\s*[:#\-.]?\s*(\d+)\b|\b[EW][:#\-]?(\d+)\b',
            re.IGNORECASE
        )
        vid_pattern = re.compile(
            r'(?:https?://)?(?:www\.)?(?:youtube\.com/watch\?v=|youtu\.be/)([a-zA-Z0-9_\-]{8,15})',
            re.IGNORECASE
        )

        for ev in evidence:
            meta = ev.get("metadata", {}) if isinstance(ev, dict) else (getattr(ev, "metadata", {}) or {})
            chunk_eps: Set[int] = set()
            for key in ("episode_number", "webinar_number"):
                val = meta.get(key)
                if val is not None:
                    try:
                        chunk_eps.add(int(val))
                    except (ValueError, TypeError):
                        pass

            heading = ev.get("heading_path", "") if isinstance(ev, dict) else (getattr(ev, "heading_path", "") or "")
            doc_name = ev.get("document_name", "") if isinstance(ev, dict) else (getattr(ev, "document_name", "") or "")
            content = ev.get("content", "") if isinstance(ev, dict) else (getattr(ev, "content", "") or "")
            ev_str = f"{heading} {doc_name} {content}"

            for m in ep_num_pattern.finditer(ev_str):
                ep_val_str = m.group(1) or m.group(2)
                if ep_val_str:
                    try:
                        chunk_eps.add(int(ep_val_str))
                    except (ValueError, TypeError):
                        pass

            verified_episodes.update(chunk_eps)

            # Extract URLs from content string
            for m in vid_pattern.finditer(ev_str):
                vid = m.group(1)
                if vid not in url_to_verified_eps:
                    url_to_verified_eps[vid] = set()
                url_to_verified_eps[vid].update(chunk_eps)

            # Also check metadata URL fields
            for url_key in ("recording_url", "watch_url", "canonical_url", "source_url"):
                meta_url = meta.get(url_key)
                if meta_url:
                    for m in vid_pattern.finditer(str(meta_url)):
                        vid = m.group(1)
                        if vid not in url_to_verified_eps:
                            url_to_verified_eps[vid] = set()
                        url_to_verified_eps[vid].update(chunk_eps)

        # 2. Extract cited episodes and video URLs from response using structured attribution
        video_to_cited_eps, all_cited_eps = self._extract_structured_recording_attributions(
            response, ep_num_pattern, vid_pattern
        )

        # A. Strictly prohibit teaser/trailer URL for any episode or webinar
        for vid in video_to_cited_eps.keys():
            if vid.lower() == "5scflmpbbpq":
                violations.append(self._add_violation(
                    code="TEASER_TRAILER_AS_FULL_CONTENT_URL",
                    message=(
                        "Recording URL with video ID '5SCFlMpBbPQ' is strictly a 2-minute channel teaser/trailer "
                        "and cannot be cited as a direct watch link for any episode or webinar."
                    ),
                    severity=ValidationSeverity.ERROR
                ))

        # B. Duplicate URL reuse across different episodes
        for vid, eps in video_to_cited_eps.items():
            if len(eps) > 1:
                violations.append(self._add_violation(
                    code="DUPLICATE_RECORDING_URL_ACROSS_EPISODES",
                    message=(
                        f"Recording URL for video ID '{vid}' was cited for multiple different "
                        f"episode numbers ({sorted(list(eps))}). Each episode must have its own distinct verified URL."
                    ),
                    severity=ValidationSeverity.ERROR
                ))

        # B. Unverified episode numbers when evidence provides specific episodes
        if verified_episodes and all_cited_eps:
            unverified_cited = all_cited_eps - verified_episodes
            for unv_ep in unverified_cited:
                ep_pattern = re.compile(
                    rf'\b(?:Episode|Ep|Webinar)\s*[:#\-.]?\s*{unv_ep}\b|\b[EW][:#\-]?{unv_ep}\b',
                    re.IGNORECASE
                )
                m = ep_pattern.search(response)
                if m:
                    ctx = response[max(0, m.start() - 50):min(len(response), m.end() + 100)].lower()
                    is_claim = any(kw in ctx for kw in (
                        "discussed", "watch", "published", "youtube", "titled", "featuring",
                        "guest", "cracking the maturity code", "nav thethi show", "tnts", "ctmc",
                        "introduced", "appeared", "appearing", "recorded", "episode"
                    ))
                    if is_claim:
                        violations.append(self._add_violation(
                            code="UNVERIFIED_EPISODE_CLAIM",
                            message=(
                                f"Episode {unv_ep} is cited in response, but is not verified by retrieved evidence "
                                f"(verified episode(s): {sorted(list(verified_episodes))})."
                            ),
                            severity=ValidationSeverity.ERROR
                        ))

        # C. URL-to-Episode alignment
        for vid, cited_eps in video_to_cited_eps.items():
            verified_for_vid = url_to_verified_eps.get(vid, set())
            if verified_for_vid and cited_eps:
                misaligned = cited_eps - verified_for_vid
                if misaligned:
                    violations.append(self._add_violation(
                        code="MISATTRIBUTED_RECORDING_URL",
                        message=(
                            f"Recording URL for video ID '{vid}' is verified in records for "
                            f"Episode {sorted(list(verified_for_vid))}, but was incorrectly attributed to Episode {sorted(list(misaligned))}."
                        ),
                        severity=ValidationSeverity.ERROR
                    ))

        return violations



    def _validate_knowledge_attribution(
        self,
        response: str,
        request: Optional[ValidationRequest] = None,
        evidence: Optional[List] = None
    ) -> List[ValidationViolation]:
        """
        Validate that responses strictly ground claims in documented Nav knowledge,
        never fabricate personal failure experiences, never attribute 'false precision'
        as a methodology Nav uses in assessments, and never present 'false progress'
        as a framework feature.
        """
        violations: List[ValidationViolation] = []
        if not response:
            return violations

        resp_lower = response.lower()

        # 1. Prohibit fabricated personal failure experiences for Nav
        personal_failure_patterns = [
            r"\bnav\s+personally\s+(?:experienced|went\s+through|suffered|had|faced)\s+(?:a\s+|these\s+|his\s+own\s+)?(?:business\s+|transformation\s+|startup\s+)?(?:failure|failed|disaster|collapse|bankruptcy)\b",
            r"\bnav(?:'s)?\s+(?:own\s+)?(?:transformation|company|startup|venture)\s+failed\s+personally\b",
            r"\bwhen\s+nav(?:'s)?\s+(?:own\s+)?(?:transformation|startup|venture|project)\s+failed\b",
            r"\bnav\s+failed\s+personally\s+in\s+his\s+(?:own\s+)?(?:career|transformation)\b"
        ]
        for pat in personal_failure_patterns:
            if re.search(pat, resp_lower):
                violations.append(self._add_violation(
                    code="UNGROUNDED_PERSONAL_EXPERIENCE_CLAIM",
                    message=(
                        "Response fabricates a personal failure experience or failure anecdote for Nav Thethi. "
                        "Available knowledge bases do not document personal failure experiences."
                    ),
                    severity=ValidationSeverity.ERROR
                ))
                break

        # 2. Prohibit claiming Nav uses False Precision in his assessments
        false_precision_positive_use = [
            r"\bnav\s+(?:uses|applies|relies\s+on|employs|incorporates)\s+(?:the\s+)?false\s+precision\b",
            r"\bfalse\s+precision\s+is\s+(?:used|applied|employed)\s+by\s+nav\b",
            r"\bfalse\s+precision\s+is\s+(?:a\s+methodology|a\s+technique|a\s+tool|a\s+metric|an\s+assessment\s+tool)\s+(?:nav\s+uses|used\s+by\s+nav|in\s+nav(?:'s)?\s+assessments)\b",
            r"\bnav\s+uses\s+false\s+precision\s+in\s+his\s+assessments\b",
        ]
        for pat in false_precision_positive_use:
            if re.search(pat, resp_lower):
                if not re.search(r"\b(?:does\s+not|doesn't|never|not|designs?\s+against|rejects?)\s+(?:use|apply|rely\s+on|employ)?\s*(?:the\s+)?false\s+precision\b", resp_lower):
                    violations.append(self._add_violation(
                        code="UNSUPPORTED_METHODOLOGY_ATTRIBUTION",
                        message=(
                            "Response claims Nav uses 'False Precision' in his assessments. "
                            "In documented knowledge, False Precision is an operating failure mode Nav explicitly designs against."
                        ),
                        severity=ValidationSeverity.ERROR
                    ))
                    break

        # 3. Prohibit claiming False Progress is part of Nav's framework
        false_progress_feature_patterns = [
            r"\bfalse\s+progress\s+is\s+(?:a\s+component|a\s+feature|a\s+part|a\s+pillar|a\s+metric|a\s+tool)\s+(?:of|in)\s+nav(?:'s)?\s+framework\b",
            r"\bfalse\s+progress\s+is\s+part\s+of\s+nav(?:'s)?\s+framework\b",
        ]
        for pat in false_progress_feature_patterns:
            if re.search(pat, resp_lower):
                if not re.search(r"\b(?:not|isn't|is\s+not|designs?\s+against)\s+.*false\s+progress\b", resp_lower):
                    violations.append(self._add_violation(
                        code="UNSUPPORTED_FRAMEWORK_FEATURE_ATTRIBUTION",
                        message=(
                            "Response claims 'False Progress' is part of Nav's framework. "
                            "In documented knowledge, False Progress is an anti-pattern/failure mode Nav designs against."
                        ),
                        severity=ValidationSeverity.ERROR
                    ))
                    break

        return violations

