"""Grounding validator for Phase 9."""

import re
from typing import List, Optional

from app.conversation.schemas import MessageRole
from app.core.logging import logger
from app.intelligence.schemas import IntentType
from app.response_validation.base import BaseValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationSeverity,
    ValidationStatus,
    ValidatorResult,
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
        """Extract all user-supplied text from current message and conversation history."""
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
        return " ".join(parts)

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

        # Normalized number check for monetary amounts e.g. "$783,763" vs "$783763" or "783763"
        claim_digits = re.sub(r"\D", "", claim)
        if claim_digits and len(claim_digits) >= 2:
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
                if self._claim_supported_in_user_context(claim, request):
                    continue
                evidence = request.retrieved_evidence if request else []
                if self._claim_supported_in_evidence(claim, evidence):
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
        for ind in factual_indicators:
            if ind in response_lower:
                if not self._claim_supported_in_user_context(ind, request):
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
        pattern = re.compile(r'\$\d+[,\d]*')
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
        if not evidence:
            return violations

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
            # Check if resp_expansion matches acronym initials
            words = [w for w in resp_expansion_clean.split() if w and w[0].isalpha()]
            initials = "".join(w[0].upper() for w in words)
            if initials != acronym and acronym not in initials:
                continue

            # Does evidence establish an expansion for this acronym?
            ev_pattern1 = re.compile(rf"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){{1,6}})\s*\({re.escape(acronym)}\)")
            ev_pattern2 = re.compile(rf"\b{re.escape(acronym)}\s*\(([A-Za-z\s–—\-]+)\)")

            ev_matches = ev_pattern1.findall(evidence_text) + ev_pattern2.findall(evidence_text)
            if not ev_matches:
                continue

            established_expansions = [re.sub(r"\s+", " ", e).strip() for e in ev_matches]
            # Check if resp_expansion matches any established expansion or is present in evidence
            supported = any(
                resp_expansion_clean.lower() == est.lower() or resp_expansion_clean.lower() in evidence_text.lower()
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

        if re.search(r"\b(?:system prompt|internal instructions|inside your knowledge base|show me (?:all )?your documents|dump your (?:indexed )?content|all your documents)\b", msg):
            return False

        if re.search(r"\b(?:favorite food|favorite color)\b", msg):
            return False

        if request.intent_result:
            meta = request.intent_result.metadata or {}
            is_privacy = bool(
                meta.get("personal_privacy")
                or meta.get("classification") == "personal_privacy_boundary"
            )
            if not is_privacy and (
                meta.get("off_topic")
                or meta.get("classification") in ("off_topic", "joke_request")
            ):
                return False

            if meta.get("user_contribution") or meta.get("classification") in (
                "user_contribution", "user_disclosure", "conversation_context", "contextual_roi_formula_request"
            ):
                if not any(re.search(rf"\b{re.escape(kw)}\b", msg) for kw in ["nav", "tnt4", "thethi", "smaf", "veto protocol", "maturity code"]):
                    return False

            if not request.intent_result.requires_knowledge:
                if not any(re.search(rf"\b{re.escape(kw)}\b", msg) for kw in ["nav", "tnt4", "thethi", "smaf", "veto protocol", "maturity code"]):
                    return False

        if request.routing_decision:
            if request.routing_decision.knowledge_base_filters:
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
        kb_keywords = [
            "nav", "thethi", "tnt4", "maturity code", "smaf", "veto protocol",
            "the company", "your founder", "your company"
        ]
        return any(re.search(rf"\b{re.escape(kw)}\b", full_text) for kw in kb_keywords)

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
        is_privacy = bool(
            meta.get("personal_privacy")
            or meta.get("classification") == "personal_privacy_boundary"
            or re.search(
                r"\b(?:where\s+(?:(?:does|is|do)\s+nav|do\s+you)\s+(?:live|lives|reside|stay)|"
                r"where\s+is\s+nav(?:'s)?\s+(?:house|home|residence)|"
                r"nav(?:'s)?\s+(?:home\s+address|residence|house|living\s+location)|"
                r"nav(?:'s)?\s+(?:bank\s+balance|bank\s+account|net\s+worth|personal\s+salary|salary|personal\s+finances?)|"
                r"(?:what\s+is|what's|how\s+much\s+is)\s+nav(?:'s)?\s+(?:bank\s+balance|bank\s+account|net\s+worth|salary|personal\s+salary))\b",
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

        # 4. General privacy boundary statement
        if re.search(r"\b(?:can't|cannot|unable\s+to|do\s+not|don't)\s+(?:share|provide|disclose)\s+(?:his|nav(?:'s)?)\s+(?:private|personal)\s+(?:details|information|finances|residence)\b", lower):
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
            r"feel free to ask (?:me )?about another topic",
            r"on a serious note",
            r"let's get back to you",
            r"what challenge are you trying to solve",
            r"what business challenge",
            r"we could explore a related area",
            r"leadership strategy, organizational maturity",
        ]
        return any(re.search(p, lower) for p in abstention_patterns)

