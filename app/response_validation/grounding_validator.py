"""Grounding validator for Phase 9."""

import re
from typing import List

from app.response_validation.base import BaseValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidatorResult,
    ValidationStatus,
    ValidationSeverity
)
from app.core.logging import logger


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

        # Assessment state provided via external_state counts as authoritative
        # structured evidence; do NOT fire NO_EVIDENCE_FOR_CLAIMS for those responses.
        has_assessment_state = (
            request.external_state is not None
            and request.external_state.assessment is not None
            and request.external_state.assessment.status.value != "not_requested"
        )

        # If no pgvector evidence AND no assessment state, check for unsupported claims
        if not evidence and not has_assessment_state:
            has_specific_claims = self._detect_specific_claims(response)
            if has_specific_claims:
                warnings.append(self._add_violation(
                    code="NO_EVIDENCE_FOR_CLAIMS",
                    message="Response contains specific factual claims but no evidence was retrieved",
                    severity=ValidationSeverity.WARNING
                ))
            # No evidence is acceptable for conversational responses
            return self._create_result(
                status=ValidationStatus.WARNING if warnings else ValidationStatus.PASS,
                violations=violations,
                warnings=warnings,
                metadata={"evidence_count": 0, "has_assessment_state": False}
            )

        # When only assessment state is present (no pgvector hits), skip monetary/
        # percentage pattern checks — the data comes directly from the API.
        if not evidence and has_assessment_state:
            return self._create_result(
                status=ValidationStatus.PASS,
                violations=violations,
                warnings=warnings,
                metadata={"evidence_count": 0, "has_assessment_state": True}
            )

        # Check for unsupported monetary claims
        monetary_claims = self._extract_monetary_claims(response)
        for claim in monetary_claims:
            if not self._claim_supported_in_evidence(claim, evidence):
                violations.append(self._add_violation(
                    code="UNSUPPORTED_MONETARY_CLAIM",
                    message=f"Monetary claim '{claim}' appears unsupported by retrieved evidence",
                    severity=ValidationSeverity.ERROR
                ))

        # Check for unsupported percentage claims
        percentage_claims = self._extract_percentage_claims(response)
        for claim in percentage_claims:
            if not self._claim_supported_in_evidence(claim, evidence):
                violations.append(self._add_violation(
                    code="UNSUPPORTED_PERCENTAGE_CLAIM",
                    message=f"Percentage claim '{claim}' appears unsupported by retrieved evidence",
                    severity=ValidationSeverity.ERROR
                ))

        # Check for unsupported URLs
        urls = self._extract_urls(response)
        for url in urls:
            if not self._url_supported(url, evidence, request.external_state):
                violations.append(self._add_violation(
                    code="UNSUPPORTED_URL",
                    message=f"URL '{url}' appears unsupported by retrieved evidence or external state",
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
                "monetary_claims_detected": len(monetary_claims),
                "percentage_claims_detected": len(percentage_claims)
            }
        )

    def _detect_specific_claims(self, response: str) -> bool:
        """
        Detect if response contains specific factual claims.

        Args:
            response: The generated response.

        Returns:
            True if specific claims detected.
        """
        response_lower = response.lower()
        for indicator in self.SPECIFIC_CLAIM_INDICATORS:
            if indicator in response_lower:
                return True
        return False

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

    def _extract_urls(self, response: str) -> List[str]:
        """Extract URLs from response."""
        pattern = re.compile(r'https?://(?:www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&//=]*)')
        return pattern.findall(response)

    def _url_supported(self, url: str, evidence: List, external_state) -> bool:
        """Check if URL is supported by evidence or external state."""
        url_lower = url.lower()
        
        # Check external state
        if external_state and external_state.assessment:
            if external_state.assessment.pdf_link and url_lower in external_state.assessment.pdf_link.lower():
                return True
                
        # Check evidence
        for ev in evidence:
            if url_lower in ev.content.lower():
                return True
                
        return False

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
        for ev in evidence:
            content_lower = ev.content.lower()
            # Simple substring check for now
            if claim_lower in content_lower:
                return True
        return False
