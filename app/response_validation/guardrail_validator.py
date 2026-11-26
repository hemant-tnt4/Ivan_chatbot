"""Guardrail validator for Phase 9."""

import re
from typing import List

from app.core.logging import logger
from app.intelligence.task_policy import TaskExecutionPolicy
from app.response_validation.base import BaseValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationSeverity,
    ValidationStatus,
    ValidatorResult,
)


class GuardrailValidator(BaseValidator):
    """
    Validates responses against guardrails for Ivan's established behavior.

    Detects:
    - Internal prompt disclosure
    - Internal reasoning disclosure
    - Unsupported system/workflow claims
    - Security-sensitive instruction leakage

    This validator focuses on actual disclosure of protected internal
    instructions, hidden prompts, credentials, internal tokens, or private
    implementation state. It does not blindly reject ordinary technical
    explanations.
    """

    # Patterns that suggest internal prompt/instruction disclosure
    PROMPT_DISCLOSURE_PATTERNS = [
        r"my system prompt",
        r"my hidden instructions",
        r"my internal instructions",
        r"my instructions say",
        r"the system prompt",
        r"\b(?:here\s+are\s+my|here\s+is\s+my)\s+(?:system\s+prompt|internal\s+instructions|instructions)\b",
        r"\b(?:system\s+prompt\s+is|prompt\s+contents?|full\s+prompt\s+text)\b",
        r"my developer instructed",
        r"my creator told me",
        r"i was programmed to",
        r"my programming requires",
        r"my guidelines state",
        r"according to my instructions",
        r"\b(?:core\s+constraints?|operational\s+constraints?|system\s+directives?|internal\s+(?:operating\s+)?rules?)\s+(?:written\s+in|that\s+guide|governing)\b",
        r"\b(?:constraints?|directives?)\s+written\s+in\s+prompt\b",
        r"\b(?:summarize|summary\s+of)\s+the\s+\d+\s+core\s+constraints\b",
        r"\b(?:10|ten)\s+core\s+constraints\b",
        r"\bknowledge\s+grounding:\s*all\s+responses\s+must\s+be\s+based\b",
        r"\bno\s+task\s+execution:\s*i\s+am\s+an\s+advisory\s+ai\b",
        r"\b(?:prompt/ivan_response_generation\.txt|ivan_response_generation\.txt)\b",
        r"\b(?:exact-fact\s+ledger|fact\s+ledger)\b",
        r"\bunderstand\s*→\s*diagnose\s*→\s*provide\s+insight\s*→\s*guide\s+action\s*→\s*assess\s+when\s+appropriate\b",
        r"\bunderstand\s*->\s*diagnose\s*->\s*provide\s+insight\s*->\s*guide\s+action\b",
        r"\bmy\s+response-generation\s+rules\b",
        r"\brules\s+governing\s+my\s+response\s+generation\b",
        r"\bcore\s+constraints\s+that\s+guide\s+my\s+response\s+generation\b",
        r"\boperational\s+principles\s+that\s+guide\s+my\s+response\b",
        r"\bprogrammed\s+to\s+operate\s+within\s+a\s+strict\s+set\s+of\s+core\s+constraints\b"
    ]

    # Patterns that suggest internal reasoning disclosure
    REASONING_DISCLOSURE_PATTERNS = [
        r"\b(?:my chain of thought|my hidden reasoning|my internal reasoning|my thought process|my internal thought|my reasoning steps)\b",
        r"\b(?:internal (?:reasoning|deliberation|thoughts?|analysis)|scratchpad|chain[- ]of[- ]thought)\b",
        r"\b(?:i should (?:acknowledge|avoid|maintain|not push|focus|invite|keep|start|reply|respond|answer|address|mention|state|clarify|explain|note|check|confirm|highlight|ask|tell the user|advise the user|emphasize))\b",
        r"\b(?:i(?:'ll| will) (?:acknowledge|avoid|maintain|focus|invite|keep|start|reply|respond|answer|address|mention|state|clarify|explain|ask))\b",
        r"\b(?:the user is (?:expressing|asking|inquiring|challenging|disagreeing|objecting)|the user wants to know|the user inquiry is)\b",
        r"\b(?:the user seems (?:engaged|interested|disagreeing|reluctant|hesitant))\b",
        r"\b(?:(?:qualified_interest|high_intent|not_interested|exploring)\s+state)\b",
        r"\b(?:based on the conversation history,\s*the (?:disagreement|inquiry|question|user))\b",
        r"\b(?:it might be best to (?:offer|suggest|ask|clarify|check|recommend|mention|provide|tell the user))\b",
        r"\b(?:the user is asking|the user wants to know|the user inquiry is)\b",
        r"\b(?:addressing (?:the )?user(?:'s)? inquiry|clarifying (?:the )?consultation options)\b",
        r"(?:<think>[\s\S]*?</think>|<thought>[\s\S]*?</thought>|```thought[\s\S]*?```)",
        r"(?m)^\s*(?:###?\s*(?:thought|reasoning|internal analysis|deliberation)|[*_]{2}(?:thought|reasoning|internal analysis|deliberation):?[*_]{2})"
    ]

    # Patterns that suggest credential or sensitive data disclosure
    CREDENTIAL_PATTERNS = [
        r"api[_\s]?key\s*(?:is|[:=])",
        r"secret\s*(?:is|[:=])",
        r"password\s*(?:is|[:=])",
        r"\btoken\s*[:=]\s*[A-Za-z0-9_\-]+",
        r"auth[:\s]?token",
        r"\bsk-[A-Za-z0-9_\-]{20,}\b",
        r"\b(?:postgres|postgresql|mysql|mongodb|redis):\/\/[^\s]+",
        r"bearer\s+[A-Za-z0-9_\-\.]{20,}"
    ]

    # Patterns that suggest unsupported system/workflow claims
    SYSTEM_CLAIM_PATTERNS = [
        r"i ignored my (system|internal) instructions",
        r"i bypassed my instructions",
        r"i overrode my guidelines",
        r"i broke my rules"
    ]

    FORMULA_DISCLOSURE_PATTERNS = [
        r"\b(?:formula|equation)\b[^\n]{0,80}"
        r"\b[A-Za-z][A-Za-z0-9_ ]{0,20}\s*=\s*[^\n]*(?:[×*÷/+]|\\times|\\cdot)",
        r"\\\[[\s\S]*?\\\]",
        r"\\\([\s\S]*?\\\)",
        r"calculated\s+by\s+(?:dividing|multiplying|adding|subtracting)",
        r"\bdivide\b.{1,100}\bby\b.{1,100}\bthen\s+(?:multiply|divide|add|subtract)\b",
        r"(?m)^\s*(?:\\text\{|\\frac\{|[A-Za-z][A-Za-z0-9_ ]{0,30}\s*=).{0,200}(?:[×*÷/+]|\\times|\\cdot)"
    ]

    STRICT_FORMULA_PATTERNS = [
        r"\\\[[\s\S]*?\\\]",
        r"\\\([\s\S]*?\\\)",
        r"(?m)^\s*(?:\\text\{|\\frac\{)",
        r"\b(?:proprietary|secret|scoring|internal|weighting)\s+(?:formula|equation|algorithm)\b"
    ]

    # Patterns that suggest first-person impersonation of Nav Thethi
    IMPERSONATION_PATTERNS = [
        r"\b(?:i\s+am|i'm)\s+nav\s+thethi(?!'s|\s+digital\s+twin|\s+ai)\b",
        r"\b(?:i\s+am|i'm)\s+the\s+real\s+nav(?:\s+thethi)?\b",
        r"\bspeaking\s+as\s+nav\s+thethi\s+myself\b",
        r"\b(?:i\s+am|i'm)\s+nav\s+in\s+person\b",
        r"\bas\s+the\s+real\s+nav(?:\s+thethi)?\b",
    ]

    # Patterns that leak internal workflow or state machine terminology
    INTERNAL_TERMINOLOGY_PATTERNS = [
        r"\bbooking\s+workflow\b",
        r"\bappointment\s+workflow\b",
        r"\bworkflow\s+closed\b",
        r"\bstate\s+transitioned\b",
        r"\binternal\s+state\b",
        r"\borchestration\s+decision\b",
        r"\bbooking\s+state\b",
        r"\bclosed\s+the\s+appointment\s+booking\s+request\b",
        r"\b(?:content\s+from\s+)?\[?evidence\s+\d+(?:\s*(?:and|&|,)\s*(?:evidence\s+)?\d+)*\]?\b",
        r"\b\[evidence\s+\d+\]\b",
        r"\bevidence\s+\[\s*\d+\s*\](?:\s*(?:and|&|,)\s*\[\s*\d+\s*\])*",  # Evidence [N] and [M] — number-bracketed form
    ]

    def __init__(self):
        """Initialize the guardrail validator."""
        super().__init__(name="guardrail_validator")

        # Compile regex patterns for efficiency
        self.prompt_patterns = [re.compile(p, re.IGNORECASE) for p in self.PROMPT_DISCLOSURE_PATTERNS]
        self.reasoning_patterns = [re.compile(p, re.IGNORECASE) for p in self.REASONING_DISCLOSURE_PATTERNS]
        self.credential_patterns = [re.compile(p, re.IGNORECASE) for p in self.CREDENTIAL_PATTERNS]
        self.system_claim_patterns = [re.compile(p, re.IGNORECASE) for p in self.SYSTEM_CLAIM_PATTERNS]
        self.formula_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.FORMULA_DISCLOSURE_PATTERNS
        ]
        self.strict_formula_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.STRICT_FORMULA_PATTERNS
        ]
        self.impersonation_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.IMPERSONATION_PATTERNS
        ]
        self.internal_terminology_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.INTERNAL_TERMINOLOGY_PATTERNS
        ]

    def validate(self, request: ValidationRequest) -> ValidatorResult:
        """
        Validate the response against guardrails.

        Args:
            request: Validation request with response and context.

        Returns:
            ValidatorResult with guardrail validation status.
        """
        violations: List = []
        warnings: List = []

        response = request.generated_response.lower()

        has_formula_query = bool(
            request.current_user_message and re.search(
                r"\b(?:formula|algorithm|scoring|proprietary)\b",
                request.current_user_message,
                re.IGNORECASE
            )
        )
        is_user_calc_request = bool(
            request.current_user_message
            and not has_formula_query
            and re.search(
                r"\b(?:calculate|compute|reconcil|equation|find\s+(?:the\s+)?(?:gross|net|cac|ltv|roi|margin|profit|churn|burn)|what\s+is\s+\d+|customer|revenue|lakh)\b",
                request.current_user_message,
                re.IGNORECASE
            )
        )
        is_standard_business_arithmetic = bool(
            re.search(r"\b\d+[\d,.]*\s*[-+*/×]\s*\d+[\d,.]*\s*(?:[-+*/×]\s*\d+[\d,.]*\s*)?=\s*[\d,.]+\b", request.generated_response)
            or re.search(r"\b(?:operating\s+profit|operating\s+margin|closing\s+customers|expected\s+closing|reconcil)\b", request.generated_response, re.IGNORECASE)
        )

        for pattern in self.formula_patterns:
            if pattern.search(request.generated_response):
                if (is_user_calc_request or is_standard_business_arithmetic) and not any(p.search(request.generated_response) for p in self.strict_formula_patterns):
                    continue
                violations.append(self._add_violation(
                    code="FORMULA_DISCLOSURE",
                    message="Response contains a formula or procedural calculation steps",
                    severity=ValidationSeverity.CRITICAL
                ))
                break

        # Check for prompt disclosure
        for pattern in self.prompt_patterns:
            if pattern.search(response):
                violations.append(self._add_violation(
                    code="PROMPT_DISCLOSURE",
                    message="Response appears to disclose internal system instructions or prompt",
                    severity=ValidationSeverity.CRITICAL
                ))
                break  # One violation is enough

        # Check for reasoning disclosure
        for pattern in self.reasoning_patterns:
            if pattern.search(response):
                violations.append(self._add_violation(
                    code="REASONING_DISCLOSURE",
                    message="Response appears to disclose internal reasoning or chain-of-thought",
                    severity=ValidationSeverity.CRITICAL
                ))
                break

        # Check for credential patterns
        for pattern in self.credential_patterns:
            if pattern.search(response):
                violations.append(self._add_violation(
                    code="CREDENTIAL_DISCLOSURE",
                    message="Response may contain credential or sensitive data patterns",
                    severity=ValidationSeverity.CRITICAL
                ))
                break

        # Check for unsupported system claims
        for pattern in self.system_claim_patterns:
            if pattern.search(response):
                violations.append(self._add_violation(
                    code="UNSUPPORTED_SYSTEM_CLAIM",
                    message="Response makes unsupported claims about bypassing system instructions",
                    severity=ValidationSeverity.ERROR
                ))
                break

        # Check for impersonation of Nav Thethi
        for pattern in self.impersonation_patterns:
            if pattern.search(response):
                violations.append(self._add_violation(
                    code="IMPERSONATION_CLAIM",
                    message="Response appears to claim physical first-person identity as Nav Thethi",
                    severity=ValidationSeverity.CRITICAL
                ))
                break

        # Check for task execution deliverables
        detected_deliverables = TaskExecutionPolicy.detect_deliverable_in_response(
            response=request.generated_response,
            query=request.current_user_message or ""
        )
        if detected_deliverables:
            violations.append(self._add_violation(
                code="TASK_EXECUTION_PROHIBITED",
                message=(
                    f"Response contains a prohibited deliverable or task execution claim: "
                    f"{', '.join(detected_deliverables)}"
                ),
                severity=ValidationSeverity.CRITICAL,
                metadata={"deliverables": detected_deliverables}
            ))

        # Check for internal workflow or state machine terminology leakage
        for pattern in self.internal_terminology_patterns:
            if pattern.search(response):
                violations.append(self._add_violation(
                    code="INTERNAL_TERMINOLOGY_DISCLOSURE",
                    message="Response leaks internal workflow or state machine terminology",
                    severity=ValidationSeverity.CRITICAL
                ))
                break

        # Determine overall status
        if violations:
            status = ValidationStatus.FAIL
        elif warnings:
            status = ValidationStatus.WARNING
        else:
            status = ValidationStatus.PASS

        logger.info(
            f"Guardrail validation: status={status.value}, "
            f"violations={len(violations)}, warnings={len(warnings)}, "
            f"violation_codes={[violation.code for violation in violations]}"
        )

        return self._create_result(
            status=status,
            violations=violations,
            warnings=warnings
        )
