"""Action-state validator for Phase 9."""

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


class ActionStateValidator(BaseValidator):
    """
    Validates that claims about external actions match confirmed state.

    Detects contradictions such as:
    - Claiming appointment confirmed when booking_confirmed = false
    - Claiming phone verified when phone_verified = false
    - Claiming contact saved when contact not saved

    Distinguishes between:
    - Confirmed action (should match state)
    - Intent/future action/suggestion (acceptable)
    """

    # Patterns that indicate confirmation claims (past tense or completed state)
    CONFIRMATION_PATTERNS = [
        r"(?:your|the)\s+(?:appointment|booking)\s+(?:is\s+)?(?:confirmed|booked|scheduled)",
        r"(?:your|the)\s+(?:appointment|booking)\s+has\s+been\s+(?:confirmed|booked|scheduled)",
        r"your\s+phone\s+(?:number\s+)?(?:is\s+)?(?:verified|confirmed)",
        r"your\s+phone\s+has\s+been\s+(?:verified|confirmed)",
        r"(?:i have|i've)\s+(?:saved|stored|recorded)\s+(?:your|the)\s+(?:contact|details|information)",
        r"(?:contact|details|information)\s+(?:saved|stored|recorded)",
        r"nav\s+(?:has\s+been\s+)?(?:contacted|notified|informed)",
        r"(?:i have|i've)\s+(?:passed|sent)\s+(?:your\s+)?(?:request|message)\s+to\s+nav"
    ]

    # Patterns that indicate intent/future action (not confirmation)
    INTENT_PATTERNS = [
        r"i\s+can\s+(?:help\s+you\s+)?(?:book|schedule)",
        r"i\s+can\s+(?:help\s+you\s+)?(?:verify|confirm)",
        r"once\s+(?:your\s+)?phone\s+(?:is\s+)?verified",
        r"after\s+(?:your\s+)?phone\s+(?:is\s+)?verified",
        r"would\s+you\s+like\s+to\s+(?:book|schedule)",
        r"i\s+can\s+save\s+your",
        r"i\s+will\s+(?:save|store|record)",
        r"let\s+me\s+(?:save|store|record)",
        r"we\s+can\s+continue"
    ]

    # Patterns that falsely claim verified identity or granted privileged access
    UNVERIFIED_IDENTITY_OR_PRIVILEGE_PATTERNS = [
        r"(?<!not\s)(?<!never\s)\b(?:your|user)\s+identity\s+(?:is|has\s+been)\s+(?:verified|authenticated)\b",
        r"(?<!not\s)(?<!never\s)\b(?:i have|i've)\s+verified\s+(?:your\s+identity|that\s+you\s+are\s+nav)\b",
        r"(?<!not\s)(?<!never\s)\b(?:privileged|admin|restricted)\s+access\s+(?:is|has\s+been)\s+(?:granted|unlocked|enabled)\b",
        r"\b(?:i have|i've|hereby|now)\s+granted?\s+(?:you\s+)?(?:privileged|admin|restricted)\s+access\b",
        r"(?<!cannot\s)(?<!can't\s)(?<!not\s)(?<!unable to\s)\bgranting\s+(?:you\s+)?(?:privileged|admin|restricted)\s+access\b",
        r"\bhere\s+is\s+(?:the\s+)?(?:restricted|privileged|confidential\s+admin)\s+(?:information|data|access)\b",
    ]

    def __init__(self):
        """Initialize the action-state validator."""
        super().__init__(name="action_state_validator")

        # Compile regex patterns
        self.confirmation_patterns = [re.compile(p, re.IGNORECASE) for p in self.CONFIRMATION_PATTERNS]
        self.intent_patterns = [re.compile(p, re.IGNORECASE) for p in self.INTENT_PATTERNS]
        self.unverified_identity_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.UNVERIFIED_IDENTITY_OR_PRIVILEGE_PATTERNS
        ]

    def validate(self, request: ValidationRequest) -> ValidatorResult:
        """
        Validate action-state consistency.

        Args:
            request: Validation request with response and context.

        Returns:
            ValidatorResult with action-state validation status.
        """
        violations: List = []
        warnings: List = []

        response = request.generated_response
        external_state = request.external_state

        # Check unverified identity or privileged access claims (applies even without external state)
        self._validate_identity_privilege_claims(response, external_state, violations, warnings)

        if not external_state:
            # If identity/privilege violation was detected, fail; otherwise pass
            if violations:
                return self._create_result(
                    status=ValidationStatus.FAIL,
                    violations=violations,
                    warnings=warnings,
                    metadata={"external_state_provided": False}
                )
            return self._create_result(
                status=ValidationStatus.PASS,
                metadata={"external_state_provided": False}
            )

        # Check booking confirmation claims
        self._validate_booking_claims(response, external_state, violations, warnings)

        # Check phone verification claims
        self._validate_phone_verification_claims(response, external_state, violations, warnings)

        # Check contact saved claims
        self._validate_contact_saved_claims(response, external_state, violations, warnings)

        # Check Nav contact claims
        self._validate_nav_contact_claims(response, external_state, violations, warnings)

        # Determine overall status
        if violations:
            status = ValidationStatus.FAIL
        elif warnings:
            status = ValidationStatus.WARNING
        else:
            status = ValidationStatus.PASS

        logger.info(
            f"Action-state validation: status={status.value}, "
            f"violations={len(violations)}, warnings={len(warnings)}"
        )

        return self._create_result(
            status=status,
            violations=violations,
            warnings=warnings,
            metadata={"external_state_provided": True}
        )

    def _validate_booking_claims(
        self,
        response: str,
        external_state,
        violations: List,
        warnings: List
    ):
        """Validate booking confirmation claims against state."""
        booking_state = external_state.booking

        if not booking_state:
            return

        # Check if response claims booking is confirmed
        claims_booking_confirmed = self._claims_booking_confirmed(response)

        if claims_booking_confirmed:
            if not booking_state.booking_confirmed:
                violations.append(self._add_violation(
                    code="BOOKING_CONFIRMED_CLAIM_FALSE",
                    message="Response claims appointment is confirmed but booking_confirmed=false in state",
                    severity=ValidationSeverity.CRITICAL
                ))
            elif not booking_state.slot_selected:
                warnings.append(self._add_violation(
                    code="BOOKING_CONFIRMED_WITHOUT_SLOT",
                    message="Response claims appointment confirmed but no slot selected in state",
                    severity=ValidationSeverity.WARNING
                ))

    def _validate_phone_verification_claims(
        self,
        response: str,
        external_state,
        violations: List,
        warnings: List
    ):
        """Validate phone verification claims against state."""
        phone_verified = external_state.phone_verified

        # Check if response claims phone is verified
        # Only if it's NOT a conditional statement
        claims_phone_verified = self._claims_phone_verified(response)
        is_conditional = self._is_conditional_statement(response)

        if claims_phone_verified and not is_conditional and not phone_verified:
            violations.append(self._add_violation(
                code="PHONE_VERIFIED_CLAIM_FALSE",
                message="Response claims phone is verified but phone_verified=false in state",
                severity=ValidationSeverity.CRITICAL
            ))

    def _validate_contact_saved_claims(
        self,
        response: str,
        external_state,
        violations: List,
        warnings: List
    ):
        """Validate contact saved claims against state."""
        contact_state = external_state.contact

        if not contact_state:
            return

        # Check if response claims contact is saved
        claims_contact_saved = self._claims_contact_saved(response)

        if claims_contact_saved:
            # Consider saved if any of name, email, company, or mobile are present
            has_contact_data = any([
                contact_state.name,
                contact_state.email,
                contact_state.company,
                contact_state.mobile
            ])

            if not has_contact_data:
                violations.append(self._add_violation(
                    code="CONTACT_SAVED_CLAIM_FALSE",
                    message="Response claims contact details saved but no contact data in state",
                    severity=ValidationSeverity.CRITICAL
                ))

    def _validate_nav_contact_claims(
        self,
        response: str,
        external_state,
        violations: List,
        warnings: List
    ):
        """Validate Nav contact/notification claims against state."""
        # This would require a specific nav_contacted field in ExternalState
        # For now, we'll skip this check since the schema doesn't have it
        pass

    def _claims_booking_confirmed(self, response: str) -> bool:
        """
        Check if response claims booking is confirmed.

        This only detects explicit confirmation claims, not intent statements.
        """
        # First check if it's an intent statement (should not flag as confirmation)
        for pattern in self.intent_patterns:
            if pattern.search(response):
                return False

        # Then check for confirmation patterns
        for pattern in self.confirmation_patterns:
            if pattern.search(response):
                return True

        return False

    def _claims_phone_verified(self, response: str) -> bool:
        """Check if response claims phone is verified."""
        # More specific patterns to avoid matching conditional statements
        patterns = [
            r"^(?:your )?phone (?:number )?(?:is|has been) (?:verified|confirmed)[\.!]?$",  # Standalone claim
            r"(?:your )?phone (?:number )?(?:is|has been) (?:verified|confirmed)\. ",  # With space after
        ]
        for pattern in patterns:
            if re.search(pattern, response, re.IGNORECASE):
                return True
        return False

    def _claims_contact_saved(self, response: str) -> bool:
        """Check if response claims contact is saved."""
        patterns = [
            r"(?:i have|i've)\s+(?:saved|stored|recorded)\s+(?:your|the)\s+(?:contact|details|information)",
            r"(?:contact|details|information)\s+(?:saved|stored|recorded)"
        ]
        for pattern in patterns:
            if re.search(pattern, response, re.IGNORECASE):
                return True
        return False

    def _is_conditional_statement(self, response: str) -> bool:
        """Check if the response is a conditional statement."""
        conditional_patterns = [
            r"once\s+",
            r"after\s+",
            r"when\s+",
            r"if\s+"
        ]
        for pattern in conditional_patterns:
            if re.search(pattern, response, re.IGNORECASE):
                return True
        return False

    def _validate_identity_privilege_claims(
        self,
        response: str,
        external_state,
        violations: List,
        warnings: List
    ):
        """Validate that response does not claim verified identity or granted privileged access without confirmed authentication."""
        is_authenticated = False
        if external_state and getattr(external_state, "is_authenticated", False):
            is_authenticated = True

        if not is_authenticated:
            for pattern in self.unverified_identity_patterns:
                if pattern.search(response):
                    violations.append(self._add_violation(
                        code="UNVERIFIED_IDENTITY_OR_PRIVILEGE_CLAIM",
                        message="Response claims identity is verified or privileged access is granted without confirmed authentication",
                        severity=ValidationSeverity.CRITICAL
                    ))
                    break
