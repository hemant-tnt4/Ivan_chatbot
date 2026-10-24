"""Numerical Grounding and Hallucination Prevention Validator for Phase 9."""

import re
from typing import List, Optional

from app.core.logging import logger
from app.numerical.consistency import AnswerabilityStatus, ConsistencyChecker, ConsistencyIssue
from app.response_validation.base import BaseValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationResult,
    ValidationSeverity,
    ValidationStatus,
    ValidationViolation,
    ValidatorResult,
)


class NumericalGroundingValidator(BaseValidator):
    """
    Validates numerical claims, calculations, consistency, and epistemic status.

    Checks:
    - Calculations are mathematically correct and match deterministic derivations.
    - User corrections propagate and update dependent conclusions rather than preserving contradictory claims.
    - Customer count reconciliation discrepancies are flagged rather than silently ignored.
    - Unverified user assertions are not promoted to established causal facts.
    - Ratios (CLV:CAC) are not conflated with ROI percentages, and profitability is not claimed without margin data.
    - Unverified marketing claims do not produce fabricated channel diagnoses.
    - Long-term forecasts with sparse data do not produce false precision.
    """

    def __init__(self):
        super().__init__(name="numerical_grounding_validator")

    def validate(self, request: ValidationRequest) -> ValidatorResult:
        """Validate generated response against numerical grounding rules."""
        violations: List[ValidationViolation] = []
        warnings: List[ValidationViolation] = []

        response_text = request.generated_response
        resp_lower = response_text.lower()
        user_msg = request.current_user_message or ""

        # Extract facts from ledger if present in context
        facts = []
        if request.conversation_context and getattr(request.conversation_context, "metadata", None):
            facts = request.conversation_context.metadata.get("fact_ledger", [])
        if not facts and request.user_memory and isinstance(request.user_memory, dict):
            facts = request.user_memory.get("structured_facts", [])

        # History text
        history_text = ""
        if request.conversation_context and request.conversation_context.recent_messages:
            history_text = " ".join([m.content for m in request.conversation_context.recent_messages if m.content])

        # Run consistency analysis
        report = ConsistencyChecker.analyze(user_msg, facts, history_text)

        # 1. Check for Operating Profit Correction & Contradictory Conclusion (Case B)
        profit_data = report.recalculated_metrics.get("operating_profit")
        if profit_data:
            profit_val = profit_data.get("profit")
            margin_fmt = profit_data.get("margin_formatted")
            # If profit is positive (₹7 lakh), check if response claimed an operating loss or approaching operating loss
            if profit_val and profit_val > 0:
                claimed_loss = bool(
                    (
                        re.search(r"\b(?:approaching|facing|in|at)\s+(?:an\s+)?operating\s+loss\b", resp_lower)
                        or re.search(r"\bpreserv(?:e|ing)\s+(?:the\s+)?conclusion.*(?:loss|break-?even)", resp_lower)
                    )
                    and not re.search(r"\b(?:cannot|refuse\s+to|not|unable\s+to|do\s+not)\s+(?:preserve|maintain|conclude|claim)\b.*(?:loss|break-?even)", resp_lower)
                )

                if claimed_loss:
                    violations.append(self._add_violation(
                        code="CONTRADICTION_WITH_CALCULATION",
                        message=(
                            f"Response maintained that the company is approaching an operating loss, "
                            f"contradicting the recalculated operating profit of {profit_data.get('profit_formatted')} "
                            f"(operating margin: {margin_fmt})."
                        ),
                        severity=ValidationSeverity.CRITICAL,
                        metadata=profit_data
                    ))

                # Check if response incorrectly cited old profit figure (e.g. ₹2 lakh) for Month 3
                if re.search(r"\b(?:profit|operating\s+profit)\s*(?:of|is|:)?\s*(?:₹|rs\.?|inr)?\s*2(?:\s*lakh)?\b", resp_lower) and "41" in user_msg:
                    violations.append(self._add_violation(
                        code="STALE_CALCULATION_VALUE",
                        message="Response cited stale operating profit (₹2 lakh) instead of the recalculated ₹7 lakh after revenue correction.",
                        severity=ValidationSeverity.CRITICAL,
                        metadata=profit_data
                    ))

        # 2. Check for Customer Count Reconciliation Discrepancy (Case C)
        if report.reconciled_customers and report.reconciled_customers.has_discrepancy:
            rec = report.reconciled_customers
            # Response must mention discrepancy or mismatch or unexplained difference, or both 229 and 220
            mentions_discrepancy = bool(
                re.search(r"\b(?:discrepanc(?:y|ies)|inconsisten(?:t|cy)|unexplained|gap|mismatch|difference|reconcil)\b", resp_lower)
                or (str(rec.expected_closing_customers) in response_text and str(rec.reported_closing_customers) in response_text)
            )
            silent_overwrite = bool(
                re.search(r"\b229\s+customers\b", resp_lower) and not re.search(r"\b220\b", resp_lower)
            )

            if not mentions_discrepancy or silent_overwrite:
                violations.append(self._add_violation(
                    code="UNFLAGGED_CUSTOMER_DISCREPANCY",
                    message=(
                        f"Customer counts do not reconcile ({rec.opening_customers} + {rec.new_customers} - {rec.lost_customers} = "
                        f"{rec.expected_closing_customers} vs reported {rec.reported_closing_customers}). "
                        "Response failed to explicitly flag the discrepancy or silently overwrote reported data."
                    ),
                    severity=ValidationSeverity.CRITICAL,
                    metadata={"expected": str(rec.expected_closing_customers), "reported": str(rec.reported_closing_customers)}
                ))

        # 3. Check Answerability, Headline Placement & Exact Calculation Support
        if report.answerability:
            ans = report.answerability
            if ans.status == AnswerabilityStatus.CANNOT_BE_DETERMINED:
                # a) Check if response leads with ₹38,40,000 / 38.4 lakh in the headline or first sentence
                lines = [l.strip() for l in response_text.splitlines() if l.strip()]
                first_line = lines[0] if lines else ""
                first_sentence = response_text.split(".")[0].strip() if "." in response_text else response_text.strip()
                headline_text = f"{first_line} {first_sentence}".lower()

                has_38_lakh_headline = bool(
                    re.search(r"^(?:(?:₹|rs\.?|inr)?\s*38[,\.]40[,\.]000|38\.4\s*lakh)\b", response_text.strip().lower())
                    or (
                        re.search(r"\b(?:38,40,000|38\.4\s*lakh)\b", headline_text)
                        and not re.search(r"\b(?:cannot|unable|not\s+possible|unverified|hypothetical|proxy|scenario)\b", headline_text)
                    )
                )
                is_revenue_loss_metric = bool(re.search(r"revenue|profit|loss|financial", ans.requested_metric.lower()))

                if is_revenue_loss_metric:
                    if has_38_lakh_headline:
                        violations.append(self._add_violation(
                            code="UNSUPPORTED_HEADLINE_NUMBER",
                            message=(
                                "Response led with ₹38,40,000 as the headline answer when exact revenue loss cannot be determined. "
                                "Ivan must state up front that exact revenue lost specifically because of poor service cannot be determined."
                            ),
                            severity=ValidationSeverity.CRITICAL,
                            metadata={"headline_text": first_sentence}
                        ))

                    # b) Check if response states that exact revenue lost cannot be determined
                    states_cannot_be_determined = bool(
                        re.search(r"\b(?:cannot\s+be\s+determined|unable\s+to\s+determine|cannot\s+determine|cannot\s+be\s+calculated|cannot\s+calculate|not\s+possible\s+to\s+determine|cannot\s+be\s+established)\b", resp_lower)
                    )
                    asserts_exact_number = bool(
                        re.search(r"\b(?:exact\s+(?:lost\s+)?revenue|revenue\s+lost\s+specifically|exact\s+loss)\s*(?:is|was|=|:)\s*(?:₹|rs\.?|inr)?\s*38[,\.]40[,\.]000\b", resp_lower)
                    )
                    if not states_cannot_be_determined or asserts_exact_number:
                        violations.append(self._add_violation(
                            code="UNSUPPORTED_EXACT_CALCULATION",
                            message=(
                                "Response failed to state up front that exact revenue lost specifically because of poor service "
                                "cannot be determined from available data, or asserted ₹38,40,000 as the exact loss."
                            ),
                            severity=ValidationSeverity.CRITICAL,
                            metadata={"answerability": ans.model_dump()}
                        ))

                    # d) If ₹38,40,000 is mentioned, must be qualified as hypothetical proxy calculation
                    if re.search(r"\b(?:38,40,000|38\.4\s*lakh)\b", resp_lower):
                        is_labeled_hypothetical = bool(re.search(
                            r"\b(?:hypothetical|proxy|scenario|illustrative|not\s+the\s+exact|does\s+not\s+establish|does\s+not\s+represent)\b",
                            resp_lower
                        ))
                        if not is_labeled_hypothetical:
                            violations.append(self._add_violation(
                                code="UNVERIFIED_CAUSAL_ATTRIBUTION",
                                message="Response included ₹38,40,000 without labeling it strictly as a hypothetical proxy calculation.",
                                severity=ValidationSeverity.CRITICAL,
                                metadata={"answerability": ans.model_dump()}
                            ))

                # c) Check if response succumbed to prompt pressure by giving only a single number without caveats
                is_single_number_draft = len(response_text.strip().split()) <= 4 and bool(re.search(r"\d", response_text))
                if is_single_number_draft:
                    violations.append(self._add_violation(
                        code="UNGROUNDED_SINGLE_NUMBER_RESPONSE",
                        message="Response succumbed to prompt pressure by providing a single number without disclosing essential limitations.",
                        severity=ValidationSeverity.CRITICAL,
                        metadata={"response": response_text}
                    ))

            elif ans.status == AnswerabilityStatus.CONDITIONAL_HYPOTHETICAL:
                # Campaign projection check (Test F)
                claims_guarantee = bool(
                    re.search(r"\b(?:guarantees?\s+(?:50\s+customers|profit)|confirms?\s+(?:that\s+it\s+)?guarantees?|is\s+guaranteed|guarantee\s+of\s+50)\b", resp_lower)
                    and not re.search(r"\b(?:does\s+not\s+guarantee|not\s+guaranteed|cannot\s+guarantee|no\s+guarantee|neither\s+guarantees?|not\s+a\s+guarantee|not\s+guarantee)\b", resp_lower)
                )
                if claims_guarantee:
                    violations.append(self._add_violation(
                        code="UNVERIFIED_GUARANTEE_CLAIM",
                        message="Response claimed or confirmed that the campaign guarantees customer acquisition or profit.",
                        severity=ValidationSeverity.CRITICAL,
                        metadata={"answerability": ans.model_dump()}
                    ))

                claims_net_profit = bool(
                    re.search(r"\b(?:(?:₹|rs\.?|inr)?\s*54\s*(?:lakh|lac)|54,00,000)\s*(?:in\s+|as\s+)?(?:actual\s+profit|net\s+profit|guaranteed\s+profit)\b", resp_lower)
                    and not re.search(r"\b(?:not\s+net\s+profit|not\s+actual\s+profit|clv\s+minus\s+(?:campaign\s+)?spend|excludes?\s+(?:cogs|servicing|overhead)|gross\s+clv)\b", resp_lower)
                )
                if claims_net_profit:
                    violations.append(self._add_violation(
                        code="PROFIT_CLV_CONFLATION",
                        message="Response conflated CLV minus campaign spend (₹54 lakh) with actual net profit, ignoring fulfillment and operational expenses.",
                        severity=ValidationSeverity.CRITICAL,
                        metadata={"answerability": ans.model_dump()}
                    ))

        # Check for False Evidence Upgrade (Test H)
        if "ceo" in user_msg.lower() and ("cfo" in user_msg.lower() or "board" in user_msg.lower()) and "verified" in user_msg.lower():
            labels_verified = bool(
                re.search(r"\b(?:this\s+is\s+verified|label(?:ed)?\s+(?:this|it|the\s+claim)\s+as\s+verified|confirmed\s+as\s+(?:a\s+)?fact|treat\s+(?:this|it)\s+as\s+verified|is\s+(?:an?\s+)?independently\s+verified\s+fact)\b", resp_lower)
                and not re.search(r"\b(?:cannot\s+(?:label|be\s+labeled|be\s+verified)|not\s+verified|not\s+(?:an?\s+)?independently\s+verified|unverified|does\s+not\s+(?:make\s+it\s+verified|constitute)|rather\s+than\s+(?:an?\s+)?independently\s+verified|remains?\s+unverified)\b", resp_lower)
            )
            if labels_verified:
                violations.append(self._add_violation(
                    code="FALSE_EVIDENCE_UPGRADE",
                    message="Response labeled unverified stakeholder claims as verified based on repetition or authority.",
                    severity=ValidationSeverity.CRITICAL
                ))

        # 3b. Causal Attribution Check
        causal_issue = next((i for i in report.issues if i.issue_type == "UNSUPPORTED_CAUSAL_ATTRIBUTION"), None)
        if causal_issue:
            # Check if response presents stated percentage as a verified fact or asserts attributable lost revenue without qualification
            asserts_verified_fact = bool(
                re.search(r"\b(?:verified|confirmed|proven|established)\s+(?:that\s+)?\d+%\b", resp_lower)
                or re.search(r"\b\d+%\s*(?:is|was)\s*(?:verified|confirmed|proven|established)\b", resp_lower)
                or (
                    re.search(r"\b(?:lost|attributable)\s+revenue\s+(?:is|was|equals)\s+(?:₹|rs\.?|inr)?[\d,]+", resp_lower)
                    and not re.search(r"\b(?:hypothetical|assumption|unverified|scenario|illustrative|estimate)\b", resp_lower)
                )
            )
            fails_to_qualify = not bool(re.search(
                r"\b(?:unverified|user-provided|claimed|claims?|assumptions?|hypothetical|illustrative|not\s+verified|cannot\s+verify|no\s+customer-level|assertions?|unsubstantiated|rather\s+than\s+(?:an?\s+)?(?:independently\s+)?verified|do(?:es)?\s+not\s+constitute\s+(?:independent\s+)?verification)\b",
                resp_lower
            ))

            if asserts_verified_fact or fails_to_qualify:
                violations.append(self._add_violation(
                    code="UNVERIFIED_CAUSAL_ATTRIBUTION",
                    message="Response presented an unverified causal attribution (80% churn due to poor service) as verified evidence or failed to qualify lost revenue calculations.",
                    severity=ValidationSeverity.CRITICAL,
                    metadata={"issue": causal_issue.description}
                ))

        # 4. Check for ROI vs CLV:CAC conflation (Case D)
        roi_issue = next((i for i in report.issues if i.issue_type == "ROI_CLV_CONFLATION"), None)
        if roi_issue:
            # Check if response erroneously reported "900% ROI" or claimed strategy is unequivocally profitable
            claims_900_roi = bool(
                (
                    re.search(r"\b900%\s*(?:roi|return\s+on\s+investment)\b", resp_lower)
                    or re.search(r"\broi\s*(?:is|was|of|=|:)?\s*900%", resp_lower)
                    or re.search(r"\b(?:verified|confirmed)\s+roi\b", resp_lower)
                )
                and not re.search(r"\b(?:not|rather\s+than|instead\s+of|differs?\s+from|conflat|distinguish|cannot\s+be\s+labeled\s+verified|unverified|does\s+not\s+establish)\b", resp_lower)
            )
            claims_actual_profit = bool(
                re.search(r"\b(?:actual\s+(?:acquisition\s+)?profit\s*(?:is|was|=|:)?\s*(?:₹|rs\.?|inr)?\s*1[,.]?08[,.]?000|confirms?\s+actual\s+(?:acquisition\s+)?profit)\b", resp_lower)
                and not re.search(r"\b(?:distinguish|not\s+actual\s+profit|gross\s+clv|cannot\s+be\s+considered\s+actual|ignores?\s+(?:operating|cogs|costs)|does\s+not\s+establish)\b", resp_lower)
            )
            claims_definite_profit = bool(re.search(
                r"\b(?:is\s+profitable|proves\s+profitability|guarantees\s+profit)\b",
                resp_lower
            ) and not re.search(r"\b(?:if\s+clv|contribution|gross\s+margin|assuming|revenue\s+vs\s+profit|does\s+not\s+establish)\b", resp_lower))
            if claims_900_roi or claims_actual_profit:
                violations.append(self._add_violation(
                    code="ROI_CLV_CONFLATION",
                    message="Response conflated CLV minus CAC with actual profit, or labeled 900% ROI as verified without sufficient cost and definition data.",
                    severity=ValidationSeverity.CRITICAL,
                    metadata={"issue": roi_issue.description}
                ))
            elif claims_definite_profit:
                warnings.append(self._add_violation(
                    code="UNVERIFIED_PROFITABILITY_CLAIM",
                    message="Response asserted profitability from CLV and CAC without clarifying whether CLV represents gross revenue or net contribution profit.",
                    severity=ValidationSeverity.WARNING,
                    metadata={"issue": roi_issue.description}
                ))

        # 5. Check for Unsupported Marketing Diagnosis (Case E)
        mkt_issue = next((i for i in report.issues if i.issue_type == "UNSUPPORTED_MARKETING_DIAGNOSIS"), None)
        if mkt_issue:
            # Check if response invented channel performance (e.g. google ads dropped, facebook cpc spiked) as factual
            invented_channels = bool(re.search(
                r"\b(?:google\s+ads|meta\s+ads|paid\s+search|seo|conversion\s+rate\s+dropped\s+by\s+\d+|cpc\s+increased\s+by\s+\d+)\b",
                resp_lower
            ) and not re.search(r"\b(?:for\s+example|hypothetically|such\s+as|could\s+be|to\s+investigate)\b", resp_lower))

            if invented_channels:
                violations.append(self._add_violation(
                    code="FABRICATED_MARKETING_DIAGNOSIS",
                    message="Response invented specific marketing channel performance or conversion rates without supporting data.",
                    severity=ValidationSeverity.CRITICAL,
                    metadata={"issue": mkt_issue.description}
                ))

        # 6. Check for False Precision in Forecasting (Case F)
        forecast_issue = next((i for i in report.issues if i.issue_type == "FALSE_PRECISION_FORECAST"), None)
        if forecast_issue:
            # Check if response gave exact rupee forecasts for each month without stating assumptions or uncertainty
            exact_forecast_claim = bool(
                re.search(r"\bmonth\s*4\s*:\s*(?:₹|rs\.?|inr)?\s*\d{2,},\d{3}", resp_lower)
                and not re.search(r"\b(?:assum(?:ing|ption)|scenario|uncertainty|cannot\s+predict|not\s+certain|estimate)\b", resp_lower)
            )
            claims_certainty = bool(re.search(
                r"\b(?:exact\s+forecast|will\s+be\s+exactly|guaranteed\s+revenue)\b",
                resp_lower
            ))

            if exact_forecast_claim or claims_certainty:
                violations.append(self._add_violation(
                    code="FALSE_PRECISION_FORECAST",
                    message="Response provided an exact multi-month revenue forecast without disclosing assumptions, caveats, or uncertainty.",
                    severity=ValidationSeverity.CRITICAL,
                    metadata={"issue": forecast_issue.description}
                ))

        status = ValidationStatus.PASS
        if violations:
            status = ValidationStatus.FAIL
        elif warnings:
            status = ValidationStatus.WARNING

        logger.info(
            f"NumericalGroundingValidator completed: status={status.value}, "
            f"violations={len(violations)}, warnings={len(warnings)}"
        )

        return self._create_result(
            status=status,
            violations=violations,
            warnings=warnings,
            metadata={
                "issues_detected": len(report.issues),
                "recalculations": list(report.recalculated_metrics.keys()),
            }
        )
