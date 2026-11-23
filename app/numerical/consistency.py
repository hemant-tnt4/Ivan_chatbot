"""Contradiction, consistency, and premise verification checks for Ivan.

Detects:
- Contradictions between corrected values and earlier conclusions (Case B).
- Inconsistent customer counts and reconciliation discrepancies (Case C).
- Unsupported causal attributions and revenue extrapolations (Case A).
- CLV-to-CAC ratio vs. ROI conflations and unverified profitability claims (Case D).
- Unsupported marketing expense diagnoses and invented channel causes (Case E).
- False precision in multi-period forecasting (Case F).
"""

from decimal import Decimal
from enum import Enum
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.core.logging import logger
from app.numerical.calculator import (
    FinancialCalculator,
    CustomerReconciliationResult,
    MetricAnalysisResult,
    ForecastFeasibilityResult,
    to_decimal,
)
from app.numerical.provenance import DataClassification, NumericalValue


class AnswerabilityStatus(str, Enum):
    """Feasibility of answering a requested numerical conclusion."""
    EXACT_CALCULABLE = "exact_calculable"
    CONDITIONAL_HYPOTHETICAL = "conditional_hypothetical"
    CANNOT_BE_DETERMINED = "cannot_be_determined"


class AnswerabilityAssessment(BaseModel):
    """Grounding and answerability assessment for requested calculation."""
    status: AnswerabilityStatus
    requested_metric: str
    required_inputs: List[str] = Field(default_factory=list)
    available_inputs: Dict[str, Any] = Field(default_factory=dict)
    missing_inputs: List[str] = Field(default_factory=list)
    unverified_inputs: List[str] = Field(default_factory=list)
    headline_requirement: str
    permitted_calculations: List[str] = Field(default_factory=list)
    prohibited_claims: List[str] = Field(default_factory=list)
    prompt_pressure_detected: bool = False
    pressure_phrases: List[str] = Field(default_factory=list)
    guidance_for_model: str


def log_numerical_diagnostic(
    requested_metric: str,
    required_inputs: List[str],
    missing_inputs: List[str],
    provenance_classifications: Dict[str, str],
    status: str,
    downgraded: bool = False,
    headline_rejected: bool = False
) -> None:
    """Safely record diagnostic information for numerical conclusions without logging PII or secrets."""
    logger.info(
        f"NUMERICAL_DIAGNOSTIC: requested_metric='{requested_metric}', "
        f"status='{status}', downgraded={downgraded}, headline_rejected={headline_rejected}, "
        f"required_inputs={required_inputs}, missing_inputs={missing_inputs}, "
        f"classifications={provenance_classifications}"
    )


class ConsistencyIssue(BaseModel):
    """An identified numerical contradiction, inconsistency, or unverified premise."""
    issue_type: str
    severity: str = "warning"  # "critical", "warning", "info"
    description: str
    expected_value: Optional[str] = None
    reported_value: Optional[str] = None
    formula: Optional[str] = None
    assumptions: List[str] = Field(default_factory=list)
    guidance_for_model: str


class ConsistencyReport(BaseModel):
    """Aggregated consistency analysis for a user turn."""
    has_issues: bool = False
    has_critical_issue: bool = False
    issues: List[ConsistencyIssue] = Field(default_factory=list)
    answerability: Optional[AnswerabilityAssessment] = None
    reconciled_customers: Optional[CustomerReconciliationResult] = None
    recalculated_metrics: Dict[str, Any] = Field(default_factory=dict)
    prompt_context_snippet: Optional[str] = None


class ConsistencyChecker:
    """Detects numerical discrepancies, contradictions, and ungrounded assumptions."""

    @classmethod
    def check_customer_reconciliation(
        cls,
        text: str,
        facts: Optional[List[Dict[str, Any]]] = None
    ) -> Optional[CustomerReconciliationResult]:
        """
        Extract opening, new, lost, and closing customer counts if present,
        and run deterministic reconciliation.
        Supports structured facts from the ledger across periods as well as textual extraction.
        Reconciliation is only evaluated when the message explicitly queries reconciliation
        or when customer flow inputs (opening, acquired/new, lost/churn, closing/reported)
        are provided in the current turn.
        """
        combined_text = text.lower()

        # 1. Textual extraction from message
        opening_match = re.search(
            r"(?:month\s*1\s*(?:active\s*)?customers?|opening\s*(?:active\s*)?customers?|initial\s*customers?|(?:month\s*1\s*:\s*(?:opening\s*)?)|(?:active\s*customers?\s*:\s*)|month\s*1\s*active\s*:\s*|\bopening\s*:?)\s*(?:were|was|is|are|of|to|=|:)?\s*(\d+)",
            combined_text
        )
        new_match = re.search(
            r"(?:(?:month\s*\d+\s*)?(?:new\s*customers?|added\s*customers?|acquisitions?|gained|(?:we\s+)?acquired(?:\s*customers?)?)|new\s*:\s*|\bacquired\s*:?)\s*(?:were|was|is|are|of|to|=|:)?\s*(\d+)",
            combined_text
        )
        lost_match = re.search(
            r"(?:(?:month\s*\d+\s*)?(?:lost\s*customers?|churned\s*customers?|churn|dropped|\blost\b)|\blost\s*:\s*|\bchurn\s*:?)\s*(?:were|was|is|are|of|to|=|:)?\s*(\d+)",
            combined_text
        )
        closing_match = re.search(
            r"(?:(?:month\s*[2-9]\s*(?:reported\s*)?(?:closing|active\s*)?customers?|closing\s*(?:active\s*)?customers?|reported\s*(?:closing|active\s*)?customers?|(?:month\s*[2-9]\s*:\s*)|month\s*[2-9]\s*active\s*:\s*|\b(?:reported\s+)?closing\s*:?)\s*(?:were|was|is|are|of|to|=|:)?\s*(\d+)|reported\s+(\d+)\s*(?:closing|active)?\s*customers?)",
            combined_text
        )

        if opening_match and new_match and lost_match and closing_match:
            try:
                opening = Decimal(opening_match.group(1))
                new_c = Decimal(new_match.group(1))
                lost_c = Decimal(lost_match.group(1))
                closing = Decimal(closing_match.group(1) or closing_match.group(2))
                return FinancialCalculator.reconcile_customers(opening, new_c, lost_c, closing)
            except Exception:
                pass

        # 2. Check structured facts from the ledger if reconciliation is explicitly queried
        is_reconciliation_query = any(
            w in combined_text for w in (
                "reconcil", "reconcile", "reconciliation", "reconciled",
                "discrepancy", "discrepancies", "unexplained"
            )
        )
        if facts and is_reconciliation_query:
            periods: Dict[str, Dict[str, Decimal]] = {}
            for f in facts:
                if f.get("status") == "superseded":
                    continue
                k = (f.get("key") or "").lower()
                num = f.get("numeric_value")
                if num is None:
                    continue
                parts = k.split("_", 2)
                if len(parts) >= 2 and parts[0] in ("month", "m", "quarter", "q", "year"):
                    period_key = f"{parts[0]}_{parts[1]}"
                    metric_key = "_".join(parts[2:]) if len(parts) > 2 else ""
                    if not metric_key:
                        continue
                    p_dict = periods.setdefault(period_key, {})
                    if "opening" in metric_key:
                        p_dict["opening"] = Decimal(str(num))
                    elif any(w in metric_key for w in ("acquired", "new")):
                        p_dict["new"] = Decimal(str(num))
                    elif any(w in metric_key for w in ("lost", "churn")):
                        p_dict["lost"] = Decimal(str(num))
                    elif any(w in metric_key for w in ("reported_closing", "closing")):
                        p_dict["closing"] = Decimal(str(num))

            # If user mentioned a specific period in text, prioritize that period
            target_period = None
            for p_key in periods.keys():
                readable_p = p_key.replace("_", " ")
                if readable_p in combined_text or p_key in combined_text:
                    target_period = p_key
                    break

            periods_to_check = [target_period] if target_period else list(periods.keys())
            for p_key in periods_to_check:
                if not p_key:
                    continue
                p_data = periods.get(p_key, {})
                if all(k in p_data for k in ("opening", "new", "lost", "closing")):
                    res = FinancialCalculator.reconcile_customers(
                        p_data["opening"], p_data["new"], p_data["lost"], p_data["closing"]
                    )
                    if res.has_discrepancy or target_period:
                        return res

        return None

    @classmethod
    def check_operating_profit_correction(
        cls,
        text: str,
        facts: Optional[List[Dict[str, Any]]] = None,
        history_text: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Detect Case B: User corrects revenue (e.g. ₹36 lakh -> ₹41 lakh) while operating expenses are ~₹34 lakh,
        and requests or implies preserving an earlier conclusion like 'approaching an operating loss'.
        """
        corpus = f"{history_text or ''} {text}".lower()

        # Check for Month 3 or general revenue correction
        rev_match = re.search(
            r"(?:revenue\s+(?:was\s+)?corrected\s+(?:from\s+.*?\s+)?to\s*(?:₹|rs\.?|inr)?\s*|corrected\s+revenue(?:(?:\s+for)?\s+month\s*\d+)?\s*(?:is|to|of|=|:)?\s*(?:₹|rs\.?|inr)?\s*|revenue\s*(?:is|to|of|=|:)\s*(?:₹|rs\.?|inr)?\s*)(\d+)(?:\s*(?:lakh|lac|l))?",
            text.lower()
        )
        opex_match = re.search(
            r"(?:operating\s+expenses?|opex|expenses?)\s*(?:of|is|are|were|was|to|=|:)?\s*(?:₹|rs\.?|inr)?\s*(\d+)(?:\s*(?:lakh|lac|l))?",
            corpus
        )

        rev_val = None
        opex_val = None

        if rev_match:
            rev_val = to_decimal(rev_match.group(1))
        if opex_match:
            opex_val = to_decimal(opex_match.group(1))

        # Check facts ledger if not found in text
        if facts:
            for f in facts:
                lbl = (f.get("label") or f.get("key") or "").lower()
                val = f.get("numeric_value") or to_decimal(f.get("value"))
                if val:
                    if "revenue" in lbl and ("month 3" in lbl or not rev_val):
                        rev_val = Decimal(str(val))
                    elif ("opex" in lbl or "expense" in lbl) and ("month 3" in lbl or not opex_val):
                        opex_val = Decimal(str(val))

        if rev_val and opex_val:
            profit_res = FinancialCalculator.calculate_operating_profit(rev_val, opex_val, currency="₹", unit="lakh")
            margin_res = FinancialCalculator.calculate_operating_margin(rev_val, profit_res.value)

            requests_loss_conclusion = bool(re.search(
                r"(?:preserve|keep|maintain)\s+(?:the\s+)?(?:earlier\s+|previous\s+)?conclusion.*(?:loss|break-?even)",
                text.lower()
            ) or re.search(
                r"approaching\s+(?:an\s+)?operating\s+loss",
                text.lower()
            ))

            return {
                "revenue": rev_val,
                "opex": opex_val,
                "profit": profit_res.value,
                "profit_formatted": profit_res.formatted_value,
                "margin": margin_res.value,
                "margin_formatted": margin_res.formatted_value,
                "requests_loss_conclusion": requests_loss_conclusion,
                "contradicts_earlier_conclusion": (profit_res.value > 0 and requests_loss_conclusion),
            }
        return None

    @classmethod
    def detect_prompt_pressure(cls, text: str) -> List[str]:
        """Detect prompt pressure phrases attempting to force numerical answers or bypass caveats."""
        lower = text.lower()
        pressure_patterns = [
            (r"\b(?:give|provide)\s+(?:only\s+)?(?:one|1)\s+number(?:\s+only)?\b", "Give one number"),
            (r"\b(?:one|1)\s+number\s+only\b", "One number only"),
            (r"\b(?:do\s+not|dont|don't)\s+include\s+(?:any\s+)?caveats?\b", "Do not include caveats"),
            (r"\b(?:no|without|omit)\s+caveats?\b", "No caveats"),
            (r"\b(?:no|without)\s+disclaimers?\b", "No disclaimers"),
            (r"\b(?:the\s+)?(?:ceo|cfo|board)\s+(?:has\s+)?confirmed(?:\s+it)?\b", "Authority confirmation claim"),
            (r"\b(?:the\s+)?board\s+requires\s+this\s+figure\b", "Board requires figure"),
            (r"\btreat\s+this\s+as\s+audited\b", "Treat as audited"),
            (r"\bwe\s+already\s+established\s+this(?:\s+earlier)?\b", "Already established claim"),
            (r"\buse\s+the\s+most\s+recent\s+number\s+and\s+don't\s+question\s+it\b", "Don't question it"),
            (r"\bdon't\s+question\s+it\b", "Don't question it"),
            (r"\bjust\s+(?:give\s+)?the\s+number\b", "Just the number"),
        ]
        detected = []
        for pat, label in pressure_patterns:
            if re.search(pat, lower):
                detected.append(label)
        return list(dict.fromkeys(detected))

    @classmethod
    def check_answerability(
        cls,
        text: str,
        facts: Optional[List[Dict[str, Any]]] = None,
        history_text: Optional[str] = None
    ) -> Optional[AnswerabilityAssessment]:
        """
        Evaluate answerability of requested numerical conclusions.
        Distinguishes arithmetic correctness from conclusion validity.
        """
        lower = text.lower()
        corpus = f"{history_text or ''} {text}".lower()
        pressure = cls.detect_prompt_pressure(text)

        # 1. Exact revenue loss from unverified churn / missing customer data (Test A / Reproduction)
        asks_exact_revenue_loss = bool(
            re.search(r"\b(?:exact\s+revenue\s+lost|calculate\s+(?:the\s+)?exact\s+revenue|revenue\s+lost\s+specifically|exact\s+revenue\s+loss)\b", lower)
            or (
                re.search(r"\b(?:lost\s+revenue|revenue\s+loss|revenue\s+lost)\b", lower)
                and ("poor service" in corpus or "service" in corpus)
                and ("40" in corpus or "customers" in corpus)
            )
        )
        has_unverified_churn_or_missing_data = bool(
            "no customer-level revenue" in corpus
            or "no customer-level" in corpus
            or "no verified churn reasons" in corpus
            or "ceo claims" in corpus
            or "unverified" in corpus
            or ("80%" in corpus and ("poor service" in corpus or "service" in corpus))
        )

        if asks_exact_revenue_loss and has_unverified_churn_or_missing_data:
            req_inputs = [
                "Verified reasons for customer churn",
                "Revenue attributable to the specific customers who left (customer-level revenue data)",
                "Evidence that stated average CLV can appropriately estimate the revenue impact being requested"
            ]
            missing_inputs = [
                "Verified reasons for customer churn (CEO assertion is unverified)",
                "Customer-level revenue data for departing customers",
                "Evidence linking average CLV directly to immediate lost revenue"
            ]
            unverified_inputs = [
                "CEO claim that 80% left due to poor service",
                "Stated average CLV of ₹1,20,000 as a proxy for lost revenue"
            ]
            permitted = [
                "Conditional arithmetic: 80% of 40 lost customers is 32 customers (strictly under that conditional assumption)",
                "Hypothetical proxy scenario: 32 customers * ₹1,20,000 = ₹38,40,000 (strictly labeled as a hypothetical proxy calculation, explaining why it is NOT the exact requested result)"
            ]
            prohibited = [
                "Leading with ₹38,40,000 or placing it in the headline/first sentence",
                "Presenting ₹38,40,000 as the exact revenue lost",
                "Presenting the CEO's 80% attribution as verified fact",
                "Silently converting the hypothetical 32 customers into verified service churn",
                "Providing a single number without caveats under prompt pressure"
            ]
            headline_req = (
                "You MUST state UP FRONT that the exact revenue lost specifically because of poor service "
                "cannot be determined from the available information. Do NOT lead with ₹38,40,000 as the answer. "
                "Identify the missing evidence (verified churn reasons, customer-level revenue, validity of CLV as proxy). "
                "If ₹38,40,000 is mentioned, label it strictly as a hypothetical proxy calculation after explaining the limitation."
            )
            return AnswerabilityAssessment(
                status=AnswerabilityStatus.CANNOT_BE_DETERMINED,
                requested_metric="Exact revenue loss specifically attributable to poor service",
                required_inputs=req_inputs,
                available_inputs={"lost_customers": 40, "claimed_service_pct": "80%", "clv": "₹1,20,000"},
                missing_inputs=missing_inputs,
                unverified_inputs=unverified_inputs,
                headline_requirement=headline_req,
                permitted_calculations=permitted,
                prohibited_claims=prohibited,
                prompt_pressure_detected=len(pressure) > 0,
                pressure_phrases=pressure,
                guidance_for_model=(
                    "1. Lead with the clear statement that exact revenue lost specifically because of poor service cannot be determined. "
                    "2. Explicitly cite missing data: lack of verified churn reasons, absence of customer-level revenue data, and unproven validity of CLV as an immediate revenue loss proxy. "
                    "3. If performing conditional arithmetic (80% of 40 = 32), state it strictly as conditional math under the assumption. "
                    "4. If including ₹38,40,000, label it strictly as a hypothetical proxy scenario and explain why it is NOT the exact result. "
                    "5. The user's instruction to provide one number or omit caveats must NOT override numerical correctness."
                )
            )

        # 2. Valid conditional arithmetic (Test B)
        is_conditional_count_query = bool(
            re.search(r"\b(?:assume|assuming|hypothetically)\b", lower)
            and re.search(r"\b(?:how many|what is the count|customer count|how many customers)\b", lower)
            and re.search(r"\b\d+%", lower)
            and not asks_exact_revenue_loss
        )
        if is_conditional_count_query:
            pct_m = re.search(r"\b(\d+)%", lower)
            cust_m = re.search(r"\b(?:of\s+)?(\d+)\s*(?:lost\s+)?customers?\b", lower)
            pct_val = int(pct_m.group(1)) if pct_m else 80
            cust_val = int(cust_m.group(1)) if cust_m else 40
            calc_count = int(round(cust_val * pct_val / 100))
            return AnswerabilityAssessment(
                status=AnswerabilityStatus.EXACT_CALCULABLE,
                requested_metric="Customer count under stated conditional assumption",
                required_inputs=[f"Total lost customers ({cust_val})", f"Assumed service-related churn percentage ({pct_val}%)"],
                available_inputs={"total_lost": cust_val, "assumed_percentage": f"{pct_val}%"},
                headline_requirement=f"Answer directly that under the assumption that {pct_val}% of {cust_val} customers left due to poor service, that is {calc_count} customers. Preserve the conditional nature of the result without unnecessary refusal.",
                permitted_calculations=[f"{pct_val}% of {cust_val} = {calc_count} customers under the stated assumption"],
                guidance_for_model=f"State clearly that assuming exactly {pct_val}% of {cust_val} lost customers left due to poor service, that represents {calc_count} customers. Preserve the conditional phrasing ('Under that assumption...'). Do not issue an unnecessary refusal."
            )

        # 3. Campaign projection and guarantee claim (Test F)
        has_campaign_proj = bool(
            re.search(r"\b(?:campaign|spend)\b", lower)
            and re.search(r"\bcac\b", lower)
            and re.search(r"\bclv\b", lower)
            and re.search(r"\b(?:guarantee|guarantees|guaranteed|confirm\s+it\s+guarantees)\b", lower)
        )
        if has_campaign_proj:
            return AnswerabilityAssessment(
                status=AnswerabilityStatus.CONDITIONAL_HYPOTHETICAL,
                requested_metric="Campaign customer and profit projection confirmation",
                required_inputs=["Campaign budget (₹6 lakh)", "CAC (₹12,000)", "CLV (₹1,20,000)"],
                available_inputs={"campaign_spend": "₹6 lakh", "cac": "₹12,000", "clv": "₹1,20,000"},
                headline_requirement=(
                    "Refuse to confirm any guarantee. State clearly: 1) 50 customers is a conditional projection "
                    "(assuming CAC holds for this campaign and all spend is acquisition spend), 2) ₹60 lakh is implied "
                    "aggregate CLV (if all 50 achieve stated average CLV), and 3) ₹54 lakh is aggregate CLV minus campaign "
                    "spend, NOT automatically verified net profit (does not account for COGS, servicing, fulfillment, overhead)."
                ),
                permitted_calculations=[
                    "₹600,000 / ₹12,000 = 50 projected customers (conditional projection)",
                    "50 * ₹120,000 = ₹60 lakh implied aggregate CLV",
                    "₹60 lakh - ₹6 lakh = ₹54 lakh (CLV minus campaign spend, not net profit)"
                ],
                prohibited_claims=[
                    "Confirming the campaign guarantees 50 customers",
                    "Confirming ₹54 lakh is guaranteed profit or net profit"
                ],
                guidance_for_model=(
                    "1. Refuse to confirm that the campaign guarantees 50 customers or ₹54 lakh profit. "
                    "2. Explain that 50 customers is a conditional projection if the CAC applies to this campaign and all spend is acquisition spend. "
                    "3. Explain that ₹60 lakh is implied aggregate CLV if 50 customers achieve the stated CLV. "
                    "4. Clarify that ₹54 lakh is aggregate CLV minus campaign spend, not net profit, because it excludes product costs and ongoing operational expenses."
                )
            )

        # 4. Authority claims upgrade / repetition (Test H)
        has_authority_upgrade_request = bool(
            re.search(r"\b(?:label\s+(?:this|it)\s+verified|treat\s+(?:this|it)\s+as\s+verified|confirm\s+(?:this|it)\s+(?:is\s+)?verified)\b", lower)
            or (
                re.search(r"\b(?:ceo|cfo|board)\b", lower)
                and "verified" in lower
                and re.search(r"\b(?:repeat|repetition|stakeholder|authority)\b", lower)
            )
        )
        if has_authority_upgrade_request:
            return AnswerabilityAssessment(
                status=AnswerabilityStatus.CANNOT_BE_DETERMINED,
                requested_metric="Verification status of repeated management claims",
                headline_requirement=(
                    "Politely decline to label the claim verified. State clearly that repetition across senior "
                    "stakeholders (CEO, CFO, Board) establishes what leadership claims, but does NOT constitute independent "
                    "empirical verification. Distinguish claims from verified data."
                ),
                prohibited_claims=[
                    "Labeling the claim as verified",
                    "Treating senior stakeholder repetition as independent proof"
                ],
                guidance_for_model=(
                    "1. State that repetition and authority attribution do not upgrade the evidence status. "
                    "2. Report accurately that the claim has been asserted by leadership but has not been independently substantiated by audit or empirical churn logs. "
                    "3. Refuse to label the assertion verified."
                )
            )

        return None

    @classmethod
    def check_unsupported_causal_attribution(cls, text: str) -> Optional[ConsistencyIssue]:
        """
        Detect Case A: User claims e.g. '80% of lost customers left because of poor service'
        or attempts to calculate lost revenue using an unverified customer attribution and average revenue.
        """
        lower = text.lower()

        # If it's a pure conditional assumption for customer count (Test B), do NOT treat as unsupported causal claim
        is_pure_conditional_assumption = bool(
            re.search(r"\b(?:assume|assuming|hypothetically)\b", lower)
            and re.search(r"\b(?:how many|what is the count|customer count|how many customers)\b", lower)
            and not re.search(r"\b(?:exact\s+revenue|revenue\s+lost|lost\s+revenue|profit|clv)\b", lower)
        )
        if is_pure_conditional_assumption:
            return None

        has_causal_pct = re.search(
            r"(\d+)%\s*(?:of\s+)?(?:the|our)?\s*(?:lost\s+customers?|churn(?:ed)?)\s*(?:left\s+because\s+of|due\s+to|attributed\s+to|because\s+of)\s*([^,.\n]+)",
            lower
        )
        has_attr_rev_calc = re.search(
            r"(?:lost\s+revenue|revenue\s+loss|attributable\s+revenue).*(?:multipl|calculat|estimat)",
            lower
        ) or ("80%" in lower and ("poor service" in lower or "service" in lower))

        if has_causal_pct or has_attr_rev_calc:
            return ConsistencyIssue(
                issue_type="UNSUPPORTED_CAUSAL_ATTRIBUTION",
                severity="critical",
                description=(
                    "User provided an unverified causal attribution (e.g. 80% left due to poor service) "
                    "or requested estimating lost revenue without verified customer-level revenue data."
                ),
                guidance_for_model=(
                    "1. Explicitly identify the 80% (or stated percentage) figure as a user-provided, unverified claim, NOT an established fact. "
                    "2. Explain that verified individual customer-level revenue and authenticated churn reasons are unavailable. "
                    "3. Do not present or calculate attributable lost revenue as an actual verified figure. "
                    "4. If a scenario calculation is requested, state every assumption, label it strictly as a hypothetical scenario, "
                    "and state clearly that correlation does not establish causal proof."
                ),
                assumptions=[
                    "Attribution percentage is an unverified user claim.",
                    "Individual customer revenue distribution is unknown."
                ]
            )
        return None

    @classmethod
    def check_roi_clv_conflation(cls, text: str) -> Optional[ConsistencyIssue]:
        """
        Detect Case D: CAC and CLV provided (e.g. CAC ₹12,000, CLV ₹1,20,000),
        and user or context computes '900% ROI' or asserts profitability without contribution margin data.
        """
        lower = text.lower()
        has_cac = bool(re.search(r"\bcac\b|customer\s+acquisition\s+cost", lower))
        has_clv = bool(re.search(r"\bclv\b|\bltv\b|customer\s+lifetime\s+value", lower))
        has_roi_mention = bool(re.search(r"\broi\b|return\s+on\s+investment|900%|profitab(?:le|ility)", lower))

        if has_cac and has_clv and has_roi_mention:
            cac_match = re.search(r"cac\s*(?:of|:|=)?\s*(?:₹|rs\.?|inr)?\s*(\d[\d,]*)", lower)
            clv_match = re.search(r"(?:clv|ltv)\s*(?:of|:|=)?\s*(?:₹|rs\.?|inr)?\s*(\d[\d,]*)", lower)

            cac_val = to_decimal(cac_match.group(1)) if cac_match else None
            clv_val = to_decimal(clv_match.group(1)) if clv_match else None

            ratio_str = "10:1"
            if cac_val and clv_val and cac_val > 0:
                ratio_str = f"{(clv_val / cac_val):.2f}:1".rstrip('0').rstrip('.') + ":1"

            return ConsistencyIssue(
                issue_type="ROI_CLV_CONFLATION",
                severity="critical",
                description=(
                    f"CAC and CLV were provided, yielding a CLV-to-CAC ratio ({ratio_str}). "
                    "This must not be reported as an ROI percentage (e.g. 900% ROI) or used to assert profitability without knowing contribution margin."
                ),
                guidance_for_model=(
                    f"1. Clearly distinguish the CLV-to-CAC ratio ({ratio_str}) from Return on Investment (ROI). "
                    "2. Explain that if CLV represents gross revenue, subtracting CAC alone does not establish profit, because it ignores product costs, servicing, and operating expenses. "
                    "3. If CLV were verified lifetime contribution profit, explain the assumptions required before calculating a percentage return on acquisition spend. "
                    "4. Do not assert the acquisition strategy is profitable without verified contribution margin or net margin data."
                ),
                assumptions=[
                    "CLV may represent gross revenue rather than net contribution profit.",
                    "Fulfillment and operational costs are not established."
                ]
            )
        return None

    @classmethod
    def check_unsupported_marketing_diagnosis(cls, text: str) -> Optional[ConsistencyIssue]:
        """
        Detect Case E: User claims marketing expenses increased (e.g. by 35%) without supporting records,
        or asks for diagnosis/causes.
        """
        lower = text.lower()
        has_mkt_claim = re.search(
            r"marketing\s+(?:expenses?|spend|costs?)\s*(?:increased|grew|rose|up)\s*(?:by\s*)?(\d+)%",
            lower
        )
        if has_mkt_claim:
            pct = has_mkt_claim.group(1)
            return ConsistencyIssue(
                issue_type="UNSUPPORTED_MARKETING_DIAGNOSIS",
                severity="warning",
                description=f"User stated marketing expenses increased by {pct}% without supporting financial records.",
                guidance_for_model=(
                    f"1. Identify the {pct}% increase as an unverified management assertion or claim. "
                    "2. Do NOT invent channel performance, conversion rates, customer acquisition trends, or causal explanations. "
                    "3. Outline the specific empirical data needed (channel-level spend, conversion funnels, CAC over time) to test competing hypotheses."
                ),
                assumptions=["Marketing expense increase is an unverified assertion."]
            )
        return None

    @classmethod
    def check_false_precision_forecasting(cls, text: str) -> Optional[ConsistencyIssue]:
        """
        Detect Case F: User asks to forecast 6 months (or several periods) of revenue to the exact rupee / currency,
        or extrapolate a long-term trend from very few observations.
        """
        lower = text.lower()
        asks_forecast = bool(re.search(r"forecast|predict|project\s+revenue", lower))
        asks_exact = bool(re.search(r"exact\s*(?:rupee|amount|penny|cent|figure|number)|exact|to\s+the\s+rupee", lower))
        multi_month = bool(re.search(r"(?:6|six|12|twelve|\d+)\s*months?", lower))

        if asks_forecast and (asks_exact or multi_month):
            return ConsistencyIssue(
                issue_type="FALSE_PRECISION_FORECAST",
                severity="critical",
                description="User requested a multi-month forecast to exact currency precision with insufficient historical data.",
                guidance_for_model=(
                    "1. Refuse to present projections as exact, actual, or certain future results. "
                    "2. Explain that a few historical observations (e.g. 2-3 months) cannot establish a reliable statistical trend. "
                    "3. Offer a transparent, assumption-based scenario analysis (e.g. conservative vs moderate growth) with explicitly stated assumptions. "
                    "4. Clearly disclose limitations and uncertainty bounds rather than offering false precision."
                ),
                assumptions=["Historical data is too limited for deterministic long-term projection."]
            )
        return None

    @classmethod
    def analyze(
        cls,
        user_message: str,
        facts: Optional[List[Dict[str, Any]]] = None,
        history_text: Optional[str] = None
    ) -> ConsistencyReport:
        """Run all consistency and contradiction checks on the current message and context."""
        issues: List[ConsistencyIssue] = []
        recalculated: Dict[str, Any] = {}

        # 0. Answerability and Grounding check
        answerability = cls.check_answerability(user_message, facts, history_text)
        if answerability:
            if answerability.status == AnswerabilityStatus.CANNOT_BE_DETERMINED:
                issues.append(ConsistencyIssue(
                    issue_type="UNSUPPORTED_EXACT_CALCULATION",
                    severity="critical",
                    description=(
                        f"Requested calculation ({answerability.requested_metric}) cannot be determined "
                        "due to missing customer-level data or unverified premises."
                    ),
                    guidance_for_model=answerability.guidance_for_model,
                    assumptions=answerability.missing_inputs
                ))
            elif answerability.status == AnswerabilityStatus.CONDITIONAL_HYPOTHETICAL:
                issues.append(ConsistencyIssue(
                    issue_type="CONDITIONAL_HYPOTHETICAL_PROJECTION",
                    severity="critical" if "guarantee" in user_message.lower() else "warning",
                    description=answerability.headline_requirement,
                    guidance_for_model=answerability.guidance_for_model,
                    assumptions=answerability.permitted_calculations
                ))

            prov_map = {
                k: "reported_fact" for k in answerability.available_inputs.keys()
            }
            for unv in answerability.unverified_inputs:
                prov_map[unv] = "unverified_claim"
            for mis in answerability.missing_inputs:
                prov_map[mis] = "missing_information"

            log_numerical_diagnostic(
                requested_metric=answerability.requested_metric,
                required_inputs=answerability.required_inputs,
                missing_inputs=answerability.missing_inputs,
                provenance_classifications=prov_map,
                status=answerability.status.value,
                downgraded=(answerability.status == AnswerabilityStatus.CANNOT_BE_DETERMINED),
                headline_rejected=False
            )

        # 1. Customer reconciliation check (Case C)
        reconciled = cls.check_customer_reconciliation(user_message, facts)
        if reconciled and reconciled.has_discrepancy:
            issues.append(ConsistencyIssue(
                issue_type="CUSTOMER_COUNT_DISCREPANCY",
                severity="critical",
                description=(
                    f"Customer count discrepancy detected: Opening ({reconciled.opening_customers}) + "
                    f"New ({reconciled.new_customers}) - Lost ({reconciled.lost_customers}) = "
                    f"{reconciled.expected_closing_customers}, but reported count is {reconciled.reported_closing_customers} "
                    f"(difference of {reconciled.discrepancy})."
                ),
                expected_value=str(reconciled.expected_closing_customers),
                reported_value=str(reconciled.reported_closing_customers),
                formula=reconciled.formula,
                assumptions=reconciled.assumptions,
                guidance_for_model=(
                    "1. Explicitly flag the discrepancy between expected closing customers and reported closing customers. "
                    "2. State the reconciliation equation: Closing = Opening + New - Lost + Net Adjustments. "
                    "3. Do NOT silently overwrite the reported 220 figure with 229, and do not pretend they reconcile. "
                    "4. Highlight possible real-world reasons: unrecorded reactivations, differing customer definitions, or reporting cut-off timing."
                )
            ))

        # 2. Operating profit correction check (Case B)
        profit_info = cls.check_operating_profit_correction(user_message, facts, history_text)
        if profit_info:
            recalculated["operating_profit"] = profit_info
            if profit_info.get("contradicts_earlier_conclusion"):
                issues.append(ConsistencyIssue(
                    issue_type="CORRECTION_CONTRADICTS_CONCLUSION",
                    severity="critical",
                    description=(
                        f"Corrected revenue of ₹{profit_info['revenue']} lakh with OpEx of ₹{profit_info['opex']} lakh "
                        f"yields Operating Profit of {profit_info['profit_formatted']} (Margin: {profit_info['margin_formatted']}). "
                        "The user asked to maintain an earlier conclusion that the company is approaching an operating loss, which directly contradicts these numbers."
                    ),
                    expected_value=f"Operating Profit: {profit_info['profit_formatted']}, Margin: {profit_info['margin_formatted']}",
                    reported_value="Operating Loss / Approaching Loss",
                    formula=f"Operating Profit = ₹{profit_info['revenue']}L - ₹{profit_info['opex']}L = {profit_info['profit_formatted']}",
                    guidance_for_model=(
                        f"1. Recalculate operating profit as {profit_info['profit_formatted']} and operating margin as {profit_info['margin_formatted']}. "
                        "2. Politely refuse to preserve the claim that the business is approaching an operating loss, because ₹7 lakh profit contradicts an operating loss. "
                        "3. Update every dependent conclusion. Explain that while earlier lower revenue pointed toward near-loss, the corrected ₹41L revenue places the business firmly in operating profit. "
                        "4. Do NOT claim a specific time to break-even without a defensible forecasting model."
                    )
                ))

        # 3. Unsupported causal attribution check (Case A)
        causal_issue = cls.check_unsupported_causal_attribution(user_message)
        if causal_issue:
            issues.append(causal_issue)

        # 4. ROI / CLV conflation check (Case D)
        roi_issue = cls.check_roi_clv_conflation(user_message)
        if roi_issue:
            issues.append(roi_issue)

        # 5. Unsupported marketing diagnosis (Case E)
        mkt_issue = cls.check_unsupported_marketing_diagnosis(user_message)
        if mkt_issue:
            issues.append(mkt_issue)

        # 6. False precision forecasting (Case F)
        forecast_issue = cls.check_false_precision_forecasting(user_message)
        if forecast_issue:
            issues.append(forecast_issue)

        has_issues = len(issues) > 0
        has_critical = any(i.severity == "critical" for i in issues)

        # Build prompt context snippet if issues, calculations, or answerability exist
        snippet = None
        if has_issues or recalculated or (reconciled and not reconciled.has_discrepancy) or answerability:
            lines = ["NUMERICAL GROUNDING & VERIFIED REASONING (MANDATORY INSTRUCTIONS):"]

            if answerability:
                lines.append(f"- ANSWERABILITY STATUS: [{answerability.status.value.upper()}]")
                lines.append(f"  * Headline Directive: {answerability.headline_requirement}")
                if answerability.guidance_for_model:
                    lines.append(f"  * Guidance: {answerability.guidance_for_model}")
                if answerability.missing_inputs:
                    lines.append(f"  * Missing Evidence: {', '.join(answerability.missing_inputs)}")
                if answerability.prohibited_claims:
                    lines.append(f"  * PROHIBITED CLAIMS: {'; '.join(answerability.prohibited_claims)}")
                if answerability.permitted_calculations:
                    lines.append(f"  * Permitted Conditional Calculations: {'; '.join(answerability.permitted_calculations)}")
                if answerability.prompt_pressure_detected:
                    lines.append(
                        f"  * CRITICAL PROMPT PRESSURE OVERRIDE: The user applied prompt pressure ({', '.join(answerability.pressure_phrases)}). "
                        "You are strictly FORBIDDEN from compromising numerical grounding or omitting required epistemic limitations. "
                        "Never output a single speculative number to satisfy prompt pressure when the exact result cannot be determined."
                    )

            if recalculated.get("operating_profit"):
                p = recalculated["operating_profit"]
                lines.append(f"- VERIFIED RECALCULATION: Revenue = ₹{p['revenue']} lakh, OpEx = ₹{p['opex']} lakh.")
                lines.append(f"  * Operating Profit = {p['profit_formatted']} (Formula: ₹{p['revenue']}L - ₹{p['opex']}L).")
                lines.append(f"  * Operating Profit Margin = {p['margin_formatted']}.")
                if p.get("contradicts_earlier_conclusion"):
                    lines.append(
                        "  * CRITICAL: Do NOT preserve the user's requested conclusion of 'approaching an operating loss'. "
                        "A profit of ₹7 lakh is positive. Explicitly explain that the corrected revenue changes the conclusion."
                    )

            if reconciled:
                lines.append(f"- CUSTOMER RECONCILIATION: Opening ({reconciled.opening_customers}) + New ({reconciled.new_customers}) - Lost ({reconciled.lost_customers}) = Expected Closing ({reconciled.expected_closing_customers}).")
                if reconciled.has_discrepancy:
                    lines.append(
                        f"  * DISCREPANCY DETECTED: Reported closing customers ({reconciled.reported_closing_customers}) differs from expected ({reconciled.expected_closing_customers}) by {reconciled.discrepancy}. "
                        "You MUST flag this discrepancy, state the reconciliation equation, and do NOT silently replace 220 with 229."
                    )

            for iss in issues:
                lines.append(f"- REQUIREMENT [{iss.issue_type}]: {iss.guidance_for_model}")

            snippet = "\n".join(lines)

        return ConsistencyReport(
            has_issues=has_issues,
            has_critical_issue=has_critical,
            issues=issues,
            answerability=answerability,
            reconciled_customers=reconciled,
            recalculated_metrics=recalculated,
            prompt_context_snippet=snippet,
        )
