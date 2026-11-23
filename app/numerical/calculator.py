"""Deterministic financial calculations using Decimal arithmetic for Ivan.

Ensures:
- Decimal precision for financial values without floating point errors.
- Explicit formula tracking and input recording.
- Safe handling of division by zero, missing inputs, and unit mismatches.
- Strict distinction between ratios (e.g. CLV:CAC) and ROI percentages.
- Detection of customer reconciliation discrepancies.
- Prevention of false precision in forecasting.
"""

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ConfigDict

from app.numerical.provenance import (
    DataClassification,
    NumericalProvenance,
    NumericalValue,
)


class CalculationResult(BaseModel):
    """Result of a deterministic financial or operational calculation."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    metric_name: str
    value: Optional[Decimal] = None
    formatted_value: str
    unit: Optional[str] = None
    currency: Optional[str] = None
    formula: str
    input_values: Dict[str, Any]
    classification: DataClassification = DataClassification.DERIVED_VALUE
    verification_status: str = "calculated"
    assumptions: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    is_valid: bool = True
    error_message: Optional[str] = None


class CustomerReconciliationResult(BaseModel):
    """Result of reconciling customer counts between periods."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    opening_customers: Decimal
    new_customers: Decimal
    lost_customers: Decimal
    reported_closing_customers: Decimal
    adjustments: Optional[Decimal] = None
    expected_closing_customers: Decimal
    discrepancy: Decimal  # reported - expected
    has_discrepancy: bool
    formula: str
    explanation: str
    assumptions: List[str] = Field(default_factory=list)


class MetricAnalysisResult(BaseModel):
    """Result of analyzing CAC, CLV, and ROI metrics."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    cac: Decimal
    clv: Decimal
    clv_to_cac_ratio: Decimal
    ratio_formatted: str
    is_clv_contribution_profit: bool
    roi_percentage: Optional[Decimal] = None
    roi_formatted: Optional[str] = None
    is_profitability_established: bool
    reasoning: str
    warnings: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)


class ForecastFeasibilityResult(BaseModel):
    """Assessment of whether a requested forecast is methodologically sound or false precision."""
    is_feasible: bool
    is_false_precision: bool
    data_points_available: int
    requested_horizon_months: int
    reasoning: str
    recommendations: List[str] = Field(default_factory=list)


def to_decimal(val: Any) -> Optional[Decimal]:
    """Safely convert float, int, str, or Decimal to Decimal."""
    if val is None:
        return None
    if isinstance(val, Decimal):
        return val
    try:
        # Strip currency symbols, commas, spaces
        clean_str = str(val).replace(",", "").replace("₹", "").replace("$", "").replace("£", "").replace("€", "").strip()
        if not clean_str:
            return None
        return Decimal(clean_str)
    except (InvalidOperation, ValueError):
        return None


class FinancialCalculator:
    """Deterministic calculation layer for financial, customer, and marketing metrics."""

    @staticmethod
    def calculate_difference(
        minuend: Decimal,
        subtrahend: Decimal,
        metric_name: str = "Difference",
        currency: Optional[str] = None,
        unit: Optional[str] = None
    ) -> CalculationResult:
        """Calculate minuend - subtrahend."""
        diff = minuend - subtrahend
        fmt = f"{currency or ''}{diff:,.2f}".rstrip('0').rstrip('.')
        if unit:
            fmt += f" {unit}"
        return CalculationResult(
            metric_name=metric_name,
            value=diff,
            formatted_value=fmt,
            unit=unit,
            currency=currency,
            formula=f"{minuend} - {subtrahend} = {diff}",
            input_values={"minuend": str(minuend), "subtrahend": str(subtrahend)},
        )

    @staticmethod
    def calculate_percentage_change(
        original: Decimal,
        new: Decimal,
        metric_name: str = "Percentage Change"
    ) -> CalculationResult:
        """Calculate percentage change from original to new: ((new - original) / original) * 100."""
        if original == Decimal("0"):
            return CalculationResult(
                metric_name=metric_name,
                value=None,
                formatted_value="Undefined (division by zero)",
                formula=f"(({new} - {original}) / {original}) * 100",
                input_values={"original": str(original), "new": str(new)},
                is_valid=False,
                error_message="Cannot calculate percentage change when original value is zero.",
            )

        pct = ((new - original) / abs(original)) * Decimal("100")
        pct_rounded = pct.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        sign = "+" if pct > 0 else ""
        fmt = f"{sign}{pct_rounded}%"

        return CalculationResult(
            metric_name=metric_name,
            value=pct,
            formatted_value=fmt,
            unit="%",
            formula=f"(({new} - {original}) / |{original}|) * 100 = {fmt}",
            input_values={"original": str(original), "new": str(new)},
        )

    @staticmethod
    def calculate_operating_profit(
        revenue: Decimal,
        operating_expenses: Decimal,
        currency: str = "₹",
        unit: Optional[str] = None
    ) -> CalculationResult:
        """Calculate Operating Profit = Revenue - Operating Expenses."""
        profit = revenue - operating_expenses
        profit_fmt = f"{currency}{profit:,.2f}".rstrip('0').rstrip('.')
        if unit:
            profit_fmt += f" {unit}"

        assumptions = []
        if profit > 0:
            status_desc = "profitable operations"
        elif profit < 0:
            status_desc = "operating loss"
        else:
            status_desc = "operating break-even"

        return CalculationResult(
            metric_name="Operating Profit",
            value=profit,
            formatted_value=profit_fmt,
            currency=currency,
            unit=unit,
            formula=f"Operating Profit = Revenue ({currency}{revenue}) - Operating Expenses ({currency}{operating_expenses}) = {profit_fmt}",
            input_values={"revenue": str(revenue), "operating_expenses": str(operating_expenses)},
            assumptions=assumptions,
            limitations=[f"Current operating status indicates {status_desc}."],
        )

    @staticmethod
    def calculate_operating_margin(
        revenue: Decimal,
        operating_profit: Decimal
    ) -> CalculationResult:
        """Calculate Operating Profit Margin = (Operating Profit / Revenue) * 100%."""
        if revenue <= Decimal("0"):
            return CalculationResult(
                metric_name="Operating Profit Margin",
                value=None,
                formatted_value="Undefined (zero or negative revenue)",
                formula="(Operating Profit / Revenue) * 100",
                input_values={"revenue": str(revenue), "operating_profit": str(operating_profit)},
                is_valid=False,
                error_message="Revenue must be strictly positive to calculate operating margin.",
            )

        margin = (operating_profit / revenue) * Decimal("100")
        margin_rounded = margin.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        fmt = f"{margin_rounded}%"

        return CalculationResult(
            metric_name="Operating Profit Margin",
            value=margin,
            formatted_value=fmt,
            unit="%",
            formula=f"Operating Profit Margin = ({operating_profit} / {revenue}) * 100% = {fmt}",
            input_values={"revenue": str(revenue), "operating_profit": str(operating_profit)},
        )

    @staticmethod
    def calculate_revenue_per_customer(
        revenue: Decimal,
        customer_count: Decimal,
        currency: str = "₹",
        population_description: str = "active customer population"
    ) -> CalculationResult:
        """Calculate Average Revenue Per Customer = Revenue / Customer Count."""
        if customer_count <= Decimal("0"):
            return CalculationResult(
                metric_name="Revenue per Customer",
                value=None,
                formatted_value="Undefined (customer count must be positive)",
                formula="Revenue / Customer Count",
                input_values={"revenue": str(revenue), "customer_count": str(customer_count)},
                is_valid=False,
                error_message="Customer count must be strictly greater than zero.",
            )

        arpu = revenue / customer_count
        arpu_rounded = arpu.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        fmt = f"{currency}{arpu_rounded:,.2f}".rstrip('0').rstrip('.')

        return CalculationResult(
            metric_name="Revenue per Customer",
            value=arpu,
            formatted_value=fmt,
            currency=currency,
            formula=f"Revenue per Customer = {currency}{revenue} / {customer_count} ({population_description}) = {fmt}",
            input_values={"revenue": str(revenue), "customer_count": str(customer_count)},
            assumptions=[f"Assumes uniform distribution across {population_description}."],
            limitations=[
                "Average does not reflect individual customer tier variation.",
                "Cannot be multiplied by lost customers unless lost customers are verified to represent this exact average.",
            ],
        )

    @staticmethod
    def reconcile_customers(
        opening_customers: Decimal,
        new_customers: Decimal,
        lost_customers: Decimal,
        reported_closing_customers: Decimal,
        adjustments: Optional[Decimal] = None
    ) -> CustomerReconciliationResult:
        """
        Reconcile customer counts:
        Expected Closing = Opening + New - Lost + Other net adjustments.
        Detects discrepancies between reported closing count and expected count.
        """
        adj = adjustments if adjustments is not None else Decimal("0")
        expected_closing = opening_customers + new_customers - lost_customers + adj
        discrepancy = reported_closing_customers - expected_closing
        has_discrepancy = (discrepancy != Decimal("0"))

        formula_str = (
            f"Expected Closing ({expected_closing}) = Opening ({opening_customers}) "
            f"+ New ({new_customers}) - Lost ({lost_customers})"
        )
        if adjustments is not None:
            formula_str += f" + Adjustments ({adjustments})"

        assumptions = [
            "Assumes Opening, New, Lost, and Closing customer counts cover identical measurement periods.",
            "Assumes customer count definitions are mutually exclusive and consistent.",
        ]
        if adjustments is None:
            assumptions.append("Assumes other net adjustments (reactivations, plan migrations, reporting timing) are zero unless reported.")

        if has_discrepancy:
            explanation = (
                f"Discrepancy detected: The reported closing count ({reported_closing_customers}) "
                f"does not match the reconciled count ({expected_closing}), resulting in an unexplained difference of {discrepancy}. "
                "Possible causes include unrecorded reactivations, timing differences, or differing customer definitions."
            )
        else:
            explanation = "Customer counts reconcile perfectly without discrepancies."

        return CustomerReconciliationResult(
            opening_customers=opening_customers,
            new_customers=new_customers,
            lost_customers=lost_customers,
            reported_closing_customers=reported_closing_customers,
            adjustments=adjustments,
            expected_closing_customers=expected_closing,
            discrepancy=discrepancy,
            has_discrepancy=has_discrepancy,
            formula=formula_str,
            explanation=explanation,
            assumptions=assumptions,
        )

    @staticmethod
    def analyze_clv_and_cac(
        clv: Decimal,
        cac: Decimal,
        is_clv_contribution_profit: bool = False,
        contribution_margin_pct: Optional[Decimal] = None
    ) -> MetricAnalysisResult:
        """
        Analyze CAC and CLV relationship.
        - Computes CLV:CAC ratio.
        - Clarifies that CLV:CAC ratio is NOT ROI.
        - Explains that if CLV is gross revenue, subtracting CAC alone does not establish profit.
        """
        if cac <= Decimal("0"):
            raise ValueError("CAC must be strictly positive to calculate CLV-to-CAC ratio.")

        ratio = (clv / cac).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        ratio_str = f"{ratio}:1"

        warnings = []
        assumptions = []
        roi_pct: Optional[Decimal] = None
        roi_formatted: Optional[str] = None
        is_profitable = False

        if not is_clv_contribution_profit and contribution_margin_pct is None:
            warnings.append(
                "CLV appears to be a gross revenue or unverified figure. "
                "Subtracting CAC from gross revenue CLV does NOT establish net profit because it ignores COGS, servicing costs, and overhead."
            )
            warnings.append(
                f"The CLV-to-CAC ratio of {ratio_str} is a multiple, NOT an ROI of {int((ratio - 1) * 100)}%."
            )
            reasoning = (
                f"While the CLV-to-CAC ratio is {ratio_str}, profitability cannot be asserted because CLV is not established "
                "as a lifetime contribution-profit figure. Without knowing gross margins and fulfillment costs, acquisition profitability remains unverified."
            )
            assumptions.append("Requires verified gross margin or net contribution profit data to determine actual profitability.")
        else:
            # Contribution profit is established
            if contribution_margin_pct is not None:
                contrib_profit = clv * (contribution_margin_pct / Decimal("100"))
                assumptions.append(f"Derived contribution profit using stated contribution margin of {contribution_margin_pct}%.")
            else:
                contrib_profit = clv
                assumptions.append("CLV is explicitly established as net lifetime contribution profit.")

            roi_pct = ((contrib_profit - cac) / cac) * Decimal("100")
            roi_pct_rounded = roi_pct.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            roi_formatted = f"{roi_pct_rounded}%"
            is_profitable = (roi_pct > Decimal("0"))

            reasoning = (
                f"Based on net contribution profit of {contrib_profit:,.2f} and CAC of {cac:,.2f}, "
                f"the acquisition ROI is {roi_formatted} (CLV:CAC ratio is {ratio_str})."
            )

        return MetricAnalysisResult(
            cac=cac,
            clv=clv,
            clv_to_cac_ratio=ratio,
            ratio_formatted=ratio_str,
            is_clv_contribution_profit=is_clv_contribution_profit,
            roi_percentage=roi_pct,
            roi_formatted=roi_formatted,
            is_profitability_established=is_profitable,
            reasoning=reasoning,
            warnings=warnings,
            assumptions=assumptions,
        )

    @staticmethod
    def evaluate_forecast_request(
        requested_horizon_months: int,
        data_points_available: int,
        requires_exact_precision: bool = False
    ) -> ForecastFeasibilityResult:
        """
        Evaluate if a requested forecast violates methodological standards (false precision, insufficient data).
        """
        is_false_precision = requires_exact_precision or (data_points_available < 6 and requested_horizon_months >= 3)
        is_feasible = (data_points_available >= 6 and not requires_exact_precision)

        recommendations = []
        if is_false_precision:
            recommendations.append("Refuse to misrepresent estimates as actual or exact future results.")
            recommendations.append("Provide a transparent, assumption-based scenario analysis rather than a single exact rupee point forecast.")
            recommendations.append(
                f"Explain that {data_points_available} historical observations are insufficient to establish a reliable long-term statistical trend."
            )
            recommendations.append("Avoid false precision by disclosing uncertainty bounds, sensitivity factors, and transparent assumptions.")

        reasoning = (
            f"Forecasting {requested_horizon_months} months with only {data_points_available} observations "
            + ("to exact currency precision " if requires_exact_precision else "")
            + "suffers from false precision. Sound financial analysis requires transparent assumptions, scenario ranges, and uncertainty disclosure."
        )

        return ForecastFeasibilityResult(
            is_feasible=is_feasible,
            is_false_precision=is_false_precision,
            data_points_available=data_points_available,
            requested_horizon_months=requested_horizon_months,
            reasoning=reasoning,
            recommendations=recommendations,
        )

    @staticmethod
    def calculate_conditional_customer_count(
        total_customers: Decimal,
        percentage: Decimal,
        condition_description: str = "attributed condition"
    ) -> CalculationResult:
        """Calculate conditional customer count = total_customers * (percentage / 100)."""
        count = total_customers * (percentage / Decimal("100"))
        count_rounded = count.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        fmt = f"{count_rounded} customers"
        return CalculationResult(
            metric_name="Conditional Customer Count",
            value=count_rounded,
            formatted_value=fmt,
            unit="customers",
            formula=f"{percentage}% of {total_customers} = {fmt}",
            input_values={"total_customers": str(total_customers), "percentage": str(percentage)},
            classification=DataClassification.DERIVED_VALUE,
            assumptions=[f"Assumes {percentage}% applies to {total_customers} as a hypothetical premise."],
            limitations=["Conditional calculation does not independently verify the underlying premise."],
        )

    @staticmethod
    def project_campaign(
        campaign_spend: Decimal,
        cac: Decimal,
        clv: Decimal,
        currency: str = "₹"
    ) -> Dict[str, Any]:
        """
        Model campaign acquisition projection:
        - Projected customers = spend / cac (conditional projection).
        - Implied aggregate CLV = projected_customers * clv.
        - Aggregate CLV minus spend = implied_aggregate_clv - spend.
        Important: This is a conditional projection, NOT a guarantee, and aggregate CLV minus spend is NOT net profit.
        """
        if cac <= Decimal("0"):
            raise ValueError("CAC must be strictly positive for campaign projection.")

        proj_customers = (campaign_spend / cac).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        aggregate_clv = proj_customers * clv
        clv_minus_spend = aggregate_clv - campaign_spend

        return {
            "campaign_spend": campaign_spend,
            "cac": cac,
            "clv": clv,
            "projected_customers": proj_customers,
            "aggregate_clv": aggregate_clv,
            "clv_minus_spend": clv_minus_spend,
            "is_guaranteed": False,
            "is_net_profit": False,
            "explanation": (
                f"{proj_customers} customers is a conditional projection assuming CAC applies to this campaign "
                f"and all spend is acquisition spend. {currency}{aggregate_clv:,.2f} is implied aggregate CLV if all "
                f"{proj_customers} achieve the stated average CLV. {currency}{clv_minus_spend:,.2f} is CLV minus "
                "campaign spend, NOT automatically verified net profit."
            )
        }
