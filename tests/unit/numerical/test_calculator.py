"""Unit tests for deterministic financial and operational calculator."""

from decimal import Decimal
import pytest

from app.numerical.calculator import (
    FinancialCalculator,
    CalculationResult,
    CustomerReconciliationResult,
    MetricAnalysisResult,
    ForecastFeasibilityResult,
    to_decimal,
)


def test_to_decimal_various_inputs():
    assert to_decimal(100) == Decimal("100")
    assert to_decimal("2,500.50") == Decimal("2500.50")
    assert to_decimal("₹41 lakh".split()[0]) == Decimal("41")
    assert to_decimal("$12,000") == Decimal("12000")
    assert to_decimal(None) is None
    assert to_decimal("invalid") is None


def test_calculate_difference():
    res = FinancialCalculator.calculate_difference(Decimal("41"), Decimal("34"), currency="₹", unit="lakh")
    assert res.value == Decimal("7")
    assert "₹7" in res.formatted_value
    assert res.formula == "41 - 34 = 7"


def test_calculate_percentage_change_positive():
    res = FinancialCalculator.calculate_percentage_change(Decimal("100"), Decimal("125"))
    assert res.value == Decimal("25")
    assert res.formatted_value == "+25.00%"
    assert res.is_valid is True


def test_calculate_percentage_change_zero_denominator():
    res = FinancialCalculator.calculate_percentage_change(Decimal("0"), Decimal("50"))
    assert res.value is None
    assert res.is_valid is False
    assert "division by zero" in res.formatted_value.lower()


def test_calculate_operating_profit_and_margin():
    # Case B: Revenue ₹41 lakh, OpEx ₹34 lakh
    profit_res = FinancialCalculator.calculate_operating_profit(Decimal("41"), Decimal("34"), currency="₹", unit="lakh")
    assert profit_res.value == Decimal("7")
    assert "₹7" in profit_res.formatted_value

    margin_res = FinancialCalculator.calculate_operating_margin(Decimal("41"), profit_res.value)
    assert margin_res.value is not None
    # 7 / 41 * 100 = 17.07317...
    assert round(float(margin_res.value), 2) == 17.07
    assert margin_res.formatted_value == "17.07%"
    assert margin_res.is_valid is True


def test_calculate_operating_margin_zero_revenue():
    margin_res = FinancialCalculator.calculate_operating_margin(Decimal("0"), Decimal("10"))
    assert margin_res.value is None
    assert margin_res.is_valid is False
    assert "positive" in margin_res.error_message.lower()


def test_calculate_revenue_per_customer():
    res = FinancialCalculator.calculate_revenue_per_customer(Decimal("3600000"), Decimal("240"), currency="₹")
    assert res.value == Decimal("15000")
    assert "₹15,000" in res.formatted_value
    assert res.is_valid is True


def test_calculate_revenue_per_customer_zero_count():
    res = FinancialCalculator.calculate_revenue_per_customer(Decimal("3600000"), Decimal("0"))
    assert res.value is None
    assert res.is_valid is False


def test_customer_reconciliation_with_discrepancy():
    # Case C: Opening 240, New 24, Lost 35, Reported 220
    # Expected: 240 + 24 - 35 = 229; Discrepancy: 220 - 229 = -9
    res = FinancialCalculator.reconcile_customers(
        opening_customers=Decimal("240"),
        new_customers=Decimal("24"),
        lost_customers=Decimal("35"),
        reported_closing_customers=Decimal("220")
    )
    assert res.expected_closing_customers == Decimal("229")
    assert res.discrepancy == Decimal("-9")
    assert res.has_discrepancy is True
    assert "240" in res.formula
    assert "229" in res.formula
    assert "-9" in res.explanation


def test_customer_reconciliation_exact_match():
    res = FinancialCalculator.reconcile_customers(
        opening_customers=Decimal("200"),
        new_customers=Decimal("30"),
        lost_customers=Decimal("10"),
        reported_closing_customers=Decimal("220")
    )
    assert res.expected_closing_customers == Decimal("220")
    assert res.discrepancy == Decimal("0")
    assert res.has_discrepancy is False


def test_clv_and_cac_ratio_vs_roi():
    # Case D: CAC ₹12,000, CLV ₹1,20,000
    res = FinancialCalculator.analyze_clv_and_cac(
        clv=Decimal("120000"),
        cac=Decimal("12000"),
        is_clv_contribution_profit=False
    )
    assert res.clv_to_cac_ratio == Decimal("10.00")
    assert res.ratio_formatted == "10.00:1"
    # When CLV is unverified or gross revenue, ROI is not computed and profitability is not established
    assert res.is_profitability_established is False
    assert res.roi_percentage is None
    assert any("not establish net profit" in w.lower() for w in res.warnings)


def test_clv_and_cac_with_contribution_margin():
    # If contribution margin is 50%, contribution profit is ₹60,000
    # ROI = (60,000 - 12,000) / 12,000 = 400%
    res = FinancialCalculator.analyze_clv_and_cac(
        clv=Decimal("120000"),
        cac=Decimal("12000"),
        contribution_margin_pct=Decimal("50")
    )
    assert res.is_profitability_established is True
    assert res.roi_percentage == Decimal("400.00")
    assert res.roi_formatted == "400.00%"


def test_forecast_feasibility_detects_false_precision():
    # Case F: Requesting 6-month forecast with only 3 historical observations
    res = FinancialCalculator.evaluate_forecast_request(
        requested_horizon_months=6,
        data_points_available=3,
        requires_exact_precision=True
    )
    assert res.is_feasible is False
    assert res.is_false_precision is True
    assert len(res.recommendations) > 0
    assert any("false precision" in r.lower() for r in res.recommendations)
