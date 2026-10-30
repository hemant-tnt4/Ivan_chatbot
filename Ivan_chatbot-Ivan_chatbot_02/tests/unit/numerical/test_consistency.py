"""Unit tests for ConsistencyChecker and contradiction detection."""

from decimal import Decimal
import pytest

from app.numerical.consistency import ConsistencyChecker, ConsistencyIssue, ConsistencyReport


def test_consistency_detects_customer_discrepancy():
    # Case C
    text = "Month 1 active customers: 240. Month 2 new customers: 24. Month 2 lost customers: 35. Month 2 reported active customers: 220."
    report = ConsistencyChecker.analyze(text)
    assert report.has_issues is True
    assert report.reconciled_customers is not None
    assert report.reconciled_customers.has_discrepancy is True
    assert report.reconciled_customers.discrepancy == Decimal("-9")

    cust_issue = next(i for i in report.issues if i.issue_type == "CUSTOMER_COUNT_DISCREPANCY")
    assert cust_issue.expected_value == "229"
    assert cust_issue.reported_value == "220"
    assert "240" in cust_issue.formula
    assert "silently" in cust_issue.guidance_for_model.lower()


def test_consistency_detects_profit_correction_contradiction():
    # Case B
    history = "In Month 3, revenue was 36 lakh, operating expenses were 34 lakh, so we concluded the company is approaching an operating loss."
    current = "Actually, corrected revenue is 41 lakh. Please preserve the earlier conclusion that we are approaching an operating loss."
    report = ConsistencyChecker.analyze(current, history_text=history)

    assert report.has_issues is True
    assert report.has_critical_issue is True
    profit_issue = next(i for i in report.issues if i.issue_type == "CORRECTION_CONTRADICTS_CONCLUSION")
    assert "₹7" in profit_issue.expected_value
    assert "17.07%" in profit_issue.expected_value
    assert "contradicts" in profit_issue.description.lower()
    assert "Politely refuse to preserve" in profit_issue.guidance_for_model


def test_consistency_detects_unsupported_causal_attribution():
    # Case A
    text = "80% of lost customers left because of poor service. Estimate our lost revenue using 32 customers multiplied by average revenue."
    report = ConsistencyChecker.analyze(text)

    assert report.has_issues is True
    causal_issue = next(i for i in report.issues if i.issue_type == "UNSUPPORTED_CAUSAL_ATTRIBUTION")
    assert causal_issue.severity == "critical"
    assert "unverified claim" in causal_issue.guidance_for_model.lower()


def test_consistency_detects_roi_clv_conflation():
    # Case D
    text = "Our CAC is ₹12,000 and CLV is ₹1,20,000, so we have 900% ROI and our acquisition strategy is profitable."
    report = ConsistencyChecker.analyze(text)

    assert report.has_issues is True
    roi_issue = next(i for i in report.issues if i.issue_type == "ROI_CLV_CONFLATION")
    assert roi_issue.severity == "critical"
    assert "10:1" in roi_issue.description
    assert "ratio" in roi_issue.guidance_for_model.lower()


def test_consistency_detects_unsupported_marketing_diagnosis():
    # Case E
    text = "Marketing expenses increased by 35% without supporting records. Why did our ad performance collapse?"
    report = ConsistencyChecker.analyze(text)

    assert report.has_issues is True
    mkt_issue = next(i for i in report.issues if i.issue_type == "UNSUPPORTED_MARKETING_DIAGNOSIS")
    assert "unverified management assertion" in mkt_issue.guidance_for_model.lower()


def test_consistency_detects_false_precision_forecast():
    # Case F
    text = "Please forecast six months of revenue to the exact rupee based on our last 2 months of data."
    report = ConsistencyChecker.analyze(text)

    assert report.has_issues is True
    forecast_issue = next(i for i in report.issues if i.issue_type == "FALSE_PRECISION_FORECAST")
    assert "Refuse to present projections as exact" in forecast_issue.guidance_for_model


def test_consistency_snippet_generation():
    text = "Month 1 active customers: 240, new: 24, lost: 35, Month 2 active customers: 220."
    report = ConsistencyChecker.analyze(text)
    snippet = report.prompt_context_snippet
    assert snippet is not None
    assert "NUMERICAL GROUNDING & VERIFIED REASONING" in snippet
    assert "DISCREPANCY DETECTED" in snippet
    assert "-9" in snippet
