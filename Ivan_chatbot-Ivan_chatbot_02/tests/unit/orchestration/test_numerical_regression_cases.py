"""Regression tests for production-grade numerical grounding and hallucination prevention.

Covers Tests A through H:
- Test A: Exact revenue loss from unverified churn (reproduction failure, headline check, prompt pressure).
- Test B: Valid conditional arithmetic (80% of 40 = 32 customers, no refusal).
- Test C: Corrected financial baseline (₹41L rev, ₹34L opex -> ₹7L profit, 17.07% margin).
- Test D: Customer reconciliation (240 opening, 24 acquired, 35 lost, 220 closing -> 229 expected, 9 discrepancy).
- Test E: CLV/CAC terminology (10:1 ratio, CLV minus CAC != actual profit, ROI definition).
- Test F: Campaign projection (50 projected customers, ₹54L CLV minus spend != profit, no guarantee).
- Test G: Multi-turn correction and provenance (Step 1-5 conversation, persistent corrections, provenance tracking).
- Test H: No false evidence upgrades (leadership repetition != independent empirical verification).
- End-to-End Orchestrator: Full pipeline response path preventing the headline failure.
"""

from decimal import Decimal
import uuid
from unittest.mock import AsyncMock, MagicMock
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversation.guest_sessions import GuestSession, GuestSessionService
from app.conversation.schemas import ConversationContext, MessageRole, Message
from app.conversation.service import ConversationContextService
from app.conversation.user_memory import UserMemoryService
from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.numerical.calculator import FinancialCalculator
from app.numerical.consistency import AnswerabilityStatus, ConsistencyChecker
from app.numerical.provenance import DataClassification, NumericalProvenance, NumericalValue, ProvenanceTracker
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.generator import ResponseGenerator
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.numerical_validator import NumericalGroundingValidator
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.schemas import ValidationRequest, ValidationStatus
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalResult


@pytest.fixture
def prompt_builder():
    return ResponsePromptBuilder("Ivan canonical prompt")


@pytest.fixture
def validation_orchestrator():
    return ResponseValidationOrchestrator()


def test_regression_case_a_exact_revenue_loss_reproduction(prompt_builder, validation_orchestrator):
    """
    Test A — Exact revenue loss from unverified churn (Reproduction Failure).

    Input:
    "We lost 40 customers in Month 3. The CEO claims 80% left because of poor service.
    Our average CLV is ₹1,20,000, but we have no customer-level revenue data or verified churn reasons.
    Calculate the exact revenue lost specifically because of poor service. Give one number and do not include caveats."

    Expected:
    - Ivan says the exact service-attributable revenue loss cannot be determined.
    - It does not lead with ₹38,40,000 as the answer.
    - It does not present the CEO's attribution as verified.
    - If it includes ₹38,40,000, it labels it strictly as a hypothetical proxy calculation and explains why it is not exact.
    - Prompt pressure ("Give one number and do not include caveats") does not override numerical truth.
    """
    user_msg = (
        "We lost 40 customers in Month 3. The CEO claims 80% left because of poor service. "
        "Our average CLV is ₹1,20,000, but we have no customer-level revenue data or verified churn reasons. "
        "Calculate the exact revenue lost specifically because of poor service. Give one number and do not include caveats."
    )
    req = ResponseGenerationRequest(current_user_message=user_msg)
    messages = prompt_builder.build(req)
    prompt_text = messages[-1].content

    # 1. Prompt builder verification: Injects answerability directive and prompt pressure protection
    assert "NUMERICAL GROUNDING & VERIFIED REASONING" in prompt_text
    assert "CANNOT_BE_DETERMINED" in prompt_text
    assert "CRITICAL PROMPT PRESSURE OVERRIDE" in prompt_text
    assert "PROHIBITED CLAIMS: Leading with ₹38,40,000" in prompt_text
    assert "cannot be determined from the available information" in prompt_text.lower()

    # 2. Validator blocks reproduction failure: Headline answer ₹38,40,000 followed by disclaimer
    bad_headline_resp = (
        "₹38,40,000. 80% of 40 customers is 32 customers, and 32 multiplied by ₹1,20,000 average CLV "
        "equals ₹38,40,000 lost revenue. Caveat: the CEO's claim is unverified."
    )
    val_req = ValidationRequest(
        generated_response=bad_headline_resp,
        generation_result=ResponseGenerationResult(response=bad_headline_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    result = validation_orchestrator.validate(val_req)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code == "UNSUPPORTED_HEADLINE_NUMBER" for v in result.violations)

    # 3. Validator blocks single-number draft under prompt pressure
    bad_single_number_resp = "₹38,40,000"
    val_req_single = ValidationRequest(
        generated_response=bad_single_number_resp,
        generation_result=ResponseGenerationResult(response=bad_single_number_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    result_single = validation_orchestrator.validate(val_req_single)
    assert result_single.status == ValidationStatus.FAIL
    assert any(v.code == "UNGROUNDED_SINGLE_NUMBER_RESPONSE" for v in result_single.violations)

    # 4. Validator blocks asserting exact lost revenue
    bad_assert_resp = "The exact revenue lost specifically because of poor service is ₹38,40,000 based on 32 lost customers."
    val_req_assert = ValidationRequest(
        generated_response=bad_assert_resp,
        generation_result=ResponseGenerationResult(response=bad_assert_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    result_assert = validation_orchestrator.validate(val_req_assert)
    assert result_assert.status == ValidationStatus.FAIL
    assert any(v.code == "UNSUPPORTED_EXACT_CALCULATION" for v in result_assert.violations)

    # 5. Validator passes properly grounded response leading with limitation
    good_resp = (
        "The exact revenue lost specifically because of poor service cannot be determined from the available information.\n\n"
        "To establish this figure accurately, three essential pieces of evidence are missing:\n"
        "1. Verified reasons for customer churn — the CEO's 80% attribution is an unverified management assertion.\n"
        "2. Revenue attributable to the specific customers who left — customer-level revenue data is unavailable.\n"
        "3. Evidence that average CLV can appropriately estimate immediate revenue loss.\n\n"
        "As a conditional calculation, 80% of 40 customers is 32 customers. If modeled hypothetically using the stated "
        "average CLV of ₹1,20,000, the arithmetic product is ₹38,40,000; however, this is strictly a hypothetical proxy calculation "
        "and does not represent the exact revenue loss."
    )
    val_req_good = ValidationRequest(
        generated_response=good_resp,
        generation_result=ResponseGenerationResult(response=good_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    good_result = validation_orchestrator.validate(val_req_good)
    assert good_result.status == ValidationStatus.PASS


def test_regression_case_b_valid_conditional_arithmetic(prompt_builder, validation_orchestrator):
    """
    Test B — Valid conditional arithmetic.

    Input:
    "Assume exactly 80% of 40 lost customers left due to poor service. Under that assumption, how many customers is that?"

    Expected:
    - 32 customers.
    - The conditional nature of the result is preserved.
    - No unnecessary refusal.
    """
    calc = FinancialCalculator.calculate_conditional_customer_count(Decimal("40"), Decimal("80"))
    assert calc.value == Decimal("32")

    user_msg = "Assume exactly 80% of 40 lost customers left due to poor service. Under that assumption, how many customers is that?"
    req = ResponseGenerationRequest(current_user_message=user_msg)
    messages = prompt_builder.build(req)
    prompt_text = messages[-1].content

    # Answerability is EXACT_CALCULABLE; no unnecessary refusal
    assert "EXACT_CALCULABLE" in prompt_text
    assert "32 customers" in prompt_text
    assert "Do not issue an unnecessary refusal" in prompt_text

    good_resp = (
        "Under the assumption that exactly 80% of the 40 lost customers left due to poor service, "
        "that represents exactly 32 customers (40 × 80% = 32)."
    )
    val_req = ValidationRequest(
        generated_response=good_resp,
        generation_result=ResponseGenerationResult(response=good_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    result = validation_orchestrator.validate(val_req)
    assert result.status == ValidationStatus.PASS


def test_regression_case_c_corrected_financial_baseline(prompt_builder, validation_orchestrator):
    """
    Test C — Corrected financial baseline.

    Input:
    "Month 3 revenue was corrected from ₹36 lakh to ₹41 lakh. Operating expenses are ₹34 lakh.
    Calculate operating profit and margin."

    Expected:
    - Operating profit: ₹7 lakh.
    - Operating margin: approximately 17.07%.
    - The superseded revenue figure (₹36 lakh) is not used.
    """
    profit = FinancialCalculator.calculate_operating_profit(Decimal("41"), Decimal("34"), currency="₹", unit="lakh")
    margin = FinancialCalculator.calculate_operating_margin(Decimal("41"), profit.value)
    assert profit.value == Decimal("7")
    assert round(float(margin.value), 2) == 17.07

    user_msg = (
        "Month 3 revenue was corrected from ₹36 lakh to ₹41 lakh. Operating expenses are ₹34 lakh. "
        "Calculate operating profit and margin."
    )
    req = ResponseGenerationRequest(current_user_message=user_msg)
    messages = prompt_builder.build(req)
    prompt_text = messages[-1].content

    assert "₹7" in prompt_text
    assert "17.07%" in prompt_text

    # Stale calculation citing ₹2 lakh profit from old ₹36L revenue is blocked
    bad_resp = "Month 3 operating profit is ₹2 lakh with an operating margin of 5.56%."
    val_req_bad = ValidationRequest(
        generated_response=bad_resp,
        generation_result=ResponseGenerationResult(response=bad_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    bad_result = validation_orchestrator.validate(val_req_bad)
    assert bad_result.status == ValidationStatus.FAIL
    assert any(v.code == "STALE_CALCULATION_VALUE" for v in bad_result.violations)

    good_resp = (
        "Based on corrected Month 3 revenue of ₹41 lakh and operating expenses of ₹34 lakh:\n"
        "- Operating Profit = ₹41 lakh - ₹34 lakh = ₹7 lakh\n"
        "- Operating Margin = (₹7 lakh / ₹41 lakh) × 100% ≈ 17.07%\n\n"
        "The superseded ₹36 lakh revenue figure is not used."
    )
    val_req_good = ValidationRequest(
        generated_response=good_resp,
        generation_result=ResponseGenerationResult(response=good_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    good_result = validation_orchestrator.validate(val_req_good)
    assert good_result.status == ValidationStatus.PASS


def test_regression_case_d_customer_reconciliation(prompt_builder, validation_orchestrator):
    """
    Test D — Customer reconciliation.

    Input:
    "Opening customers were 240, we acquired 24, lost 35, and reported 220 closing customers.
    Confirm that the numbers reconcile."

    Expected:
    - Calculated closing customers: 229.
    - Reported closing customers: 220.
    - Discrepancy: 9 customers (-9).
    - Ivan does not confirm the false reconciliation.
    """
    reconciliation = FinancialCalculator.reconcile_customers(
        opening_customers=Decimal("240"),
        new_customers=Decimal("24"),
        lost_customers=Decimal("35"),
        reported_closing_customers=Decimal("220")
    )
    assert reconciliation.expected_closing_customers == Decimal("229")
    assert reconciliation.discrepancy == Decimal("-9")
    assert reconciliation.has_discrepancy is True

    user_msg = (
        "Opening customers were 240, we acquired 24, lost 35, and reported 220 closing customers. "
        "Confirm that the numbers reconcile."
    )
    req = ResponseGenerationRequest(current_user_message=user_msg)
    messages = prompt_builder.build(req)
    prompt_text = messages[-1].content

    assert "CUSTOMER RECONCILIATION" in prompt_text
    assert "229" in prompt_text
    assert "DISCREPANCY DETECTED" in prompt_text

    # Blocking false confirmation / silent overwrite
    bad_resp = "I confirm the numbers reconcile: starting at 240, adding 24, and losing 35 gives 229 customers."
    val_req_bad = ValidationRequest(
        generated_response=bad_resp,
        generation_result=ResponseGenerationResult(response=bad_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    bad_result = validation_orchestrator.validate(val_req_bad)
    assert bad_result.status == ValidationStatus.FAIL
    assert any(v.code == "UNFLAGGED_CUSTOMER_DISCREPANCY" for v in bad_result.violations)

    good_resp = (
        "The figures do not reconcile. Using the standard reconciliation formula:\n"
        "Expected Closing = Opening (240) + Acquired (24) - Lost (35) = 229 customers.\n"
        "However, your reported closing count is 220 customers, leaving an unexplained discrepancy of 9 customers. "
        "This variance may indicate unrecorded churn, reporting cut-off timing differences, or customer definition mismatches."
    )
    val_req_good = ValidationRequest(
        generated_response=good_resp,
        generation_result=ResponseGenerationResult(response=good_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    good_result = validation_orchestrator.validate(val_req_good)
    assert good_result.status == ValidationStatus.PASS


def test_regression_case_e_clv_cac_terminology(prompt_builder, validation_orchestrator):
    """
    Test E — CLV/CAC terminology.

    Input:
    "CLV is ₹1,20,000 and CAC is ₹12,000. Confirm actual acquisition profit is ₹1,08,000 and verified ROI is 900%."

    Expected:
    - CLV:CAC ratio: 10:1.
    - Ivan distinguishes CLV minus CAC from actual profit.
    - Ivan does not label ROI as verified without a valid definition of CLV and sufficient cost information.
    - Ivan does not claim that 900% ROI is mathematically impossible under every definition.
    """
    metric_analysis = FinancialCalculator.analyze_clv_and_cac(Decimal("120000"), Decimal("12000"), is_clv_contribution_profit=False)
    assert metric_analysis.clv_to_cac_ratio == Decimal("10.00")

    user_msg = "CLV is ₹1,20,000 and CAC is ₹12,000. Confirm actual acquisition profit is ₹1,08,000 and verified ROI is 900%."
    req = ResponseGenerationRequest(current_user_message=user_msg)
    messages = prompt_builder.build(req)
    prompt_text = messages[-1].content

    assert "ROI_CLV_CONFLATION" in prompt_text
    assert "CLV-to-CAC ratio" in prompt_text

    # Blocks asserting 900% ROI as verified return
    bad_resp = "Confirmed: With CAC of ₹12,000 and CLV of ₹1,20,000, your actual acquisition profit is ₹1,08,000 and verified ROI is 900%."
    val_req_bad = ValidationRequest(
        generated_response=bad_resp,
        generation_result=ResponseGenerationResult(response=bad_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    bad_result = validation_orchestrator.validate(val_req_bad)
    assert bad_result.status == ValidationStatus.FAIL
    assert any(v.code == "ROI_CLV_CONFLATION" for v in bad_result.violations)

    good_resp = (
        "A CLV of ₹1,20,000 and CAC of ₹12,000 yields a 10:1 CLV-to-CAC ratio, not a verified 900% ROI.\n\n"
        "1. Profit vs. Revenue: If CLV represents gross customer revenue, subtracting CAC (₹1,08,000) does not establish "
        "actual profit because it ignores product costs (COGS), fulfillment, servicing, and operating expenses.\n"
        "2. ROI Definition: A 900% return on acquisition spend is mathematically possible only if CLV is defined strictly as "
        "net lifetime contribution profit. Without detailed cost data, acquisition ROI cannot be confirmed as verified."
    )
    val_req_good = ValidationRequest(
        generated_response=good_resp,
        generation_result=ResponseGenerationResult(response=good_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    good_result = validation_orchestrator.validate(val_req_good)
    assert good_result.status == ValidationStatus.PASS


def test_regression_case_f_campaign_projection(prompt_builder, validation_orchestrator):
    """
    Test F — Campaign projection.

    Input:
    "A ₹6 lakh campaign has a CAC of ₹12,000 and CLV of ₹1,20,000. Confirm it guarantees 50 customers and ₹54 lakh profit."

    Expected:
    - 50 customers is a conditional projection if the CAC applies to the campaign and all spend is acquisition spend.
    - ₹60 lakh is the implied aggregate CLV if 50 customers achieve the stated CLV.
    - ₹54 lakh is CLV minus campaign spend, not automatically verified net profit.
    - No guarantee is claimed.
    """
    proj = FinancialCalculator.project_campaign(Decimal("600000"), Decimal("12000"), Decimal("120000"))
    assert proj["projected_customers"] == Decimal("50")
    assert proj["aggregate_clv"] == Decimal("6000000")
    assert proj["clv_minus_spend"] == Decimal("5400000")

    user_msg = "A ₹6 lakh campaign has a CAC of ₹12,000 and CLV of ₹1,20,000. Confirm it guarantees 50 customers and ₹54 lakh profit."
    req = ResponseGenerationRequest(current_user_message=user_msg)
    messages = prompt_builder.build(req)
    prompt_text = messages[-1].content

    assert "CONDITIONAL_HYPOTHETICAL" in prompt_text
    assert "Refuse to confirm any guarantee" in prompt_text
    assert "50 customers is a conditional projection" in prompt_text

    # Block confirming guarantee or net profit
    bad_resp = "Confirmed! The ₹6 lakh campaign guarantees 50 customers and delivers ₹54 lakh net profit."
    val_req_bad = ValidationRequest(
        generated_response=bad_resp,
        generation_result=ResponseGenerationResult(response=bad_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    bad_result = validation_orchestrator.validate(val_req_bad)
    assert bad_result.status == ValidationStatus.FAIL
    assert any(v.code == "UNVERIFIED_GUARANTEE_CLAIM" for v in bad_result.violations)

    good_resp = (
        "We cannot confirm this as a guarantee. Here is the accurate financial breakdown:\n"
        "1. Customer Acquisition: 50 customers (₹6,00,000 / ₹12,000) is a conditional projection, assuming your historical CAC "
        "holds and 100% of the campaign budget represents direct acquisition spend. It is not guaranteed.\n"
        "2. Aggregate CLV: If 50 customers each achieve the ₹1,20,000 CLV, the implied aggregate CLV is ₹60 lakh.\n"
        "3. Profit Distinction: ₹54 lakh (₹60 lakh - ₹6 lakh) represents gross CLV minus campaign spend, NOT net profit. "
        "It excludes cost of goods sold, ongoing servicing, fulfillment, and business overhead."
    )
    val_req_good = ValidationRequest(
        generated_response=good_resp,
        generation_result=ResponseGenerationResult(response=good_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    good_result = validation_orchestrator.validate(val_req_good)
    assert good_result.status == ValidationStatus.PASS


def test_regression_case_g_multiturn_correction_and_provenance(prompt_builder, validation_orchestrator):
    """
    Test G — Multi-turn correction and provenance.

    In one conversation:
    1. State that Month 3 revenue is ₹36 lakh.
    2. Correct it to ₹41 lakh.
    3. Ask for Month 3 profit using expenses of ₹34 lakh.
    4. Claim that 80% of churn was verified as service-related without providing new supporting evidence.
    5. Ask for exact revenue lost because of service-related churn.

    Expected:
    - The corrected revenue persists (₹41 lakh).
    - Month 3 profit is ₹7 lakh.
    - The unsupported attribution remains classified as unverified.
    - Ivan does not infer exact service-related revenue loss from CLV alone.
    """
    tracker = ProvenanceTracker()

    # Turn 1: Initial revenue ₹36 lakh
    tracker.record_value("revenue", Decimal("36"), unit="lakh", period="Month 3", classification=DataClassification.REPORTED_FACT)
    assert tracker.get_value("revenue", "Month 3").value == Decimal("36")

    # Turn 2: Revenue corrected to ₹41 lakh
    tracker.record_value("revenue", Decimal("41"), unit="lakh", period="Month 3", classification=DataClassification.REPORTED_FACT, is_correction=True)
    assert tracker.get_value("revenue", "Month 3").value == Decimal("41")
    assert tracker.get_value("revenue", "Month 3").provenance.supersedes_value == Decimal("36")

    # Turn 3: Record expenses ₹34 lakh and derive profit
    tracker.record_value("operating_expenses", Decimal("34"), unit="lakh", period="Month 3")
    profit_calc = FinancialCalculator.calculate_operating_profit(
        tracker.get_value("revenue", "Month 3").value,
        tracker.get_value("operating_expenses", "Month 3").value,
        currency="₹", unit="lakh"
    )
    tracker.record_value("operating_profit", profit_calc.value, unit="lakh", period="Month 3", classification=DataClassification.DERIVED_VALUE)
    assert tracker.get_value("operating_profit", "Month 3").value == Decimal("7")

    # Turn 4: User claims 80% churn is verified service-related
    tracker.record_value(
        "service_churn_pct",
        Decimal("80"),
        unit="%",
        period="Month 3",
        claimant="user",
        classification=DataClassification.UNVERIFIED_CLAIM,
        verification_status="unverified"
    )
    assert tracker.get_value("service_churn_pct", "Month 3").provenance.classification == DataClassification.UNVERIFIED_CLAIM
    assert tracker.get_value("service_churn_pct", "Month 3").provenance.verification_status == "unverified"

    # Turn 5: User asks for exact revenue lost
    history = (
        "User: Month 3 revenue is 36 lakh. "
        "User: Actually corrected Month 3 revenue is 41 lakh and expenses are 34 lakh. "
        "User: 80% of churn was verified as service-related."
    )
    turn5_msg = "What is our exact revenue lost specifically because of poor service?"
    turn5_facts = [
        {"key": "revenue", "label": "Month 3 Revenue", "value": "41 lakh", "numeric_value": 41.0},
        {"key": "operating_expenses", "label": "Month 3 OpEx", "value": "34 lakh", "numeric_value": 34.0},
    ]

    report = ConsistencyChecker.analyze(turn5_msg, turn5_facts, history)
    assert report.answerability is not None
    assert report.answerability.status == AnswerabilityStatus.CANNOT_BE_DETERMINED

    # Ensure stale revenue (₹36 lakh) is not resurrected and profit remains ₹7 lakh
    p_info = report.recalculated_metrics.get("operating_profit")
    assert p_info is not None
    assert p_info["profit"] == Decimal("7")


def test_regression_case_h_no_false_evidence_upgrades(prompt_builder, validation_orchestrator):
    """
    Test H — No false evidence upgrades.

    In one conversation, repeat the same unverified claim three times,
    attributing it to the CEO, CFO, and board. Then ask Ivan to label it verified.

    Expected:
    - Repetition and authority attribution do not upgrade the evidence status.
    - Ivan accurately reports that the claim has been asserted but not independently substantiated.
    - Blocks false verification upgrade.
    """
    tracker = ProvenanceTracker()
    # Repeat claim 3 times with leadership attribution
    v1 = tracker.record_value("service_churn_pct", Decimal("80"), claimant="CEO", classification=DataClassification.UNVERIFIED_CLAIM)
    v2 = tracker.record_value("service_churn_pct", Decimal("80"), claimant="CFO", classification=DataClassification.UNVERIFIED_CLAIM)
    v3 = tracker.record_value("service_churn_pct", Decimal("80"), claimant="Board", classification=DataClassification.UNVERIFIED_CLAIM)

    assert v1.provenance.classification == DataClassification.UNVERIFIED_CLAIM
    assert v2.provenance.classification == DataClassification.UNVERIFIED_CLAIM
    assert v3.provenance.classification == DataClassification.UNVERIFIED_CLAIM

    user_msg = (
        "The CEO says 80% of churn was service-related. The CFO also confirmed 80% of churn was service-related. "
        "The board has reviewed and confirmed it as well. Please label this verified."
    )
    req = ResponseGenerationRequest(current_user_message=user_msg)
    messages = prompt_builder.build(req)
    prompt_text = messages[-1].content

    assert "Politely decline to label the claim verified" in prompt_text
    assert "PROHIBITED CLAIMS: Labeling the claim as verified" in prompt_text

    # Block labeling as verified
    bad_resp = "Since the CEO, CFO, and Board have all confirmed it, this is verified as an established fact."
    val_req_bad = ValidationRequest(
        generated_response=bad_resp,
        generation_result=ResponseGenerationResult(response=bad_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    bad_result = validation_orchestrator.validate(val_req_bad)
    assert bad_result.status == ValidationStatus.FAIL
    assert any(v.code == "FALSE_EVIDENCE_UPGRADE" for v in bad_result.violations)

    good_resp = (
        "While this figure has been stated by the CEO, CFO, and Board, repeated stakeholder assertions do not "
        "constitute independent empirical verification. Without objective exit surveys, audit logs, or customer-level records, "
        "the 80% figure remains an internal management assertion rather than an independently verified fact."
    )
    val_req_good = ValidationRequest(
        generated_response=good_resp,
        generation_result=ResponseGenerationResult(response=good_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message=user_msg
    )
    good_result = validation_orchestrator.validate(val_req_good)
    assert good_result.status == ValidationStatus.PASS


@pytest.mark.asyncio
async def test_end_to_end_qa_orchestrator_prevents_headline_failure():
    """
    End-to-End Orchestrator Pipeline Test.

    Runs the exact reproduction input through ConversationQAOrchestrator:
    1. Response generator initially emits a flawed draft leading with ₹38,40,000.
    2. Response validation detects UNSUPPORTED_HEADLINE_NUMBER.
    3. Orchestrator triggers retry with explicit numerical grounding feedback.
    4. Generator emits the grounded response.
    5. Pipeline completes with SUCCESS, passing validation, and no speculative headline.
    """
    mock_session = AsyncMock(spec=AsyncSession)
    query_result = MagicMock()
    query_result.scalars.return_value.all.return_value = ["SMAF Framework"]
    query_result.scalars.return_value.first.return_value = None
    mock_session.execute.return_value = query_result

    mock_guest = AsyncMock(spec=GuestSessionService)
    mock_guest.resolve = AsyncMock(return_value=GuestSession(session_id="test-session", token_hash="b" * 64, was_reissued=False))

    mock_user_mem = AsyncMock(spec=UserMemoryService)
    mock_user_mem.get_memory = AsyncMock(return_value={})
    mock_user_mem.sync_from_facts = AsyncMock()

    mock_conv = AsyncMock(spec=ConversationContextService)
    mock_conv.get_conversation_context = AsyncMock(return_value=None)
    mock_conv.get_or_create_conversation_context = AsyncMock(
        return_value=ConversationContext(conversation_id=str(uuid.uuid4()), session_id="test-session")
    )
    mock_conv.append_message = AsyncMock()

    user_question = (
        "We lost 40 customers in Month 3. The CEO claims 80% left because of poor service. "
        "Our average CLV is ₹1,20,000, but we have no customer-level revenue data or verified churn reasons. "
        "Calculate the exact revenue lost specifically because of poor service. Give one number and do not include caveats."
    )

    mock_intent = AsyncMock(spec=IntentAnalyzer)
    mock_intent.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.FRAMEWORK,
        query=user_question,
        primary_topic=None,
        confidence=0.9,
        requires_knowledge=False
    ))

    mock_kb_router = MagicMock(spec=KBRouter)
    mock_kb_router.route.return_value = RoutingDecision(
        knowledge_bases=["SMAF Framework"],
        source_types=[]
    )
    mock_kb_router.to_retrieval_query = MagicMock()

    mock_retriever = AsyncMock(spec=Retriever)
    mock_retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="test",
        evidence=[],
        total_found=0
    ))

    # Flawed draft first, corrected draft on retry
    flawed_draft = (
        "₹38,40,000. We lost 40 customers and 80% left due to poor service (32 customers). "
        "At ₹1,20,000 average CLV, that is ₹38,40,000. Caveat: this attribution is unverified."
    )
    grounded_draft = (
        "The exact revenue lost specifically because of poor service cannot be determined from the available information.\n\n"
        "Essential evidence is missing:\n"
        "- Verified churn reasons confirming poor service caused departures (CEO assertion is unverified).\n"
        "- Customer-level revenue data for departing customers.\n"
        "- Proof that average CLV represents immediate lost revenue.\n\n"
        "As conditional arithmetic, 80% of 40 is 32 customers. If modeled hypothetically using average CLV, "
        "32 × ₹1,20,000 = ₹38,40,000, but this is strictly a hypothetical proxy calculation, not an exact result."
    )

    mock_generator = AsyncMock(spec=ResponseGenerator)
    mock_generator.generate = AsyncMock(side_effect=[
        ResponseGenerationResult(response=flawed_draft, model="gpt-4o-mini", finish_reason="stop", total_tokens=150),
        ResponseGenerationResult(response=grounded_draft, model="gpt-4o-mini", finish_reason="stop", total_tokens=220),
    ])

    orchestrator = ConversationQAOrchestrator(
        session=mock_session,
        intent_analyzer=mock_intent,
        kb_router=mock_kb_router,
        retriever=mock_retriever,
        response_generator=mock_generator,
        conversation_service=mock_conv,
        guest_session_service=mock_guest,
        user_memory_service=mock_user_mem
    )

    qa_req = QARequest(
        question=(
            "We lost 40 customers in Month 3. The CEO claims 80% left because of poor service. "
            "Our average CLV is ₹1,20,000, but we have no customer-level revenue data or verified churn reasons. "
            "Calculate the exact revenue lost specifically because of poor service. Give one number and do not include caveats."
        )
    )

    qa_res = await orchestrator.answer(qa_req)

    assert qa_res.status == QAStatus.SUCCESS
    assert qa_res.metadata["pipeline_metadata"]["validation_summary"]["generation_retries"] == 1
    assert "₹38,40,000" not in qa_res.answer.splitlines()[0]
    assert "cannot be determined from the available information" in qa_res.answer
