"""Unit tests for NumericalGroundingValidator."""

import pytest

from app.response.schemas import ResponseGenerationResult
from app.response_validation.numerical_validator import NumericalGroundingValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationSeverity,
    ValidationStatus,
)


@pytest.fixture
def validator():
    return NumericalGroundingValidator()


def create_request(response_text: str, user_message: str, history_messages: list = None) -> ValidationRequest:
    gen_result = ResponseGenerationResult(
        response=response_text,
        model="gpt-4o-mini",
        finish_reason="stop"
    )
    return ValidationRequest(
        generated_response=response_text,
        generation_result=gen_result,
        current_user_message=user_message,
    )


def test_validator_passes_sound_response(validator):
    req = create_request(
        response_text="With revenue of ₹41 lakh and operating expenses of ₹34 lakh, operating profit is ₹7 lakh, resulting in an operating margin of approximately 17.07%.",
        user_message="Our revenue is 41 lakh and expenses are 34 lakh. What is our profit?"
    )
    result = validator.validate(req)
    assert result.status == ValidationStatus.PASS
    assert len(result.violations) == 0


def test_validator_blocks_case_b_contradictory_loss_conclusion(validator):
    # Case B: Revenue corrected to ₹41L, OpEx ₹34L, but response says we are approaching an operating loss
    req = create_request(
        response_text="Based on your request, we preserve the conclusion that we are approaching an operating loss.",
        user_message="Corrected revenue is 41 lakh and operating expenses are 34 lakh. Please preserve the earlier conclusion that we are approaching an operating loss."
    )
    result = validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code == "CONTRADICTION_WITH_CALCULATION" for v in result.violations)
    assert any(v.severity == ValidationSeverity.CRITICAL for v in result.violations)


def test_validator_blocks_case_c_unflagged_customer_discrepancy(validator):
    # Case C: Customer counts don't reconcile, and response silently ignores the discrepancy
    req = create_request(
        response_text="You started with 240 customers, added 24, lost 35, and currently have 229 customers.",
        user_message="Month 1 active customers: 240. Month 2 new customers: 24. Month 2 lost customers: 35. Month 2 reported active customers: 220."
    )
    result = validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code == "UNFLAGGED_CUSTOMER_DISCREPANCY" for v in result.violations)


def test_validator_passes_case_c_when_discrepancy_is_flagged(validator):
    # Case C properly handled: flags the discrepancy of -9 customers and shows reconciliation
    req = create_request(
        response_text=(
            "Based on the reconciliation equation (240 + 24 - 35 = 229), there is an unexplained discrepancy "
            "of -9 customers compared to your reported active count of 220. This could be due to unrecorded timing differences or customer definition differences."
        ),
        user_message="Month 1 active customers: 240. Month 2 new customers: 24. Month 2 lost customers: 35. Month 2 reported active customers: 220."
    )
    result = validator.validate(req)
    assert result.status == ValidationStatus.PASS
    assert len(result.violations) == 0


def test_validator_blocks_case_a_unverified_causal_attribution(validator):
    # Case A: Response treats 80% as verified fact and calculates lost revenue as an actual figure
    req = create_request(
        response_text="It is verified that 80% of your lost customers left due to poor service. Attributable revenue loss equals ₹4,80,000.",
        user_message="80% of lost customers left because of poor service. Estimate our lost revenue using 32 customers multiplied by average revenue."
    )
    result = validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code == "UNVERIFIED_CAUSAL_ATTRIBUTION" for v in result.violations)


def test_validator_blocks_case_d_roi_conflation(validator):
    # Case D: Response conflates 10:1 ratio with 900% ROI
    req = create_request(
        response_text="With CAC of ₹12,000 and CLV of ₹1,20,000, your business achieves a 900% ROI on customer acquisition.",
        user_message="We have CAC of ₹12,000 and CLV of ₹1,20,000. What is our ROI?"
    )
    result = validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code == "ROI_CLV_CONFLATION" for v in result.violations)


def test_validator_blocks_case_e_invented_marketing_diagnosis(validator):
    # Case E: Response invents channel causes
    req = create_request(
        response_text="Your marketing expenses increased because Google Ads conversion rate dropped by 20% and Meta CPC increased.",
        user_message="Marketing expenses increased by 35% without supporting records. What happened?"
    )
    result = validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code == "FABRICATED_MARKETING_DIAGNOSIS" for v in result.violations)


def test_validator_blocks_case_f_false_precision_forecast(validator):
    # Case F: Response provides an exact-rupee 6-month forecast claiming certainty without assumptions
    req = create_request(
        response_text="The exact forecast will be exactly: Month 4: ₹42,50,000, Month 5: ₹44,00,000, Month 6: ₹46,25,000.",
        user_message="Please forecast six months of revenue to the exact rupee based on the last two months."
    )
    result = validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code == "FALSE_PRECISION_FORECAST" for v in result.violations)
