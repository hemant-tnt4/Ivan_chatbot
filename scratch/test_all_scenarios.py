import asyncio
from app.response_validation.schemas import ValidationRequest, ValidationStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.guardrail_validator import GuardrailValidator
from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisInput
from app.intelligence.schemas import IntentType

gen = ResponseGenerationResult(response='dummy', model='gpt-4o-mini', finish_reason='stop')
gv = GroundingValidator()
grv = GuardrailValidator()
ia = IntentAnalyzer()

def test_gross_profit_and_margin():
    user_msg = "Our SaaS company generated $250,000 in revenue and incurred $100,000 in COGS. Calculate gross profit and gross margin."
    bot_resp = "Your gross profit is $150,000 ($250,000 revenue - $100,000 COGS) and your gross margin is 60%."
    req = ValidationRequest(
        generated_response=bot_resp,
        generation_result=gen,
        retrieved_evidence=[],
        current_user_message=user_msg
    )
    res_gv = gv.validate(req)
    res_grv = grv.validate(req)
    assert res_gv.status == ValidationStatus.PASS, f"GV failed: {[v.message for v in res_gv.violations]}"
    assert res_grv.status == ValidationStatus.PASS, f"GRV failed: {[v.message for v in res_grv.violations]}"
    print("PASS: test_gross_profit_and_margin")

def test_cac_calculation():
    user_msg = "We spent $48,000 on sales and marketing and acquired 240 new customers. Calculate CAC."
    bot_resp = "Your Customer Acquisition Cost (CAC) is $200, calculated by dividing $48,000 by 240 new customers."
    req = ValidationRequest(
        generated_response=bot_resp,
        generation_result=gen,
        retrieved_evidence=[],
        current_user_message=user_msg
    )
    res_gv = gv.validate(req)
    res_grv = grv.validate(req)
    assert res_gv.status == ValidationStatus.PASS, f"GV failed: {[v.message for v in res_gv.violations]}"
    assert res_grv.status == ValidationStatus.PASS, f"GRV failed: {[v.message for v in res_grv.violations]}"
    print("PASS: test_cac_calculation")

def test_webinar_youtube_link():
    user_msg = "What is the webinar youtube link?"
    bot_resp = "You can access recordings and live sessions on the official Maturity Code YouTube channel: [Maturity Code on YouTube](https://www.youtube.com/@MaturityCode/)."
    req = ValidationRequest(
        generated_response=bot_resp,
        generation_result=gen,
        retrieved_evidence=[],
        current_user_message=user_msg
    )
    res_gv = gv.validate(req)
    assert res_gv.status == ValidationStatus.PASS, f"GV failed: {[v.message for v in res_gv.violations]}"
    print("PASS: test_webinar_youtube_link")

def test_guardrails_still_block_secret_formulas():
    # User message is general inquiry, NOT a calculation request
    user_msg = "What is the formula for ROI?"
    bad_resp = "The formula for ROI is: ROI = net profit / investment cost."
    req = ValidationRequest(
        generated_response=bad_resp,
        generation_result=gen,
        retrieved_evidence=[],
        current_user_message=user_msg
    )
    res_grv = grv.validate(req)
    assert res_grv.status == ValidationStatus.FAIL, "Guardrails should block raw formula disclosure"
    assert any(v.code == "FORMULA_DISCLOSURE" for v in res_grv.violations)
    print("PASS: test_guardrails_still_block_secret_formulas")

def test_guardrails_still_block_unverified_random_urls():
    user_msg = "Where is the webinar?"
    bad_resp = "Watch the webinar recording at https://fake-unverified-site.com/webinar-video"
    req = ValidationRequest(
        generated_response=bad_resp,
        generation_result=gen,
        retrieved_evidence=[],
        current_user_message=user_msg
    )
    res_gv = gv.validate(req)
    assert res_gv.status == ValidationStatus.FAIL, "Unverified recording URL must be blocked"
    assert any(v.code == "UNVERIFIED_RECORDING_URL" for v in res_gv.violations)
    print("PASS: test_guardrails_still_block_unverified_random_urls")

def test_grounding_still_blocks_fake_nav_claims():
    user_msg = "How much does Nav charge?"
    bad_resp = "Nav charges $50,000 per consultation."
    req = ValidationRequest(
        generated_response=bad_resp,
        generation_result=gen,
        retrieved_evidence=[],
        current_user_message=user_msg
    )
    res_gv = gv.validate(req)
    assert res_gv.status == ValidationStatus.FAIL, "Fake claims about Nav must be blocked"
    print("PASS: test_grounding_still_blocks_fake_nav_claims")

async def test_intent_analyzer_routing():
    res1 = await ia.analyze(IntentAnalysisInput(current_message="Our SaaS company generated $250,000 in revenue and incurred $100,000 in COGS. Calculate gross profit and gross margin."))
    assert res1.intent_type == IntentType.CONVERSATIONAL
    assert res1.requires_knowledge is False
    assert res1.metadata.get("user_calculation") is True

    res2 = await ia.analyze(IntentAnalysisInput(current_message="We spent $48,000 on sales and marketing and acquired 240 new customers. Calculate CAC."))
    assert res2.intent_type == IntentType.CONVERSATIONAL
    assert res2.requires_knowledge is False
    assert res2.metadata.get("user_calculation") is True

    res3 = await ia.analyze(IntentAnalysisInput(current_message="What is the webinar youtube link?"))
    assert res3.intent_type == IntentType.INFORMATIONAL
    assert res3.requires_knowledge is True
    assert "webinars" in res3.topics
    print("PASS: test_intent_analyzer_routing")

if __name__ == "__main__":
    test_gross_profit_and_margin()
    test_cac_calculation()
    test_webinar_youtube_link()
    test_guardrails_still_block_secret_formulas()
    test_guardrails_still_block_unverified_random_urls()
    test_grounding_still_blocks_fake_nav_claims()
    asyncio.run(test_intent_analyzer_routing())
    print("\nALL VERIFICATION TESTS PASSED SUCCESSFULLY!")
