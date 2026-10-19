from app.response_validation.schemas import ValidationRequest
from app.response.schemas import ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator

gen = ResponseGenerationResult(response='dummy', model='gpt-4o-mini', finish_reason='stop')

req1 = ValidationRequest(
    generated_response='Your gross profit is $150,000 ($250,000 revenue - $100,000 COGS) and your gross margin is 60%.',
    generation_result=gen,
    retrieved_evidence=[],
    current_user_message='Our SaaS company generated $250,000 in revenue and incurred $100,000 in COGS. Calculate gross profit and gross margin.'
)

gv = GroundingValidator()
res = gv.validate(req1)
print("status:", res.status)
for v in res.violations:
    print("violation:", v.code, v.message)
