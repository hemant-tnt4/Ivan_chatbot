import pytest
from app.assessment.schemas import ReportContextResponse
from app.assessment.service import AssessmentService
from app.assessment.exceptions import AssessmentError
from app.response.schemas import ActionState, AssessmentState
from unittest.mock import AsyncMock

def test_report_context_response_validates_real_payload():
    payload = {
        "success": True,
        "report": {
            "maturity_score": "68",
            "maturity_stage": "Optimization",
            "keyInsights": [
                {"heading": "Test Heading", "description": "Test Description"}
            ],
            "cross_pillar_insights": [
                {
                    "insight_id": "123",
                    "type": "risk",
                    "severity": "high",
                    "confidence": "high",
                    "affected_pillars": ["Technology", "People"],
                    "summary_key": "tech_risk",
                    "unknown_field": "should be ignored"
                }
            ],
            "veto_protocol_summary": "Some veto summary string here",
            "unknown_extra_field_on_report": "also ignored"
        },
        "extra_top_level_field": True
    }
    
    response = ReportContextResponse.model_validate(payload)
    
    assert response.success is True
    assert response.report.maturity_score == "68"
    assert response.report.maturity_stage == "Optimization"
    assert len(response.report.keyInsights) == 1
    assert response.report.keyInsights[0].heading == "Test Heading"
    assert len(response.report.cross_pillar_insights) == 1
    assert response.report.cross_pillar_insights[0].type == "risk"
    assert response.report.veto_protocol_summary == "Some veto summary string here"

def test_unknown_extra_field_does_not_fail_validation():
    payload = {
        "success": True,
        "report": {
            "new_future_field": {"complex": "data"}
        }
    }
    
    # Should not raise ValidationError
    response = ReportContextResponse.model_validate(payload)
    assert response.success is True

@pytest.mark.asyncio
async def test_validation_error_yields_unavailable_state():
    # If client raises AssessmentError due to validation error
    client = AsyncMock()
    client.get_report_context.side_effect = AssessmentError("Pydantic validation error")
    
    service = AssessmentService(client=client)
    
    state = await service.get_assessment_state("some_contact_id")
    
    assert state.status == ActionState.NOT_AVAILABLE
