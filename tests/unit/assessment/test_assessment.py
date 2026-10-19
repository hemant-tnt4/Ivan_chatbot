import pytest
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock

from app.assessment.client import AssessmentAPIClient
from app.assessment.service import AssessmentService
from app.assessment.exceptions import AssessmentNotFoundError, AssessmentError
from app.response.schemas import ActionState

@pytest.mark.asyncio
async def test_client_get_report_context_success():
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "success": True,
        "report": {
            "maturity_score": 75,
            "maturity_stage": "Optimization",
            "pillar_summaries": []
        }
    }
    mock_response.raise_for_status.return_value = None

    with patch("httpx.AsyncClient.request", new_callable=AsyncMock) as mock_request:
        mock_request.return_value = mock_response
        client = AssessmentAPIClient(base_url="http://test", api_secret="test")
        result = await client.get_report_context("contact_123")
        
        assert result.success is True
        assert result.report is not None
        assert result.report.maturity_score == 75

@pytest.mark.asyncio
async def test_service_get_assessment_state_not_found():
    client_mock = AsyncMock()
    client_mock.get_report_context.side_effect = AssessmentNotFoundError("Not found")
    
    service = AssessmentService(client=client_mock)
    state = await service.get_assessment_state("invalid_contact")
    
    assert state.status == ActionState.NOT_FOUND

@pytest.mark.asyncio
async def test_service_get_benchmark_state():
    client_mock = AsyncMock()
    client_mock.get_aggregate_stats.return_value = MagicMock(
        success=True,
        benchmark=MagicMock(
            model_dump=MagicMock(return_value={"report_count": 10})
        )
    )
    
    service = AssessmentService(client=client_mock)
    benchmark = await service.get_benchmark_state("Small", "Tech")
    
    assert benchmark is not None
    assert benchmark["report_count"] == 10
