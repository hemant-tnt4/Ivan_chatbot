"""
Integration and contract tests for the public status endpoint:
GET /api/v1/ivan/status
"""

from unittest.mock import AsyncMock, patch
import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.services.availability import AvailabilityManager, AvailabilityStatus


@pytest.mark.asyncio
async def test_status_endpoint_returns_200_when_available():
    """29, 31, 33, 34. Returns HTTP 200 with {'ivan_available': True} and no-cache headers."""
    with patch(
        "app.api.v1.status.availability_manager.get_public_status",
        new_callable=AsyncMock,
    ) as mock_status:
        mock_status.return_value = {"ivan_available": True}

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/v1/ivan/status")

        assert response.status_code == 200
        data = response.json()
        # Exact payload contract: exactly one key
        assert data == {"ivan_available": True}
        assert list(data.keys()) == ["ivan_available"]

        # Cache headers check
        cache_control = response.headers.get("Cache-Control", "")
        assert "no-store" in cache_control
        assert "no-cache" in cache_control
        assert "must-revalidate" in cache_control
        assert response.headers.get("Pragma") == "no-cache"


@pytest.mark.asyncio
async def test_status_endpoint_returns_200_when_unavailable():
    """30, 32, 34. Returns HTTP 200 with {'ivan_available': False} and no internal leak."""
    with patch(
        "app.api.v1.status.availability_manager.get_public_status",
        new_callable=AsyncMock,
    ) as mock_status:
        mock_status.return_value = {"ivan_available": False}

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/v1/ivan/status")

        assert response.status_code == 200
        data = response.json()
        # Exact payload contract: exactly one key
        assert data == {"ivan_available": False}
        assert list(data.keys()) == ["ivan_available"]

        # Verify no internal fields leaked
        for internal_key in [
            "status",
            "reason",
            "reason_code",
            "timestamps",
            "last_check_at",
            "provider",
            "model",
            "environment",
            "billing",
            "credits",
            "details",
        ]:
            assert internal_key not in data


@pytest.mark.asyncio
async def test_status_endpoint_is_unauthenticated():
    """Status endpoint must be publicly accessible without API keys or auth headers."""
    with patch(
        "app.api.v1.status.availability_manager.get_public_status",
        new_callable=AsyncMock,
    ) as mock_status:
        mock_status.return_value = {"ivan_available": True}

        # Request with NO headers at all
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/v1/ivan/status")

        assert response.status_code == 200
        assert response.json() == {"ivan_available": True}
