"""Tests demonstrating the offline network guard in unit tests."""

import socket
from unittest.mock import AsyncMock, MagicMock, patch
import httpx
from httpx import ASGITransport, AsyncClient, MockTransport, Response
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.llm.exceptions import LLMAuthenticationError, LLMRateLimitError
from app.llm.providers.openrouter import OpenRouterProvider


@pytest.mark.asyncio
async def test_unexpected_external_async_http_request_is_blocked():
    """Unmocked async HTTP requests to external services must be blocked with a clear diagnostic error."""
    async with httpx.AsyncClient() as client:
        with pytest.raises(RuntimeError, match="Unexpected external async HTTP request blocked in offline unit test"):
            await client.get("https://openrouter.ai/api/v1/chat/completions")


def test_unexpected_external_sync_http_request_is_blocked():
    """Unmocked sync HTTP requests to external services must be blocked with a clear diagnostic error."""
    with httpx.Client() as client:
        with pytest.raises(RuntimeError, match="Unexpected external sync HTTP request blocked in offline unit test"):
            client.get("https://openrouter.ai/api/v1/chat/completions")


def test_unexpected_external_socket_connection_is_blocked():
    """Raw socket connections to non-loopback addresses must be blocked with a clear diagnostic error."""
    s = socket.socket()
    try:
        with pytest.raises(RuntimeError, match="Unexpected external socket connection blocked in offline unit test"):
            s.connect(("93.184.216.34", 80))  # example.com IP
    finally:
        s.close()


def test_connection_to_zero_ip_is_blocked():
    """Socket connections to 0.0.0.0 must be blocked in offline unit tests."""
    s = socket.socket()
    try:
        with pytest.raises(RuntimeError, match="Unexpected external socket connection blocked in offline unit test"):
            s.connect(("0.0.0.0", 80))
    finally:
        s.close()


@pytest.mark.asyncio
async def test_explicitly_mocked_http_request_continues_to_work():
    """Explicitly mocked HTTP calls continue to work normally."""
    mock_resp = MagicMock(status_code=200, json=lambda: {"result": "mocked_ok"})
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_resp
        async with httpx.AsyncClient() as client:
            resp = await client.get("https://api.external.com/data")
            assert resp.status_code == 200
            assert resp.json() == {"result": "mocked_ok"}

    # Also verify httpx.MockTransport works directly
    mock_transport = MockTransport(lambda req: Response(200, json={"transport": "mock"}))
    async with httpx.AsyncClient(transport=mock_transport) as client:
        resp = await client.get("https://mock-url.com")
        assert resp.status_code == 200
        assert resp.json() == {"transport": "mock"}


@pytest.mark.asyncio
async def test_in_memory_asgi_requests_continue_to_work():
    """In-memory ASGI requests (FastAPI / Starlette) continue to work without transport blocks."""
    async def sample_endpoint(request):
        return JSONResponse({"status": "ok", "app": "ivan"})

    test_app = Starlette(routes=[Route("/health", sample_endpoint)])

    async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "app": "ivan"}


def test_openrouter_error_handling_runs_offline_with_expected_behavior():
    """OpenRouter error handling translates HTTPStatusError accurately without real network access."""
    provider = OpenRouterProvider(api_key="test-key")

    mock_resp_401 = AsyncMock(status_code=401)
    err_401 = httpx.HTTPStatusError("401 Unauthorized", request=AsyncMock(), response=mock_resp_401)
    with pytest.raises(LLMAuthenticationError):
        provider._handle_http_error(err_401)

    mock_resp_429 = AsyncMock(status_code=429)
    err_429 = httpx.HTTPStatusError("429 Too Many Requests", request=AsyncMock(), response=mock_resp_429)
    with pytest.raises(LLMRateLimitError):
        provider._handle_http_error(err_429)


def test_network_guard_does_not_apply_to_integration_tests():
    import importlib.util
    from pathlib import Path
    conftest_path = Path(__file__).resolve().parents[3] / "tests" / "conftest.py"
    spec = importlib.util.spec_from_file_location("local_root_conftest", conftest_path)
    local_conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(local_conftest)
    apply_offline_unit_test_safeguards = local_conftest.apply_offline_unit_test_safeguards

    mock_monkeypatch = MagicMock()
    applied = apply_offline_unit_test_safeguards(
        "C:/repo/tests/integration/retrieval/test_retrieval_integration.py",
        mock_monkeypatch
    )

    assert applied is False
    assert mock_monkeypatch.setattr.call_count == 0

    # Conversely, for unit tests it applies safeguards
    applied_unit = apply_offline_unit_test_safeguards(
        "C:/repo/tests/unit/retrieval/test_retrieval.py",
        mock_monkeypatch
    )
    assert applied_unit is True
    assert mock_monkeypatch.setattr.call_count > 0

