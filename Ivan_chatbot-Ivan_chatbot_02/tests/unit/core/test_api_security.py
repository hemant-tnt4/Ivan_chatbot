"""Unit tests for Ivan API security layer.

Tests:
- API key authentication dependency (require_api_key)
- Rate limiter logic (check_rate_limits)
- QARequest schema validation (contact_id, question length)
"""
import pytest
import asyncio
from unittest.mock import patch, MagicMock

from fastapi import HTTPException
from fastapi.testclient import TestClient
from fastapi import FastAPI

from app.api.v1.dependencies import require_api_key
from app.api.v1.rate_limiter import _ip_windows, _contact_windows, _WINDOW_SECONDS, check_rate_limits
from app.orchestration.schemas import QARequest


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def _mock_request(ip: str = "1.2.3.4") -> MagicMock:
    req = MagicMock()
    req.client.host = ip
    req.headers.get.return_value = None  # No X-Forwarded-For
    return req


# ------------------------------------------------------------------ #
# 1. API Key dependency                                                #
# ------------------------------------------------------------------ #

class TestRequireApiKey:

    @pytest.mark.asyncio
    async def test_missing_key_raises_401(self):
        """No X-Ivan-API-Key header → HTTP 401."""
        with patch("app.api.v1.dependencies.settings") as m:
            m.ENVIRONMENT = "production"
            m.IVAN_AUTH_DISABLED = False
            m.IVAN_API_KEY.get_secret_value.return_value = "correct-key"
            with pytest.raises(HTTPException) as exc:
                await require_api_key(x_ivan_api_key=None)
            assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_wrong_key_raises_401(self):
        """Wrong X-Ivan-API-Key → HTTP 401."""
        with patch("app.api.v1.dependencies.settings") as m:
            m.ENVIRONMENT = "production"
            m.IVAN_AUTH_DISABLED = False
            m.IVAN_API_KEY.get_secret_value.return_value = "correct-key"
            with pytest.raises(HTTPException) as exc:
                await require_api_key(x_ivan_api_key="wrong-key")
            assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_correct_key_passes(self):
        """Correct key → no exception."""
        with patch("app.api.v1.dependencies.settings") as m:
            m.ENVIRONMENT = "production"
            m.IVAN_AUTH_DISABLED = False
            m.IVAN_API_KEY.get_secret_value.return_value = "correct-key"
            # Should not raise
            result = await require_api_key(x_ivan_api_key="correct-key")
            assert result is None

    @pytest.mark.asyncio
    async def test_empty_configured_key_denies_all(self):
        """Empty IVAN_API_KEY → denies all requests even with key."""
        with patch("app.api.v1.dependencies.settings") as m:
            m.ENVIRONMENT = "production"
            m.IVAN_AUTH_DISABLED = False
            m.IVAN_API_KEY.get_secret_value.return_value = ""
            with pytest.raises(HTTPException) as exc:
                await require_api_key(x_ivan_api_key="some-key")
            assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_auth_disabled_in_development_skips_check(self):
        """IVAN_AUTH_DISABLED=true in development → passes without key."""
        with patch("app.api.v1.dependencies.settings") as m:
            m.ENVIRONMENT = "development"
            m.IVAN_AUTH_DISABLED = True
            result = await require_api_key(x_ivan_api_key=None)
            assert result is None

    @pytest.mark.asyncio
    async def test_auth_disabled_outside_development_still_enforces(self):
        """IVAN_AUTH_DISABLED=true in production still enforces key (flag only honored in dev)."""
        with patch("app.api.v1.dependencies.settings") as m:
            m.ENVIRONMENT = "production"
            m.IVAN_AUTH_DISABLED = True  # ignored outside development
            m.IVAN_API_KEY.get_secret_value.return_value = "correct-key"
            # _auth_disabled_in_dev() returns False → auth runs → no key → 401
            with pytest.raises(HTTPException) as exc:
                await require_api_key(x_ivan_api_key=None)
            assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_timing_safe_comparison(self):
        """Ensure slightly-similar key does not pass."""
        with patch("app.api.v1.dependencies.settings") as m:
            m.ENVIRONMENT = "production"
            m.IVAN_AUTH_DISABLED = False
            m.IVAN_API_KEY.get_secret_value.return_value = "AbCdEfGhIjKl"
            with pytest.raises(HTTPException):
                await require_api_key(x_ivan_api_key="AbCdEfGhIjKl!")  # one extra char


# ------------------------------------------------------------------ #
# 2. Rate limiter                                                      #
# ------------------------------------------------------------------ #

class TestRateLimiter:

    def setup_method(self):
        """Clear rate limit windows before each test."""
        _ip_windows.clear()
        _contact_windows.clear()

    def test_first_request_allowed(self):
        req = _mock_request("10.0.0.1")
        with patch("app.api.v1.rate_limiter.settings") as m:
            m.TRUST_PROXY_HEADERS = False
            m.IVAN_RATE_LIMIT_IP_PER_MINUTE = 20
            m.IVAN_RATE_LIMIT_CONTACT_PER_MINUTE = 10
            result = check_rate_limits(req, "CONTACT123")
        assert result is None

    def test_ip_limit_exceeded_returns_429(self):
        """After N requests from same IP → 429."""
        req = _mock_request("10.0.0.2")
        with patch("app.api.v1.rate_limiter.settings") as m:
            m.TRUST_PROXY_HEADERS = False
            m.IVAN_RATE_LIMIT_IP_PER_MINUTE = 3
            m.IVAN_RATE_LIMIT_CONTACT_PER_MINUTE = 100
            for _ in range(3):
                result = check_rate_limits(req, None)
                assert result is None
            # 4th request should be throttled
            result = check_rate_limits(req, None)
        assert result is not None
        assert result.status_code == 429

    def test_contact_limit_exceeded_returns_429(self):
        """After N requests with same contact_id → 429 (different IP per request)."""
        with patch("app.api.v1.rate_limiter.settings") as m:
            m.TRUST_PROXY_HEADERS = False
            m.IVAN_RATE_LIMIT_IP_PER_MINUTE = 100
            m.IVAN_RATE_LIMIT_CONTACT_PER_MINUTE = 2
            for i in range(2):
                req = _mock_request(f"10.0.1.{i}")
                result = check_rate_limits(req, "CONTACT999")
                assert result is None
            # 3rd request from a fresh IP but same contact_id
            req3 = _mock_request("10.0.1.99")
            result = check_rate_limits(req3, "CONTACT999")
        assert result is not None
        assert result.status_code == 429

    def test_no_contact_id_skips_contact_limit(self):
        """Requests without contact_id only subject to IP limit."""
        req = _mock_request("10.0.0.3")
        with patch("app.api.v1.rate_limiter.settings") as m:
            m.TRUST_PROXY_HEADERS = False
            m.IVAN_RATE_LIMIT_IP_PER_MINUTE = 5
            m.IVAN_RATE_LIMIT_CONTACT_PER_MINUTE = 1
            for _ in range(5):
                result = check_rate_limits(req, None)
        # All 5 allowed (no contact limit applies)
        assert result is None

    def test_retry_after_header_present(self):
        """429 response includes Retry-After header."""
        req = _mock_request("10.0.0.4")
        with patch("app.api.v1.rate_limiter.settings") as m:
            m.TRUST_PROXY_HEADERS = False
            m.IVAN_RATE_LIMIT_IP_PER_MINUTE = 1
            m.IVAN_RATE_LIMIT_CONTACT_PER_MINUTE = 100
            check_rate_limits(req, None)       # fills quota
            result = check_rate_limits(req, None)  # throttled
        assert result is not None
        assert "Retry-After" in result.headers


# ------------------------------------------------------------------ #
# 3. QARequest schema validation                                       #
# ------------------------------------------------------------------ #

class TestQARequestSchema:

    def test_valid_request(self):
        req = QARequest(question="What is my score?", contact_id="TXBgmfBeQgHXgrOolmhE")
        assert req.contact_id == "TXBgmfBeQgHXgrOolmhE"

    def test_contact_id_none_allowed(self):
        req = QARequest(question="Hello")
        assert req.contact_id is None

    def test_contact_id_too_short_rejected(self):
        """contact_id shorter than 10 chars → validation error."""
        with pytest.raises(Exception):  # pydantic ValidationError
            QARequest(question="Hello", contact_id="ABC")

    def test_contact_id_too_long_rejected(self):
        """contact_id longer than 64 chars → validation error."""
        with pytest.raises(Exception):
            QARequest(question="Hello", contact_id="A" * 65)

    def test_contact_id_special_chars_rejected(self):
        """contact_id with special characters → validation error."""
        with pytest.raises(Exception):
            QARequest(question="Hello", contact_id="contact-id-with-hyphens!")

    def test_question_empty_rejected(self):
        """Empty question (after strip Pydantic would still get whitespace) — min_length=1."""
        with pytest.raises(Exception):
            QARequest(question="")

    def test_question_too_long_rejected(self):
        """question > 2000 chars → validation error."""
        with pytest.raises(Exception):
            QARequest(question="A" * 2001)

    def test_question_max_allowed(self):
        """question == 2000 chars → valid."""
        req = QARequest(question="A" * 2000)
        assert len(req.question) == 2000

    def test_contact_id_boundary_10_chars(self):
        """contact_id exactly 10 chars → valid."""
        req = QARequest(question="Test", contact_id="A" * 10)
        assert req.contact_id == "A" * 10

    def test_contact_id_boundary_64_chars(self):
        """contact_id exactly 64 chars → valid."""
        req = QARequest(question="Test", contact_id="A" * 64)
        assert req.contact_id == "A" * 64
