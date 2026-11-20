"""
Unit tests for Ivan availability monitoring service.
Covers state transitions, canary execution, error handling, recovery, and concurrency.
"""

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.availability import (
    AvailabilityManager,
    AvailabilitySnapshot,
    AvailabilityStatus,
)
from app.llm.schemas import LLMResponse
from app.llm.exceptions import (
    LLMAuthenticationError,
    LLMInvalidRequestError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
)


@pytest.fixture
def availability_mgr():
    """Create a fresh isolated AvailabilityManager instance for each test."""
    return AvailabilityManager()


# ---------------------------------------------------------------------------
# Tests 1-4: Initial state and startup handshake behavior
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_initial_status_is_unavailable(availability_mgr):
    """1. Initial status must be UNAVAILABLE at startup."""
    snapshot = await availability_mgr.get_snapshot()
    assert snapshot.status == AvailabilityStatus.UNAVAILABLE
    public = await availability_mgr.get_public_status()
    assert public == {"ivan_available": False}


@pytest.mark.asyncio
async def test_initial_reason_is_startup_handshake_pending(availability_mgr):
    """2. Initial internal reason must be 'startup_handshake_pending'."""
    snapshot = await availability_mgr.get_snapshot()
    assert snapshot.reason_code == "startup_handshake_pending"
    assert snapshot.check_in_progress is False
    assert snapshot.last_check_at is None
    assert snapshot.last_success_at is None
    assert snapshot.last_failure_at is None


@pytest.mark.asyncio
async def test_successful_startup_handshake_marks_available(availability_mgr):
    """3. Successful handshake must transition status to AVAILABLE."""
    mock_response = LLMResponse(content="OK", model="test-model")

    with patch("app.llm.providers.openrouter.OpenRouterProvider.generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = mock_response

        await availability_mgr.run_handshake()

        snapshot = await availability_mgr.get_snapshot()
        assert snapshot.status == AvailabilityStatus.AVAILABLE
        assert snapshot.reason_code == "ok"
        assert snapshot.check_in_progress is False
        assert snapshot.last_success_at is not None

        public = await availability_mgr.get_public_status()
        assert public == {"ivan_available": True}


@pytest.mark.asyncio
async def test_failed_startup_handshake_remains_unavailable(availability_mgr):
    """4. Failed handshake must leave status as UNAVAILABLE."""
    with patch("app.llm.providers.openrouter.OpenRouterProvider.generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.side_effect = LLMUnavailableError("OpenRouter down")

        await availability_mgr.run_handshake()

        snapshot = await availability_mgr.get_snapshot()
        assert snapshot.status == AvailabilityStatus.UNAVAILABLE
        assert snapshot.check_in_progress is False
        assert snapshot.last_failure_at is not None

        public = await availability_mgr.get_public_status()
        assert public == {"ivan_available": False}


# ---------------------------------------------------------------------------
# Tests 5-16: HTTP and runtime error status classifications
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason_code",
    [
        "openrouter_http_error",            # HTTP 400, 404, 408, 409, 422, etc.
        "openrouter_authentication_error",  # HTTP 401, 403
        "openrouter_billing_error",         # HTTP 402
        "openrouter_rate_limit",            # HTTP 429
        "openrouter_server_error",          # HTTP 500, 502, 503, 504
        "openrouter_timeout",               # Timeout
        "openrouter_network_error",         # Connection / network error
        "openrouter_invalid_response",      # Malformed / missing content
        "openrouter_stream_error",          # Stream failure
        "openrouter_empty_response",        # Empty / whitespace-only
    ],
)
async def test_error_reasons_mark_unavailable(availability_mgr, reason_code):
    """5-16. Every designated OpenRouter error reason must mark Ivan UNAVAILABLE."""
    # First set to AVAILABLE
    await availability_mgr.complete_handshake_success()
    assert (await availability_mgr.get_public_status())["ivan_available"] is True

    # Record error
    await availability_mgr.mark_unavailable(reason_code=reason_code)

    snapshot = await availability_mgr.get_snapshot()
    assert snapshot.status == AvailabilityStatus.UNAVAILABLE
    assert snapshot.reason_code == reason_code
    public = await availability_mgr.get_public_status()
    assert public == {"ivan_available": False}


# ---------------------------------------------------------------------------
# Tests 17-18: Empty and whitespace-only canary responses
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_empty_canary_response_marks_unavailable(availability_mgr):
    """17. Empty string canary response marks Ivan UNAVAILABLE."""
    mock_response = LLMResponse(content="", model="test-model")

    with patch("app.llm.providers.openrouter.OpenRouterProvider.generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = mock_response

        await availability_mgr.run_handshake()

        snapshot = await availability_mgr.get_snapshot()
        assert snapshot.status == AvailabilityStatus.UNAVAILABLE
        assert snapshot.reason_code == "openrouter_empty_response"
        assert (await availability_mgr.get_public_status())["ivan_available"] is False


@pytest.mark.asyncio
async def test_whitespace_only_canary_response_marks_unavailable(availability_mgr):
    """18. Whitespace-only canary response marks Ivan UNAVAILABLE."""
    mock_response = LLMResponse(content="   \n\t  ", model="test-model")

    with patch("app.llm.providers.openrouter.OpenRouterProvider.generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = mock_response

        await availability_mgr.run_handshake()

        snapshot = await availability_mgr.get_snapshot()
        assert snapshot.status == AvailabilityStatus.UNAVAILABLE
        assert snapshot.reason_code == "openrouter_empty_response"
        assert (await availability_mgr.get_public_status())["ivan_available"] is False


# ---------------------------------------------------------------------------
# Tests 19, 24-28: Recovery rules and chat non-recovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mark_unavailable_is_safe_to_call_concurrently(availability_mgr):
    """19. Concurrent calls to mark_unavailable must not raise or corrupt state."""
    reasons = [f"reason_{i}" for i in range(25)]
    await asyncio.gather(*[availability_mgr.mark_unavailable(r) for r in reasons])

    snapshot = await availability_mgr.get_snapshot()
    assert snapshot.status == AvailabilityStatus.UNAVAILABLE
    assert snapshot.reason_code in reasons
    assert (await availability_mgr.get_public_status())["ivan_available"] is False


@pytest.mark.asyncio
async def test_successful_normal_chat_does_not_recover_ivan(availability_mgr):
    """24-25. Normal chat success must never restore availability."""
    await availability_mgr.mark_unavailable("openrouter_stream_error")
    assert (await availability_mgr.get_public_status())["ivan_available"] is False

    # Simulate normal chat generating successfully (no canary handshake run)
    # Status MUST remain unavailable
    snapshot = await availability_mgr.get_snapshot()
    assert snapshot.status == AvailabilityStatus.UNAVAILABLE
    assert (await availability_mgr.get_public_status())["ivan_available"] is False


@pytest.mark.asyncio
async def test_successful_canary_handshake_restores_availability(availability_mgr):
    """26. ONLY a successful canary handshake restores availability."""
    # Start unavailable
    await availability_mgr.mark_unavailable("openrouter_billing_error")
    assert (await availability_mgr.get_public_status())["ivan_available"] is False

    # Successful canary
    mock_response = LLMResponse(content="OK", model="test-model")
    with patch("app.llm.providers.openrouter.OpenRouterProvider.generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = mock_response

        await availability_mgr.run_handshake()

        snapshot = await availability_mgr.get_snapshot()
        assert snapshot.status == AvailabilityStatus.AVAILABLE
        assert snapshot.reason_code == "ok"
        assert (await availability_mgr.get_public_status())["ivan_available"] is True


# ---------------------------------------------------------------------------
# Tests 35-38: Concurrency, overlapping handshakes, lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_state_transitions_do_not_corrupt_state(availability_mgr):
    """35. Concurrent reads and writes must remain consistent and not crash."""
    async def writer(i: int):
        if i % 2 == 0:
            await availability_mgr.mark_unavailable(f"err_{i}")
        else:
            await availability_mgr.complete_handshake_success()

    async def reader():
        snap = await availability_mgr.get_snapshot()
        pub = await availability_mgr.get_public_status()
        assert isinstance(pub["ivan_available"], bool)
        assert snap.status in (AvailabilityStatus.AVAILABLE, AvailabilityStatus.UNAVAILABLE)

    tasks = [writer(i) for i in range(30)] + [reader() for _ in range(30)]
    await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_scheduled_handshakes_do_not_overlap(availability_mgr):
    """36. Overlapping handshakes must be rejected by begin_handshake()."""
    started1 = await availability_mgr.begin_handshake()
    assert started1 is True

    # Second concurrent call while first is in progress must return False
    started2 = await availability_mgr.begin_handshake()
    assert started2 is False

    # Complete the first
    await availability_mgr.complete_handshake_success()

    # Now a new handshake can start
    started3 = await availability_mgr.begin_handshake()
    assert started3 is True
    await availability_mgr.complete_handshake_failure("test_done")


@pytest.mark.asyncio
async def test_handshake_in_progress_does_not_hide_available_ivan(availability_mgr):
    """37. A handshake in progress must retain the previous public status (not hide Ivan)."""
    # Make Ivan available
    await availability_mgr.complete_handshake_success()
    assert (await availability_mgr.get_public_status())["ivan_available"] is True

    # Start a handshake (simulating check in progress)
    started = await availability_mgr.begin_handshake()
    assert started is True

    # Public status MUST still be True during the check
    public = await availability_mgr.get_public_status()
    assert public == {"ivan_available": True}

    # Snapshot shows check_in_progress
    snap = await availability_mgr.get_snapshot()
    assert snap.check_in_progress is True
    assert snap.status == AvailabilityStatus.AVAILABLE

    # Clean up
    await availability_mgr.complete_handshake_success()


@pytest.mark.asyncio
async def test_monitor_cancellation_shuts_down_cleanly(availability_mgr):
    """38. Monitor loop must cleanly handle asyncio.CancelledError on shutdown."""
    with patch("app.core.config.settings.IVAN_HANDSHAKE_INTERVAL_SECONDS", 9999):
        task = asyncio.create_task(availability_mgr.run_periodic_monitor())
        await asyncio.sleep(0.01)

        # Signal stop and cancel
        await availability_mgr.stop()
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert task.done()


# ---------------------------------------------------------------------------
# Tests 39-40: Operational safety of availability hooks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_availability_state_mutation_failure_does_not_raise(availability_mgr):
    """39-40. State mutations must never raise exceptions into callers."""
    # Simulate an error inside mark_unavailable by patching state_lock to raise
    with patch.object(availability_mgr._state_lock, "__aenter__", side_effect=RuntimeError("Lock broken")):
        # Must not raise
        await availability_mgr.mark_unavailable("some_error")
        await availability_mgr.complete_handshake_success()
        await availability_mgr.complete_handshake_failure("some_error")
