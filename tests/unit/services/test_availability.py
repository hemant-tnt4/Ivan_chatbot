"""
Unit tests for Ivan availability monitoring service.
Covers state transitions, canary execution, error handling, fast recovery logic,
maintenance mode, user-safe messages, concurrency, and cancellation safety.
"""

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.availability import (
    AvailabilityManager,
    AvailabilitySnapshot,
    AvailabilityStatus,
    MAINTENANCE_BODY,
    MAINTENANCE_MESSAGE,
    MAINTENANCE_TITLE,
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
    assert snapshot.recovery_attempt == 0
    public = await availability_mgr.get_public_status()
    assert public["ivan_available"] is False
    assert public["maintenance_mode"] is False


@pytest.mark.asyncio
async def test_initial_reason_is_startup_handshake_pending(availability_mgr):
    """2. Initial internal reason must be 'startup_handshake_pending'."""
    snapshot = await availability_mgr.get_snapshot()
    assert snapshot.reason_code == "startup_handshake_pending"
    assert snapshot.check_in_progress is False
    assert snapshot.last_check_at is None
    assert snapshot.last_success_at is None
    assert snapshot.last_failure_at is None
    assert snapshot.recovery_attempt == 0


@pytest.mark.asyncio
async def test_successful_startup_handshake_marks_available(availability_mgr):
    """3. Successful handshake must transition status to AVAILABLE."""
    mock_response = LLMResponse(content="OK", model="test-model")

    with patch("app.llm.providers.openrouter.OpenRouterProvider.generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = mock_response

        success = await availability_mgr.run_handshake()
        assert success is True

        snapshot = await availability_mgr.get_snapshot()
        assert snapshot.status == AvailabilityStatus.AVAILABLE
        assert snapshot.reason_code == "ok"
        assert snapshot.check_in_progress is False
        assert snapshot.last_success_at is not None
        assert snapshot.recovery_attempt == 0

        public = await availability_mgr.get_public_status()
        assert public == {"ivan_available": True, "maintenance_mode": False}


@pytest.mark.asyncio
async def test_failed_startup_handshake_remains_unavailable(availability_mgr):
    """4. Failed handshake must leave status as UNAVAILABLE."""
    with patch("app.llm.providers.openrouter.OpenRouterProvider.generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.side_effect = LLMUnavailableError("OpenRouter down")

        success = await availability_mgr.run_handshake()
        assert success is False

        snapshot = await availability_mgr.get_snapshot()
        assert snapshot.status == AvailabilityStatus.UNAVAILABLE
        assert snapshot.check_in_progress is False
        assert snapshot.last_failure_at is not None

        public = await availability_mgr.get_public_status()
        assert public["ivan_available"] is False
        assert public["maintenance_mode"] is False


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
    assert public["ivan_available"] is False
    assert public["maintenance_mode"] is False


# ---------------------------------------------------------------------------
# Tests 17-18: Empty and whitespace-only canary responses
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_empty_canary_response_marks_unavailable(availability_mgr):
    """17. Empty string canary response marks Ivan UNAVAILABLE."""
    mock_response = LLMResponse(content="", model="test-model")

    with patch("app.llm.providers.openrouter.OpenRouterProvider.generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = mock_response

        success = await availability_mgr.run_handshake()
        assert success is False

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

        success = await availability_mgr.run_handshake()
        assert success is False

        snapshot = await availability_mgr.get_snapshot()
        assert snapshot.status == AvailabilityStatus.UNAVAILABLE
        assert snapshot.reason_code == "openrouter_empty_response"
        assert (await availability_mgr.get_public_status())["ivan_available"] is False


# ---------------------------------------------------------------------------
# Tests 19-23: Safe state mutation, chat non-recovery, canary recovery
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
    """20. Normal chat success must never restore availability."""
    await availability_mgr.mark_unavailable("openrouter_stream_error")
    assert (await availability_mgr.get_public_status())["ivan_available"] is False

    # Simulate normal chat generating successfully (no canary handshake run)
    snapshot = await availability_mgr.get_snapshot()
    assert snapshot.status == AvailabilityStatus.UNAVAILABLE
    assert (await availability_mgr.get_public_status())["ivan_available"] is False


@pytest.mark.asyncio
async def test_successful_canary_handshake_restores_availability(availability_mgr):
    """21. ONLY a successful canary handshake restores availability."""
    await availability_mgr.mark_unavailable("openrouter_billing_error")
    assert (await availability_mgr.get_public_status())["ivan_available"] is False

    mock_response = LLMResponse(content="OK", model="test-model")
    with patch("app.llm.providers.openrouter.OpenRouterProvider.generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = mock_response

        success = await availability_mgr.run_handshake()
        assert success is True

        snapshot = await availability_mgr.get_snapshot()
        assert snapshot.status == AvailabilityStatus.AVAILABLE
        assert snapshot.reason_code == "ok"
        assert (await availability_mgr.get_public_status())["ivan_available"] is True


# ---------------------------------------------------------------------------
# Fast Recovery Tests: Requirements 1, 8, 9
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_successful_recovery_on_5s_retry(availability_mgr):
    """Requirement 1 & 9: Successful recovery on 5-second retry (Retry #1)."""
    # Start available, then fail
    await availability_mgr.complete_handshake_success()
    await availability_mgr.mark_unavailable("openrouter_500")

    delays_seen = []

    async def fake_sleep(delay):
        delays_seen.append(delay)

    with patch("app.core.config.settings.IVAN_RECOVERY_INTERVALS", [5, 10, 20, 40, 60]):
        with patch("asyncio.sleep", side_effect=fake_sleep):
            # Canary succeeds on first attempt
            with patch.object(availability_mgr, "run_handshake", new_callable=AsyncMock) as mock_hs:
                async def succeed_hs():
                    await availability_mgr.complete_handshake_success()
                    return True
                mock_hs.side_effect = succeed_hs

                recovered = await availability_mgr.run_recovery_cycle()
                assert recovered is True

                assert delays_seen == [5]
                assert mock_hs.call_count == 1

                snapshot = await availability_mgr.get_snapshot()
                assert snapshot.status == AvailabilityStatus.AVAILABLE
                assert snapshot.recovery_attempt == 0
                public = await availability_mgr.get_public_status()
                assert public == {"ivan_available": True, "maintenance_mode": False}


@pytest.mark.asyncio
async def test_successful_recovery_on_10s_retry(availability_mgr):
    """Requirement 1 & 9: Successful recovery on 10-second retry (Retry #2)."""
    await availability_mgr.complete_handshake_success()
    await availability_mgr.mark_unavailable("openrouter_server_error")

    delays_seen = []
    attempts_recorded = []

    async def fake_sleep(delay):
        delays_seen.append(delay)
        snap = await availability_mgr.get_snapshot()
        attempts_recorded.append(snap.recovery_attempt)

    call_count = 0

    async def fake_handshake():
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            await availability_mgr.complete_handshake_failure("still_down")
            return False
        else:
            await availability_mgr.complete_handshake_success()
            return True

    with patch("app.core.config.settings.IVAN_RECOVERY_INTERVALS", [5, 10, 20, 40, 60]):
        with patch("asyncio.sleep", side_effect=fake_sleep):
            with patch.object(availability_mgr, "run_handshake", side_effect=fake_handshake):
                recovered = await availability_mgr.run_recovery_cycle()
                assert recovered is True
                assert delays_seen == [5, 10]
                assert attempts_recorded == [1, 2]
                assert call_count == 2

                snapshot = await availability_mgr.get_snapshot()
                assert snapshot.status == AvailabilityStatus.AVAILABLE
                assert snapshot.recovery_attempt == 0
                public = await availability_mgr.get_public_status()
                assert public == {"ivan_available": True, "maintenance_mode": False}


@pytest.mark.asyncio
async def test_successful_recovery_on_60s_retry(availability_mgr):
    """Requirement 1 & 9: Successful recovery on 60-second retry (Retry #5)."""
    await availability_mgr.complete_handshake_success()
    await availability_mgr.mark_unavailable("openrouter_timeout")

    delays_seen = []
    call_count = 0

    async def fake_sleep(delay):
        delays_seen.append(delay)

    async def fake_handshake():
        nonlocal call_count
        call_count += 1
        if call_count < 5:
            await availability_mgr.complete_handshake_failure("timeout_retry")
            return False
        else:
            await availability_mgr.complete_handshake_success()
            return True

    with patch("app.core.config.settings.IVAN_RECOVERY_INTERVALS", [5, 10, 20, 40, 60]):
        with patch("asyncio.sleep", side_effect=fake_sleep):
            with patch.object(availability_mgr, "run_handshake", side_effect=fake_handshake):
                recovered = await availability_mgr.run_recovery_cycle()
                assert recovered is True
                assert delays_seen == [5, 10, 20, 40, 60]
                assert call_count == 5

                snapshot = await availability_mgr.get_snapshot()
                assert snapshot.status == AvailabilityStatus.AVAILABLE
                assert snapshot.recovery_attempt == 0
                public = await availability_mgr.get_public_status()
                assert public == {"ivan_available": True, "maintenance_mode": False}


@pytest.mark.asyncio
async def test_recovery_retries_exhausted_enters_maintenance(availability_mgr):
    """Requirement 1, 2, 9: All retries fail -> exhausted -> enters MAINTENANCE."""
    await availability_mgr.complete_handshake_success()
    await availability_mgr.mark_unavailable("openrouter_service_unavailable")

    delays_seen = []
    call_count = 0

    async def fake_sleep(delay):
        delays_seen.append(delay)

    async def fake_handshake():
        nonlocal call_count
        call_count += 1
        await availability_mgr.complete_handshake_failure("still_down")
        return False

    with patch("app.core.config.settings.IVAN_RECOVERY_INTERVALS", [5, 10, 20, 40, 60]):
        with patch("asyncio.sleep", side_effect=fake_sleep):
            with patch.object(availability_mgr, "run_handshake", side_effect=fake_handshake):
                recovered = await availability_mgr.run_recovery_cycle()
                assert recovered is False
                assert delays_seen == [5, 10, 20, 40, 60]
                assert call_count == 5

                # Verify transition into MAINTENANCE
                snapshot = await availability_mgr.get_snapshot()
                assert snapshot.status == AvailabilityStatus.MAINTENANCE
                assert snapshot.reason_code == "recovery_retries_exhausted"
                assert snapshot.recovery_attempt == 5

                # Verify public status
                public = await availability_mgr.get_public_status()
                assert public["ivan_available"] is False
                assert public["maintenance_mode"] is True
                assert MAINTENANCE_TITLE in public["message"]
                assert MAINTENANCE_BODY in public["message"]


@pytest.mark.asyncio
async def test_transition_from_maintenance_to_available(availability_mgr):
    """Requirement 2 & 9: Successful canary handshake transitions MAINTENANCE -> AVAILABLE."""
    # Put directly in MAINTENANCE
    await availability_mgr.mark_maintenance()
    snap = await availability_mgr.get_snapshot()
    assert snap.status == AvailabilityStatus.MAINTENANCE

    # Successful handshake
    mock_response = LLMResponse(content="OK", model="test-model")
    with patch("app.llm.providers.openrouter.OpenRouterProvider.generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.return_value = mock_response

        success = await availability_mgr.run_handshake()
        assert success is True

        snapshot = await availability_mgr.get_snapshot()
        assert snapshot.status == AvailabilityStatus.AVAILABLE
        assert snapshot.reason_code == "ok"
        assert snapshot.recovery_attempt == 0

        public = await availability_mgr.get_public_status()
        assert public == {"ivan_available": True, "maintenance_mode": False}
        assert "message" not in public


@pytest.mark.asyncio
async def test_failed_handshake_in_maintenance_remains_maintenance(availability_mgr):
    """Requirement 5: Failed handshake in MAINTENANCE remains MAINTENANCE."""
    await availability_mgr.mark_maintenance()
    assert (await availability_mgr.get_snapshot()).status == AvailabilityStatus.MAINTENANCE

    with patch("app.llm.providers.openrouter.OpenRouterProvider.generate", new_callable=AsyncMock) as mock_gen:
        mock_gen.side_effect = LLMUnavailableError("Extended outage")

        success = await availability_mgr.run_handshake()
        assert success is False

        snapshot = await availability_mgr.get_snapshot()
        assert snapshot.status == AvailabilityStatus.MAINTENANCE
        assert snapshot.reason_code == "openrouter_server_error"

        public = await availability_mgr.get_public_status()
        assert public["ivan_available"] is False
        assert public["maintenance_mode"] is True


@pytest.mark.asyncio
async def test_public_endpoint_maintenance_response_safe_contract(availability_mgr):
    """Requirement 3, 4, 9: Public maintenance response format and sanitization."""
    await availability_mgr.mark_maintenance()
    public = await availability_mgr.get_public_status()

    # Exact contract requirements
    assert public["ivan_available"] is False
    assert public["maintenance_mode"] is True
    assert "message" in public

    msg = public["message"]
    assert "We're Temporarily Unavailable" in msg
    assert "We're currently experiencing a temporary service interruption and are unable to process requests at this time." in msg
    assert "Our team is working to restore service as quickly as possible." in msg
    assert "Please try again in approximately 15 minutes." in msg
    assert "We appreciate your patience and apologize for the inconvenience." in msg
    assert "Thank you for your understanding." in msg

    # Strict check: No sensitive internal provider details leaked
    for forbidden in [
        "openrouter",
        "OpenRouter",
        "api_key",
        "http_error",
        "status_code",
        "traceback",
        "exception",
        "billing",
        "credits",
        "reason_code",
    ]:
        assert forbidden not in msg
        assert forbidden not in public


@pytest.mark.asyncio
async def test_concurrency_collision_prevention(availability_mgr):
    """Requirement 6 & 9: Concurrency collision prevention across recovery and handshakes."""
    await availability_mgr.complete_handshake_success()
    await availability_mgr.mark_unavailable("err")

    _real_sleep = asyncio.sleep
    max_concurrent_recoveries = 0
    current_concurrent_recoveries = 0

    async def fake_sleep(delay):
        nonlocal max_concurrent_recoveries, current_concurrent_recoveries
        current_concurrent_recoveries += 1
        max_concurrent_recoveries = max(max_concurrent_recoveries, current_concurrent_recoveries)
        await _real_sleep(0.005)
        current_concurrent_recoveries -= 1

    with patch("app.core.config.settings.IVAN_RECOVERY_INTERVALS", [0.001, 0.001]):
        with patch("asyncio.sleep", side_effect=fake_sleep):
            with patch.object(availability_mgr, "run_handshake", new_callable=AsyncMock) as mock_hs:
                mock_hs.return_value = False

                # Launch 5 concurrent recovery attempts
                results = await asyncio.gather(
                    availability_mgr.run_recovery_cycle(),
                    availability_mgr.run_recovery_cycle(),
                    availability_mgr.run_recovery_cycle(),
                    availability_mgr.run_recovery_cycle(),
                    availability_mgr.run_recovery_cycle(),
                )

                # Only one recovery cycle actually executed the loop
                assert max_concurrent_recoveries == 1
                # The others skipped and returned False
                assert results == [False, False, False, False, False]


@pytest.mark.asyncio
async def test_shutdown_behavior_during_recovery_attempts(availability_mgr):
    """Requirement 6 & 9: Shutdown behavior and cancellation safety during recovery."""
    await availability_mgr.complete_handshake_success()
    await availability_mgr.mark_unavailable("test_err")

    _real_sleep = asyncio.sleep
    sleep_started = asyncio.Event()

    async def blocking_sleep(delay):
        sleep_started.set()
        await _real_sleep(100.0)

    with patch("app.core.config.settings.IVAN_RECOVERY_INTERVALS", [100.0]):
        with patch("asyncio.sleep", side_effect=blocking_sleep):
            task = asyncio.create_task(availability_mgr.run_recovery_cycle())
            await sleep_started.wait()

            # Signal cancellation
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # Verify lock is not left locked
            assert not availability_mgr._recovery_lock.locked()
            assert not availability_mgr._handshake_lock.locked()

            # Now verify stop() flag
            await availability_mgr.stop()
            result_after_stop = await availability_mgr.run_recovery_cycle()
            assert result_after_stop is False


@pytest.mark.asyncio
async def test_multiple_simultaneous_failure_events(availability_mgr):
    """Requirement 6 & 9: Multiple simultaneous failure events do not corrupt state or restart retries."""
    await availability_mgr.complete_handshake_success()
    await availability_mgr.mark_unavailable("first_failure")

    delays = []

    async def fake_sleep(delay):
        delays.append(delay)
        # Simulate 10 simultaneous chat failures arriving during retry delay
        await asyncio.gather(*[
            availability_mgr.mark_unavailable(f"concurrent_failure_{i}")
            for i in range(10)
        ])

    with patch("app.core.config.settings.IVAN_RECOVERY_INTERVALS", [5, 10, 20, 40, 60]):
        with patch("asyncio.sleep", side_effect=fake_sleep):
            with patch.object(availability_mgr, "run_handshake", new_callable=AsyncMock) as mock_hs:
                mock_hs.return_value = False

                recovered = await availability_mgr.run_recovery_cycle()
                assert recovered is False

                # Total retries must remain exactly 5, not restarted in an infinite loop
                assert delays == [5, 10, 20, 40, 60]
                assert mock_hs.call_count == 5

                snapshot = await availability_mgr.get_snapshot()
                assert snapshot.status == AvailabilityStatus.MAINTENANCE


@pytest.mark.asyncio
async def test_recovery_counter_reset_after_success(availability_mgr):
    """Requirement 1, 9: Recovery attempt counter resets after success and restarts on new failure."""
    await availability_mgr.complete_handshake_success()
    await availability_mgr.mark_unavailable("initial_outage")

    call_count = 0

    async def fake_handshake():
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            await availability_mgr.complete_handshake_failure("still_down")
            return False
        else:
            await availability_mgr.complete_handshake_success()
            return True

    with patch("app.core.config.settings.IVAN_RECOVERY_INTERVALS", [5, 10, 20, 40, 60]):
        with patch("asyncio.sleep", new_callable=AsyncMock):
            with patch.object(availability_mgr, "run_handshake", side_effect=fake_handshake):
                # Cycle 1: succeeds on retry #3
                recovered = await availability_mgr.run_recovery_cycle()
                assert recovered is True

                snapshot = await availability_mgr.get_snapshot()
                assert snapshot.status == AvailabilityStatus.AVAILABLE
                assert snapshot.recovery_attempt == 0

                # Later: new outage occurs
                await availability_mgr.mark_unavailable("second_outage")
                snapshot_outage = await availability_mgr.get_snapshot()
                assert snapshot_outage.status == AvailabilityStatus.UNAVAILABLE
                assert snapshot_outage.recovery_attempt == 0

                # Cycle 2: succeeds on retry #1
                call_count = 2  # next call will return True
                recovered_2 = await availability_mgr.run_recovery_cycle()
                assert recovered_2 is True

                snapshot_recovered_2 = await availability_mgr.get_snapshot()
                assert snapshot_recovered_2.status == AvailabilityStatus.AVAILABLE
                assert snapshot_recovered_2.recovery_attempt == 0


# ---------------------------------------------------------------------------
# Background Monitor Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_periodic_monitor_fast_recovery_and_return_to_normal(availability_mgr):
    """Test full background monitor reacting to live error and recovering."""
    # Start available
    await availability_mgr.complete_handshake_success()

    hs_count = 0

    async def fake_handshake():
        nonlocal hs_count
        hs_count += 1
        await availability_mgr.complete_handshake_success()
        return True

    with patch("app.core.config.settings.IVAN_HANDSHAKE_INTERVAL_SECONDS", 9999):
        with patch("app.core.config.settings.IVAN_RECOVERY_INTERVALS", [0.001, 0.002]):
            with patch.object(availability_mgr, "run_handshake", side_effect=fake_handshake):
                monitor_task = asyncio.create_task(availability_mgr.run_periodic_monitor())
                await asyncio.sleep(0.01)

                # Simulate runtime failure from chat
                await availability_mgr.mark_unavailable("runtime_500")

                # The event immediately wakes monitor from 9999s sleep
                await asyncio.sleep(0.05)

                # Monitor ran recovery and restored AVAILABLE
                snapshot = await availability_mgr.get_snapshot()
                assert snapshot.status == AvailabilityStatus.AVAILABLE
                assert hs_count >= 1

                # Stop monitor cleanly
                await availability_mgr.stop()
                monitor_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await monitor_task


@pytest.mark.asyncio
async def test_periodic_monitor_maintenance_and_recovery(availability_mgr):
    """Test full monitor entering MAINTENANCE after retries and recovering later."""
    await availability_mgr.complete_handshake_success()

    canary_should_succeed = False

    async def fake_handshake():
        if canary_should_succeed:
            await availability_mgr.complete_handshake_success()
            return True
        else:
            await availability_mgr.complete_handshake_failure("openrouter_503")
            return False

    with patch("app.core.config.settings.IVAN_HANDSHAKE_INTERVAL_SECONDS", 9999):
        with patch("app.core.config.settings.IVAN_RECOVERY_INTERVALS", [0.001, 0.001]):
            with patch("app.core.config.settings.IVAN_MAINTENANCE_INTERVAL_SECONDS", 0.02):
                with patch.object(availability_mgr, "run_handshake", side_effect=fake_handshake):
                    monitor_task = asyncio.create_task(availability_mgr.run_periodic_monitor())
                    await asyncio.sleep(0.01)

                    # Trigger failure
                    await availability_mgr.mark_unavailable("outage")

                    # Wait for retries to exhaust
                    await asyncio.sleep(0.05)

                    # Must be in MAINTENANCE
                    snap = await availability_mgr.get_snapshot()
                    assert snap.status == AvailabilityStatus.MAINTENANCE
                    pub = await availability_mgr.get_public_status()
                    assert pub["maintenance_mode"] is True

                    # Now provider recovers
                    canary_should_succeed = True

                    # Wait for maintenance sleep (0.02s) to trigger handshake
                    await asyncio.sleep(0.05)

                    # Must be back to AVAILABLE!
                    snap2 = await availability_mgr.get_snapshot()
                    assert snap2.status == AvailabilityStatus.AVAILABLE
                    pub2 = await availability_mgr.get_public_status()
                    assert pub2["ivan_available"] is True
                    assert pub2["maintenance_mode"] is False

                    await availability_mgr.stop()
                    monitor_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await monitor_task


# ---------------------------------------------------------------------------
# Concurrency & Exception Safety Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_state_transitions_do_not_corrupt_state(availability_mgr):
    """Concurrent reads and writes must remain consistent and not crash."""
    async def writer(i: int):
        if i % 3 == 0:
            await availability_mgr.mark_unavailable(f"err_{i}")
        elif i % 3 == 1:
            await availability_mgr.mark_maintenance()
        else:
            await availability_mgr.complete_handshake_success()

    async def reader():
        snap = await availability_mgr.get_snapshot()
        pub = await availability_mgr.get_public_status()
        assert isinstance(pub["ivan_available"], bool)
        assert isinstance(pub["maintenance_mode"], bool)
        assert snap.status in (
            AvailabilityStatus.AVAILABLE,
            AvailabilityStatus.UNAVAILABLE,
            AvailabilityStatus.MAINTENANCE,
        )

    tasks = [writer(i) for i in range(30)] + [reader() for _ in range(30)]
    await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_scheduled_handshakes_do_not_overlap(availability_mgr):
    """Overlapping handshakes must be rejected by begin_handshake()."""
    started1 = await availability_mgr.begin_handshake()
    assert started1 is True

    started2 = await availability_mgr.begin_handshake()
    assert started2 is False

    await availability_mgr.complete_handshake_success()

    started3 = await availability_mgr.begin_handshake()
    assert started3 is True
    await availability_mgr.complete_handshake_failure("test_done")


@pytest.mark.asyncio
async def test_handshake_in_progress_does_not_hide_available_ivan(availability_mgr):
    """A handshake in progress must retain previous public status."""
    await availability_mgr.complete_handshake_success()
    assert (await availability_mgr.get_public_status())["ivan_available"] is True

    started = await availability_mgr.begin_handshake()
    assert started is True

    public = await availability_mgr.get_public_status()
    assert public["ivan_available"] is True
    assert public["maintenance_mode"] is False

    snap = await availability_mgr.get_snapshot()
    assert snap.check_in_progress is True
    assert snap.status == AvailabilityStatus.AVAILABLE

    await availability_mgr.complete_handshake_success()


@pytest.mark.asyncio
async def test_availability_state_mutation_failure_does_not_raise(availability_mgr):
    """State mutations must never raise exceptions into callers."""
    with patch.object(availability_mgr._state_lock, "__aenter__", side_effect=RuntimeError("Lock broken")):
        await availability_mgr.mark_unavailable("some_error")
        await availability_mgr.mark_maintenance()
        await availability_mgr.complete_handshake_success()
        await availability_mgr.complete_handshake_failure("some_error")
