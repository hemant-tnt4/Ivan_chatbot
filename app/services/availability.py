"""
Availability service for Ivan's OpenRouter canary / handshake monitoring.

Thread-safe async state manager that tracks whether Ivan (OpenRouter) is
reachable and healthy.

State machine:
    AVAILABLE <--> UNAVAILABLE --> MAINTENANCE --> AVAILABLE

Public status exposes:
    - ivan_available (bool)
    - maintenance_mode (bool)
    - message (user-friendly string when in maintenance)

No internal errors, reason codes, or provider metadata are ever leaked externally.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional, Union

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public constants & types
# ---------------------------------------------------------------------------

MAINTENANCE_TITLE = "We're Temporarily Unavailable"
MAINTENANCE_BODY = (
    "We're currently experiencing a temporary service interruption and are unable to process requests at this time.\n\n"
    "Our team is working to restore service as quickly as possible.\n\n"
    "Please try again in approximately 15 minutes.\n\n"
    "We appreciate your patience and apologize for the inconvenience.\n\n"
    "Thank you for your understanding."
)
MAINTENANCE_MESSAGE = f"{MAINTENANCE_TITLE}\n\n{MAINTENANCE_BODY}"


class AvailabilityStatus(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    MAINTENANCE = "maintenance"


@dataclass
class AvailabilitySnapshot:
    status: AvailabilityStatus
    check_in_progress: bool
    reason_code: str
    updated_at: datetime
    last_check_at: Optional[datetime]
    last_success_at: Optional[datetime]
    last_failure_at: Optional[datetime]
    recovery_attempt: int = 0


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


class AvailabilityManager:
    """Thread-safe async availability state manager for Ivan."""

    def __init__(self) -> None:
        self._status: AvailabilityStatus = AvailabilityStatus.UNAVAILABLE
        self._reason_code: str = "startup_handshake_pending"
        self._check_in_progress: bool = False
        self._recovery_attempt: int = 0
        self._updated_at: datetime = datetime.now(timezone.utc)
        self._last_check_at: Optional[datetime] = None
        self._last_success_at: Optional[datetime] = None
        self._last_failure_at: Optional[datetime] = None
        self._state_lock: asyncio.Lock = asyncio.Lock()
        self._handshake_lock: asyncio.Lock = asyncio.Lock()
        self._recovery_lock: asyncio.Lock = asyncio.Lock()
        self._state_change_event: asyncio.Event = asyncio.Event()
        self._stopped: bool = False

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------

    async def get_snapshot(self) -> AvailabilitySnapshot:
        """Return a consistent point-in-time snapshot of all state."""
        async with self._state_lock:
            return AvailabilitySnapshot(
                status=self._status,
                check_in_progress=self._check_in_progress,
                reason_code=self._reason_code,
                updated_at=self._updated_at,
                last_check_at=self._last_check_at,
                last_success_at=self._last_success_at,
                last_failure_at=self._last_failure_at,
                recovery_attempt=self._recovery_attempt,
            )

    async def get_public_status(self) -> dict:
        """
        Return the public status dict.

        Contract:
        - Healthy: {"ivan_available": True, "maintenance_mode": False}
        - Unavailable (recovering): {"ivan_available": False, "maintenance_mode": False}
        - Maintenance: {"ivan_available": False, "maintenance_mode": True, "message": "..."}
        """
        async with self._state_lock:
            is_available = (self._status == AvailabilityStatus.AVAILABLE)
            is_maintenance = (self._status == AvailabilityStatus.MAINTENANCE)
            payload = {
                "ivan_available": is_available,
                "maintenance_mode": is_maintenance,
            }
            if is_maintenance:
                payload["message"] = MAINTENANCE_MESSAGE
            return payload

    # ------------------------------------------------------------------
    # State mutations (safe to call from anywhere, never raise)
    # ------------------------------------------------------------------

    async def mark_unavailable(self, reason_code: str) -> None:
        """
        Mark Ivan as unavailable. Safe to call concurrently.

        If currently in MAINTENANCE, stays in MAINTENANCE to avoid
        spurious aggressive retry loops during extended outages.
        If transitioning from AVAILABLE to UNAVAILABLE, signals the
        state change event to immediately wake the background monitor.
        """
        try:
            now = datetime.now(timezone.utc)
            prev_status = None
            async with self._state_lock:
                prev_status = self._status
                if self._status != AvailabilityStatus.MAINTENANCE:
                    self._status = AvailabilityStatus.UNAVAILABLE
                    self._reason_code = reason_code
                    self._updated_at = now
                    self._last_failure_at = now
                    if prev_status == AvailabilityStatus.AVAILABLE:
                        self._recovery_attempt = 0
                        self._state_change_event.set()
                else:
                    self._reason_code = reason_code
                    self._updated_at = now
                    self._last_failure_at = now

            logger.warning(
                "Service marked unavailable | timestamp=%s | reason_code=%s | state_transition=%s -> %s",
                now.isoformat(),
                reason_code,
                prev_status.value if isinstance(prev_status, AvailabilityStatus) else str(prev_status),
                self._status.value if isinstance(self._status, AvailabilityStatus) else str(self._status),
            )
        except Exception:
            logger.exception("mark_unavailable: unexpected error updating state")

    async def mark_maintenance(self) -> None:
        """
        Transition Ivan into long-term MAINTENANCE mode.
        Called when fast recovery retries have been exhausted.
        """
        try:
            now = datetime.now(timezone.utc)
            prev_status = None
            attempts = 0
            async with self._state_lock:
                prev_status = self._status
                self._status = AvailabilityStatus.MAINTENANCE
                self._reason_code = "recovery_retries_exhausted"
                self._updated_at = now
                attempts = self._recovery_attempt

            logger.error(
                "Entering maintenance mode | timestamp=%s | recovery_attempts_exhausted=%d | state_transition=%s -> %s",
                now.isoformat(),
                attempts,
                prev_status.value if isinstance(prev_status, AvailabilityStatus) else str(prev_status),
                AvailabilityStatus.MAINTENANCE.value,
            )
        except Exception:
            logger.exception("mark_maintenance: unexpected error updating state")

    async def begin_handshake(self) -> bool:
        """
        Signal that a canary handshake is about to start.

        Returns True if the handshake was started (caller should proceed).
        Returns False if one is already running (caller should skip).

        Uses _handshake_lock to prevent overlapping canary calls.
        The lock is released by either complete_handshake_success or complete_handshake_failure.
        """
        async with self._state_lock:
            if self._check_in_progress or self._handshake_lock.locked():
                return False
            await self._handshake_lock.acquire()
            self._check_in_progress = True
            self._last_check_at = datetime.now(timezone.utc)
            return True

    async def complete_handshake_success(self) -> None:
        """Record a successful canary and release the handshake lock."""
        try:
            now = datetime.now(timezone.utc)
            prev_status = None
            async with self._state_lock:
                prev_status = self._status
                self._status = AvailabilityStatus.AVAILABLE
                self._reason_code = "ok"
                self._recovery_attempt = 0
                self._check_in_progress = False
                self._updated_at = now
                self._last_success_at = now

            if prev_status == AvailabilityStatus.MAINTENANCE:
                logger.info(
                    "Exiting maintenance mode | timestamp=%s | state_transition=%s -> %s",
                    now.isoformat(),
                    prev_status.value,
                    AvailabilityStatus.AVAILABLE.value,
                )
            if prev_status in (AvailabilityStatus.UNAVAILABLE, AvailabilityStatus.MAINTENANCE):
                from app.core.config import settings  # noqa: PLC0415
                interval = getattr(settings, "IVAN_HANDSHAKE_INTERVAL_SECONDS", 900)
                logger.info(
                    "Returning to normal monitoring schedule | timestamp=%s | interval=%ss",
                    now.isoformat(),
                    interval,
                )
        except Exception:
            logger.exception("complete_handshake_success: unexpected error updating state")
        finally:
            if self._handshake_lock.locked():
                self._handshake_lock.release()

    async def complete_handshake_failure(self, reason_code: str) -> None:
        """
        Record a failed canary and release the handshake lock.
        If in MAINTENANCE, remains in MAINTENANCE.
        """
        try:
            now = datetime.now(timezone.utc)
            async with self._state_lock:
                if self._status != AvailabilityStatus.MAINTENANCE:
                    self._status = AvailabilityStatus.UNAVAILABLE
                self._reason_code = reason_code
                self._check_in_progress = False
                self._updated_at = now
                self._last_failure_at = now
        except Exception:
            logger.exception("complete_handshake_failure: unexpected error updating state")
        finally:
            if self._handshake_lock.locked():
                self._handshake_lock.release()

    # ------------------------------------------------------------------
    # Canary / handshake
    # ------------------------------------------------------------------

    async def run_handshake(self) -> bool:
        """
        Perform a single OpenRouter canary call.

        Returns True if successful, False if failed or skipped.
        """
        started = await self.begin_handshake()
        if not started:
            logger.debug("run_handshake: handshake already in progress, skipping")
            return False

        # Deferred imports — keep at function scope so tests can patch them.
        try:
            from app.llm.providers.openrouter import OpenRouterProvider  # noqa: PLC0415
            from app.llm.schemas import LLMRequest  # noqa: PLC0415
            from app.context.schemas import LLMMessage  # noqa: PLC0415
            from app.conversation.schemas import MessageRole  # noqa: PLC0415
            from app.core.config import settings  # noqa: PLC0415
        except Exception as exc:
            logger.error("run_handshake: import failed — %s", type(exc).__name__)
            await self.complete_handshake_failure("canary_error")
            return False

        provider: Optional["OpenRouterProvider"] = None
        reason_code = "canary_error"

        try:
            provider = OpenRouterProvider(timeout=settings.IVAN_HANDSHAKE_TIMEOUT_SECONDS)

            request = LLMRequest(
                messages=[LLMMessage(role=MessageRole.USER, content="Reply OK")],
                model=settings.DEFAULT_LLM_MODEL,
                temperature=0.0,
                max_tokens=settings.IVAN_CANARY_MAX_TOKENS,
            )

            response = await asyncio.wait_for(
                provider.generate(request),
                timeout=settings.IVAN_HANDSHAKE_TIMEOUT_SECONDS,
            )

            if not response.content or not response.content.strip():
                reason_code = "openrouter_empty_response"
                raise ValueError("Canary response content was empty or whitespace-only")

            await self.complete_handshake_success()
            logger.info("run_handshake: canary succeeded")
            return True

        except asyncio.TimeoutError:
            logger.warning("run_handshake: timed out")
            reason_code = "openrouter_timeout"
            await self.complete_handshake_failure(reason_code)
            return False

        except ValueError:
            logger.warning("run_handshake: empty canary response")
            await self.complete_handshake_failure(reason_code)
            return False

        except Exception as exc:
            # Sanitize: map exception type to a reason code without leaking body.
            exc_type = type(exc).__name__
            try:
                import httpx  # noqa: PLC0415
                from app.llm.exceptions import (  # noqa: PLC0415
                    LLMAuthenticationError,
                    LLMRateLimitError,
                    LLMTimeoutError,
                    LLMUnavailableError,
                )
                if isinstance(exc, (httpx.TimeoutException, LLMTimeoutError)):
                    reason_code = "openrouter_timeout"
                elif isinstance(exc, LLMRateLimitError):
                    reason_code = "openrouter_rate_limit"
                elif isinstance(exc, LLMAuthenticationError):
                    reason_code = "openrouter_authentication_error"
                elif isinstance(exc, LLMUnavailableError):
                    reason_code = "openrouter_server_error"
                elif isinstance(exc, httpx.HTTPStatusError):
                    status = exc.response.status_code
                    if status in (401, 403):
                        reason_code = "openrouter_authentication_error"
                    elif status == 402:
                        reason_code = "openrouter_billing_error"
                    elif status == 429:
                        reason_code = "openrouter_rate_limit"
                    elif status >= 500:
                        reason_code = "openrouter_server_error"
                    else:
                        reason_code = "openrouter_http_error"
                elif isinstance(exc, httpx.RequestError):
                    reason_code = "openrouter_network_error"
                else:
                    reason_code = "canary_error"
            except ImportError:
                reason_code = "canary_error"

            logger.warning(
                "run_handshake: canary failed (%s) — reason_code=%s",
                exc_type,
                reason_code,
            )
            await self.complete_handshake_failure(reason_code)
            return False

        finally:
            # Clean up the dedicated provider's HTTP client if possible.
            if provider is not None:
                try:
                    if hasattr(provider, "client") and hasattr(provider.client, "aclose"):
                        await provider.client.aclose()
                    elif hasattr(provider, "aclose"):
                        await provider.aclose()
                    elif hasattr(provider, "close"):
                        provider.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Fast recovery
    # ------------------------------------------------------------------

    async def run_recovery_cycle(self) -> bool:
        """
        Execute the fast recovery handshake schedule.

        Retries according to settings.IVAN_RECOVERY_INTERVALS:
        e.g., [5, 10, 20, 40, 60] seconds.

        If any retry succeeds:
            - Transitions immediately to AVAILABLE
            - Resets recovery attempt counter
            - Returns True
        If all retries fail:
            - Transitions into MAINTENANCE mode
            - Returns False
        """
        if self._recovery_lock.locked():
            logger.debug("run_recovery_cycle: recovery already in progress, skipping")
            return False

        async with self._recovery_lock:
            # Re-check status under lock
            async with self._state_lock:
                if self._status == AvailabilityStatus.AVAILABLE:
                    return True
                if self._status == AvailabilityStatus.MAINTENANCE:
                    return False

            from app.core.config import settings  # noqa: PLC0415
            intervals = getattr(settings, "IVAN_RECOVERY_INTERVALS", [5, 10, 20, 40, 60])

            for attempt_idx, delay in enumerate(intervals, start=1):
                if self._stopped:
                    logger.info("run_recovery_cycle: stopped before retry %d", attempt_idx)
                    return False

                async with self._state_lock:
                    self._recovery_attempt = attempt_idx
                    current_status = self._status

                now = datetime.now(timezone.utc)
                logger.info(
                    "Recovery handshake started | timestamp=%s | attempt=%d | retry_delay=%ss | state=%s",
                    now.isoformat(),
                    attempt_idx,
                    delay,
                    current_status.value if isinstance(current_status, AvailabilityStatus) else str(current_status),
                )

                try:
                    await asyncio.sleep(delay)
                except asyncio.CancelledError:
                    logger.info("run_recovery_cycle: cancelled during sleep delay (%ss)", delay)
                    raise

                if self._stopped:
                    logger.info("run_recovery_cycle: stopped after sleep delay (%ss)", delay)
                    return False

                await self.run_handshake()

                async with self._state_lock:
                    current_status = self._status
                    current_reason = self._reason_code

                now = datetime.now(timezone.utc)
                if current_status == AvailabilityStatus.AVAILABLE:
                    logger.info(
                        "Recovery handshake succeeded | timestamp=%s | attempt=%d | state_transition=unavailable -> available",
                        now.isoformat(),
                        attempt_idx,
                    )
                    return True
                else:
                    logger.warning(
                        "Recovery handshake failed | timestamp=%s | attempt=%d | retry_delay=%ss | reason_code=%s",
                        now.isoformat(),
                        attempt_idx,
                        delay,
                        current_reason,
                    )

            # All recovery retries exhausted -> transition into MAINTENANCE mode
            await self.mark_maintenance()
            return False

    # ------------------------------------------------------------------
    # Periodic monitor
    # ------------------------------------------------------------------

    async def run_periodic_monitor(self) -> None:
        """
        Main background monitor loop.

        States:
        - AVAILABLE:
            Sleep for IVAN_HANDSHAKE_INTERVAL_SECONDS (or until woken by error).
            Run canary handshake.
        - UNAVAILABLE:
            Run recovery schedule (5s -> 10s -> 20s -> 40s -> 60s).
            If succeeds: mark AVAILABLE, reset recovery counter, return to normal schedule.
            If all retries fail: enter MAINTENANCE mode.
        - MAINTENANCE:
            Sleep for IVAN_MAINTENANCE_INTERVAL_SECONDS (15m).
            Run canary handshake.
            If succeeds: mark AVAILABLE, exit maintenance, return to normal schedule.
            If fails: remain MAINTENANCE and continue 15-minute checks.
        """
        from app.core.config import settings  # noqa: PLC0415

        logger.info("run_periodic_monitor: starting")
        while not self._stopped:
            try:
                # 1. AVAILABLE STATE
                if self._status == AvailabilityStatus.AVAILABLE:
                    interval = getattr(settings, "IVAN_HANDSHAKE_INTERVAL_SECONDS", 900)
                    try:
                        await asyncio.wait_for(self._state_change_event.wait(), timeout=interval)
                        self._state_change_event.clear()
                    except asyncio.TimeoutError:
                        pass

                    if self._stopped:
                        break

                    # If an error transitioned us to UNAVAILABLE, branch to recovery immediately
                    if self._status != AvailabilityStatus.AVAILABLE:
                        continue

                    # Normal periodic canary check
                    await self.run_handshake()

                # 2. UNAVAILABLE STATE
                elif self._status == AvailabilityStatus.UNAVAILABLE:
                    await self.run_recovery_cycle()

                # 3. MAINTENANCE STATE
                elif self._status == AvailabilityStatus.MAINTENANCE:
                    interval = getattr(settings, "IVAN_MAINTENANCE_INTERVAL_SECONDS", 900)
                    try:
                        await asyncio.sleep(interval)
                    except asyncio.CancelledError:
                        logger.info("run_periodic_monitor: cancelled during maintenance sleep, stopping")
                        raise

                    if self._stopped:
                        break

                    await self.run_handshake()

            except asyncio.CancelledError:
                logger.info("run_periodic_monitor: cancelled, stopping")
                raise
            except Exception:
                logger.exception("run_periodic_monitor: unexpected error in iteration (continuing)")

        logger.info("run_periodic_monitor: stopped")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def stop(self) -> None:
        """Signal the periodic monitor to exit after the current iteration."""
        self._stopped = True
        self._state_change_event.set()


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

availability_manager = AvailabilityManager()
