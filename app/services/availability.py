"""
Availability service for Ivan's OpenRouter canary / handshake monitoring.

Thread-safe async state manager that tracks whether Ivan (OpenRouter) is
reachable and healthy.  The public status surface is intentionally minimal:
only {"ivan_available": bool} is ever exposed externally.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


class AvailabilityStatus(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


@dataclass
class AvailabilitySnapshot:
    status: AvailabilityStatus
    check_in_progress: bool
    reason_code: str
    updated_at: datetime
    last_check_at: Optional[datetime]
    last_success_at: Optional[datetime]
    last_failure_at: Optional[datetime]


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


class AvailabilityManager:
    """Thread-safe async availability state manager for Ivan."""

    def __init__(self) -> None:
        self._status: AvailabilityStatus = AvailabilityStatus.UNAVAILABLE
        self._reason_code: str = "startup_handshake_pending"
        self._check_in_progress: bool = False
        self._updated_at: datetime = datetime.now(timezone.utc)
        self._last_check_at: Optional[datetime] = None
        self._last_success_at: Optional[datetime] = None
        self._last_failure_at: Optional[datetime] = None
        self._state_lock: asyncio.Lock = asyncio.Lock()
        self._handshake_lock: asyncio.Lock = asyncio.Lock()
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
            )

    async def get_public_status(self) -> dict:
        """Return the minimal public status dict."""
        async with self._state_lock:
            return {"ivan_available": self._status == AvailabilityStatus.AVAILABLE}

    # ------------------------------------------------------------------
    # State mutations (safe to call from anywhere, never raise)
    # ------------------------------------------------------------------

    async def mark_unavailable(self, reason_code: str) -> None:
        """Mark Ivan as unavailable.  Safe to call concurrently."""
        try:
            now = datetime.now(timezone.utc)
            async with self._state_lock:
                self._status = AvailabilityStatus.UNAVAILABLE
                self._reason_code = reason_code
                self._updated_at = now
                self._last_failure_at = now
        except Exception:
            logger.exception("mark_unavailable: unexpected error updating state")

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
            async with self._state_lock:
                self._status = AvailabilityStatus.AVAILABLE
                self._reason_code = "ok"
                self._check_in_progress = False
                self._updated_at = now
                self._last_success_at = now
        except Exception:
            logger.exception("complete_handshake_success: unexpected error updating state")
        finally:
            if self._handshake_lock.locked():
                self._handshake_lock.release()

    async def complete_handshake_failure(self, reason_code: str) -> None:
        """Record a failed canary and release the handshake lock."""
        try:
            now = datetime.now(timezone.utc)
            async with self._state_lock:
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

    async def run_handshake(self) -> None:
        """
        Perform a single OpenRouter canary call.

        Imports are deferred to avoid circular-import issues and to allow
        test mocks to be installed before the first call.
        """
        started = await self.begin_handshake()
        if not started:
            logger.debug("run_handshake: handshake already in progress, skipping")
            return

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
            return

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

        except asyncio.TimeoutError:
            logger.warning("run_handshake: timed out")
            reason_code = "openrouter_timeout"
            await self.complete_handshake_failure(reason_code)

        except ValueError:
            # Already logged above (empty response)
            logger.warning("run_handshake: empty canary response")
            await self.complete_handshake_failure(reason_code)

        except Exception as exc:
            # Sanitize: map exception type to a reason code without leaking body.
            exc_type = type(exc).__name__
            try:
                import httpx  # noqa: PLC0415
                if isinstance(exc, httpx.TimeoutException):
                    reason_code = "openrouter_timeout"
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
                    pass  # cleanup errors must never propagate

    # ------------------------------------------------------------------
    # Periodic monitor
    # ------------------------------------------------------------------

    async def run_periodic_monitor(self) -> None:
        """
        Infinite loop: sleep, then run a canary handshake.

        Catches all per-iteration exceptions (logs them, continues).
        Exits cleanly when CancelledError is raised or _stopped is True.
        """
        from app.core.config import settings  # noqa: PLC0415

        logger.info("run_periodic_monitor: starting")
        while not self._stopped:
            try:
                await asyncio.sleep(settings.IVAN_HANDSHAKE_INTERVAL_SECONDS)
            except asyncio.CancelledError:
                logger.info("run_periodic_monitor: cancelled during sleep, stopping")
                raise

            if self._stopped:
                break

            try:
                await self.run_handshake()
            except asyncio.CancelledError:
                logger.info("run_periodic_monitor: cancelled during handshake, stopping")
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


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

availability_manager = AvailabilityManager()
