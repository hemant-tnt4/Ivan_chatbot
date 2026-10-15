"""In-memory sliding-window rate limiter for POST /api/v1/chat.

Limitation
----------
This is a single-process, in-memory implementation.  State is NOT shared
across multiple container replicas and is lost on restart.  For multi-replica
deployments a Redis-backed limiter (e.g., slowapi with Redis) should replace
this module.

Two independent limits are enforced:
  - Per source IP:        IVAN_RATE_LIMIT_IP_PER_MINUTE  (default 20)
  - Per contact_id:       IVAN_RATE_LIMIT_CONTACT_PER_MINUTE (default 10)

Client-IP determination
-----------------------
When TRUST_PROXY_HEADERS=false (default), the direct TCP peer address is used.
When TRUST_PROXY_HEADERS=true, the leftmost non-private value in
X-Forwarded-For is used as the originating IP to prevent header spoofing
in typical single-proxy deployments.
"""

import time
import threading
from collections import defaultdict, deque
from typing import Deque, Optional

from fastapi import Request, HTTPException, status
from fastapi.responses import JSONResponse

from app.core.config import settings


# ------------------------------------------------------------------ #
# Sliding window store                                                 #
# ------------------------------------------------------------------ #

_lock = threading.Lock()
_ip_windows: dict[str, Deque[float]] = defaultdict(deque)
_contact_windows: dict[str, Deque[float]] = defaultdict(deque)

_WINDOW_SECONDS = 60.0


def _prune(window: Deque[float], now: float) -> None:
    """Remove timestamps older than the window."""
    cutoff = now - _WINDOW_SECONDS
    while window and window[0] <= cutoff:
        window.popleft()


def _retry_after(window: Deque[float]) -> int:
    """Seconds until the oldest entry expires."""
    if not window:
        return _WINDOW_SECONDS
    return max(1, int(_WINDOW_SECONDS - (time.monotonic() - window[0])) + 1)


# ------------------------------------------------------------------ #
# IP extraction                                                        #
# ------------------------------------------------------------------ #

def _get_client_ip(request: Request) -> str:
    """Determine client IP respecting TRUST_PROXY_HEADERS."""
    if settings.TRUST_PROXY_HEADERS:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            # Take the leftmost value (originating client, not intermediate proxies)
            ip = xff.split(",")[0].strip()
            if ip:
                return ip
    # Fall back to direct TCP peer address
    client = request.client
    if client:
        return client.host
    return "unknown"


# ------------------------------------------------------------------ #
# Rate limit check                                                     #
# ------------------------------------------------------------------ #

def check_rate_limits(request: Request, contact_id: Optional[str]) -> Optional[JSONResponse]:
    """Check IP and contact_id rate limits.

    Returns a JSONResponse(429) if exceeded, otherwise None.
    """
    now = time.monotonic()
    ip = _get_client_ip(request)

    ip_limit = settings.IVAN_RATE_LIMIT_IP_PER_MINUTE
    contact_limit = settings.IVAN_RATE_LIMIT_CONTACT_PER_MINUTE

    with _lock:
        # ---- IP limit ----
        ip_win = _ip_windows[ip]
        _prune(ip_win, now)
        if len(ip_win) >= ip_limit:
            retry = _retry_after(ip_win)
            return _too_many(retry)
        ip_win.append(now)

        # ---- contact_id limit ----
        if contact_id:
            c_win = _contact_windows[contact_id]
            _prune(c_win, now)
            if len(c_win) >= contact_limit:
                retry = _retry_after(c_win)
                return _too_many(retry)
            c_win.append(now)

    return None


def _too_many(retry_after_seconds: int) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"detail": "Rate limit exceeded. Please retry later."},
        headers={"Retry-After": str(retry_after_seconds)},
    )
