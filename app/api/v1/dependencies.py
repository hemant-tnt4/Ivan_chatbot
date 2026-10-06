"""API key authentication dependency for POST /api/v1/chat."""
import hmac
import logging
from fastapi import Header, HTTPException, status
from typing import Optional

from app.core.config import settings

logger = logging.getLogger("ai_engine")

_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Unauthorized",
)


def _auth_disabled_in_dev() -> bool:
    """Return True only when auth bypass is explicitly enabled in development."""
    return (
        settings.ENVIRONMENT == "development"
        and settings.IVAN_AUTH_DISABLED is True
    )


async def require_api_key(
    x_ivan_api_key: Optional[str] = Header(default=None, alias="X-Ivan-API-Key")
) -> None:
    """FastAPI dependency: enforce X-Ivan-API-Key on protected endpoints.

    Uses hmac.compare_digest to prevent timing-based key inference.
    Never logs the key or its expected value.

    Missing key  → HTTP 401  {"detail": "Unauthorized"}
    Wrong key    → HTTP 401  {"detail": "Unauthorized"}
    Correct key  → request proceeds normally
    """
    # Dev-only bypass (emits WARNING in lifespan, not here to avoid log spam)
    if _auth_disabled_in_dev():
        return

    expected = settings.IVAN_API_KEY.get_secret_value()

    # If IVAN_API_KEY is empty at runtime and auth is NOT disabled → deny all.
    if not expected:
        logger.error("IVAN_API_KEY is not configured. Denying all chat requests.")
        raise _UNAUTHORIZED

    if x_ivan_api_key is None:
        raise _UNAUTHORIZED

    try:
        if not hmac.compare_digest(
            x_ivan_api_key.encode("utf-8"),
            expected.encode("utf-8"),
        ):
            raise _UNAUTHORIZED
    except Exception:
        raise _UNAUTHORIZED
