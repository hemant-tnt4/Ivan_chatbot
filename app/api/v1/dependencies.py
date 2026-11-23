"""Shared API authentication dependencies."""

import hmac
from typing import Optional

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import Settings, settings
from app.core.logging import logger

_api_key_header = APIKeyHeader(name="X-Ivan-API-Key", auto_error=False)


def validate_auth_configuration(config: Settings = settings) -> None:
    """Fail startup for unsafe or incomplete authentication configuration."""
    api_key = config.IVAN_API_KEY.get_secret_value().strip()

    if config.IVAN_AUTH_DISABLED:
        if config.ENVIRONMENT != "development":
            raise RuntimeError("IVAN_AUTH_DISABLED may only be enabled in development.")
        logger.warning("Ivan API authentication is disabled for development.")
        return

    if not api_key and config.ENVIRONMENT != "development":
        raise RuntimeError("IVAN_API_KEY must be configured when authentication is enabled.")
    if not api_key:
        logger.warning("IVAN_API_KEY is not configured; protected API requests will be rejected.")


async def require_api_key(
    api_key: Optional[str] = Security(_api_key_header),
    x_ivan_api_key: Optional[str] = None
) -> None:
    """Require the configured X-Ivan-API-Key unless development auth is disabled."""
    if settings.IVAN_AUTH_DISABLED and settings.ENVIRONMENT == "development":
        return

    raw_key = x_ivan_api_key if x_ivan_api_key is not None else api_key
    provided_key = raw_key if isinstance(raw_key, str) else None
    expected_key = settings.IVAN_API_KEY.get_secret_value()
    if not expected_key or provided_key is None or not hmac.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "ApiKey"}
        )
