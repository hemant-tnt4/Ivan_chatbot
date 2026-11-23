from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.services.availability import availability_manager

router = APIRouter(tags=["Availability"])


@router.get("/ivan/status")
async def ivan_status() -> JSONResponse:
    """
    Public, unauthenticated endpoint that reports whether Ivan is available.

    Returns HTTP 200 in all states.
    Response body contains:
      - ivan_available (bool): true if available, false if unavailable or in maintenance
      - maintenance_mode (bool): true only if recovery retries were exhausted
      - message (str, optional): user-safe message included when maintenance_mode is true

    No internal state, reason codes, timestamps, or provider details are exposed.
    """
    public_status = await availability_manager.get_public_status()
    return JSONResponse(
        content=public_status,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )
