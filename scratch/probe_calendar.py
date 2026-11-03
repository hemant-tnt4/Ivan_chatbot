"""One-shot Google Calendar probe; prints only sanitized error details, never secrets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from google.auth.transport.requests import Request

from app.booking.calendar import (
    CalendarAuthorizationError,
    CalendarError,
    GoogleCalendarProvider,
)
from app.core.config import settings


def main() -> None:
    provider = GoogleCalendarProvider(settings)
    try:
        tz = provider.get_timezone()
        print(f"OK timezone={tz}")
        return
    except CalendarError as exc:
        print(f"CalendarError subclass={type(exc).__name__}")
        for attr in ("provider_status", "provider_code", "provider_message", "provider_reason"):
            print(f"  {attr}={getattr(exc, attr, None)!r}")
    except Exception as exc:  # noqa: BLE001
        print(f"Unexpected {type(exc).__name__}: {exc}")

    # Deeper diagnosis: try refreshing credentials directly to see auth failure verbatim type.
    try:
        from google.oauth2.credentials import Credentials

        credentials = Credentials(
            token=None,
            refresh_token=settings.GOOGLE_REFRESH_TOKEN.get_secret_value(),
            token_uri="https://oauth2.googleapis.com/token",
            client_id=settings.GOOGLE_CLIENT_ID,
            client_secret=settings.GOOGLE_CLIENT_SECRET.get_secret_value(),
            scopes=list(GoogleCalendarProvider.SCOPES),
        )
        credentials.refresh(Request())
        print("Direct credential refresh: OK")
    except Exception as exc:  # noqa: BLE001
        print(f"Direct credential refresh FAILED: {type(exc).__name__}")
        msg = str(exc)
        # Redact anything that could be a token/secret.
        import re

        msg = re.sub(r"\b[A-Za-z0-9_./+-]{32,}\b", "[redacted]", msg)
        print(f"  reason: {msg[:400]}")


if __name__ == "__main__":
    main()
