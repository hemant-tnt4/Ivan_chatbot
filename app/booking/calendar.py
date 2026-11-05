"""Google Calendar adapter used by the deterministic appointment workflow."""

import json
import re
from datetime import datetime
from typing import Any, Protocol

from app.core.config import Settings, settings


class CalendarError(Exception):
    """Sanitized calendar provider error."""


class CalendarNotConfigured(CalendarError):
    """Required Google Calendar OAuth settings are missing."""


class CalendarAuthorizationError(CalendarError):
    """Google rejected the configured OAuth credentials."""

    def __init__(
        self,
        message: str,
        *,
        provider_status: int | None = None,
        provider_code: str | None = None,
        provider_message: str | None = None,
        provider_reason: str | None = None
    ):
        super().__init__(message)
        self.provider_status = provider_status
        self.provider_code = provider_code
        self.provider_message = provider_message
        self.provider_reason = provider_reason


class CalendarRateLimitError(CalendarError):
    """Google Calendar rate-limited the request."""


class CalendarEventNotFound(CalendarError):
    """The stable idempotent event ID does not exist in Google Calendar."""


class CalendarUnavailableError(CalendarError):
    """Google Calendar could not complete the request."""

    def __init__(
        self,
        message: str,
        *,
        provider_status: int | None = None,
        provider_code: str | None = None,
    ):
        super().__init__(message)
        self.provider_status = provider_status
        self.provider_code = provider_code


class CalendarProvider(Protocol):
    def get_timezone(self) -> str: ...

    def get_busy_periods(
        self,
        start: datetime,
        end: datetime
    ) -> list[tuple[datetime, datetime]]: ...

    def create_event(self, event: dict[str, Any]) -> dict[str, Any]: ...

    def get_event(self, event_id: str) -> dict[str, Any]: ...

    def list_events(self, start: datetime, end: datetime) -> list[dict[str, Any]]: ...

    def update_event(self, event_id: str, event: dict[str, Any]) -> dict[str, Any]: ...

    def delete_event(self, event_id: str) -> None: ...


class GoogleCalendarProvider:
    """Google Calendar OAuth adapter; credentials are supplied only by settings."""

    SCOPES = (
        "https://www.googleapis.com/auth/calendar.freebusy",
        "https://www.googleapis.com/auth/calendar.events",
        "https://www.googleapis.com/auth/calendar.readonly",
    )

    def __init__(
        self,
        config: Settings = settings,
        service: Any = None
    ):
        self.config = config
        self._calendar_service = service

    def get_timezone(self) -> str:
        calendar = self._execute(
            lambda service: service.calendars().get(
                calendarId=self._calendar_id()
            ).execute()
        )
        timezone_name = calendar.get("timeZone")
        if not timezone_name:
            raise CalendarUnavailableError(
                "The configured calendar has no timezone."
            )
        return timezone_name

    def get_busy_periods(
        self,
        start: datetime,
        end: datetime
    ) -> list[tuple[datetime, datetime]]:
        result = self._execute(
            lambda service: service.freebusy().query(body={
                "timeMin": start.isoformat(),
                "timeMax": end.isoformat(),
                "items": [{"id": self._calendar_id()}],
            }).execute()
        )
        calendar_data = result.get("calendars", {}).get(self._calendar_id(), {})
        if calendar_data.get("errors"):
            raise CalendarUnavailableError(
                "Google Calendar could not read availability."
            )
        return [
            (
                datetime.fromisoformat(item["start"].replace("Z", "+00:00")),
                datetime.fromisoformat(item["end"].replace("Z", "+00:00"))
            )
            for item in calendar_data.get("busy", [])
        ]

    def create_event(self, event: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._calendar_service_or_create().events().insert(
                calendarId=self._calendar_id(),
                body=event,
                sendUpdates="all"
            ).execute()
        except CalendarError:
            raise
        except Exception as exc:
            if self._status_code(exc) == 409 and event.get("id"):
                return self.get_event(event["id"])
            self._raise_provider_error(exc)

    def get_event(self, event_id: str) -> dict[str, Any]:
        try:
            return self._execute(
                lambda service: service.events().get(
                calendarId=self._calendar_id(),
                eventId=event_id
                ).execute()
            )
        except CalendarError as exc:
            if self._status_code(exc.__cause__) == 404:
                raise CalendarEventNotFound(
                    "The idempotent calendar event does not exist."
                ) from exc
            raise

    def list_events(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        result = self._execute(
            lambda service: service.events().list(
                calendarId=self._calendar_id(),
                timeMin=start.isoformat(),
                timeMax=end.isoformat(),
                singleEvents=True,
                orderBy="startTime"
            ).execute()
        )
        return result.get("items", [])

    def update_event(self, event_id: str, event: dict[str, Any]) -> dict[str, Any]:
        return self._execute(
            lambda service: service.events().patch(
                calendarId=self._calendar_id(),
                eventId=event_id,
                body=event,
                sendUpdates="all"
            ).execute()
        )

    def delete_event(self, event_id: str) -> None:
        try:
            self._execute(
                lambda service: service.events().delete(
                    calendarId=self._calendar_id(),
                    eventId=event_id,
                    sendUpdates="all"
                ).execute()
            )
        except CalendarError as exc:
            if self._status_code(exc.__cause__) == 404:
                return
            raise

    def _calendar_id(self) -> str:
        if not self.config.GOOGLE_CALENDAR_ID.strip():
            raise CalendarNotConfigured("Google Calendar is not configured.")
        return self.config.GOOGLE_CALENDAR_ID.strip()

    def _calendar_service_or_create(self):
        if self._calendar_service is not None:
            return self._calendar_service

        required = (
            self.config.GOOGLE_CLIENT_ID.strip(),
            self.config.GOOGLE_CLIENT_SECRET.get_secret_value().strip(),
            self.config.GOOGLE_REFRESH_TOKEN.get_secret_value().strip(),
        )
        if not all(required):
            raise CalendarNotConfigured("Google Calendar is not configured.")

        from google.auth.exceptions import GoogleAuthError
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        try:
            credentials = Credentials(
                token=None,
                refresh_token=self.config.GOOGLE_REFRESH_TOKEN.get_secret_value(),
                token_uri="https://oauth2.googleapis.com/token",
                client_id=self.config.GOOGLE_CLIENT_ID,
                client_secret=self.config.GOOGLE_CLIENT_SECRET.get_secret_value(),
                scopes=list(self.SCOPES)
            )
            credentials.refresh(Request())
            self._calendar_service = build(
                "calendar",
                "v3",
                credentials=credentials,
                cache_discovery=False
            )
            return self._calendar_service
        except GoogleAuthError as exc:
            details = self._provider_error_details(exc)
            raise CalendarAuthorizationError(
                "Google Calendar authorization failed.",
                **details
            ) from exc
        except Exception as exc:
            self._raise_provider_error(exc)

    def _execute(self, operation):
        try:
            return operation(self._calendar_service_or_create())
        except CalendarError:
            raise
        except Exception as exc:
            self._raise_provider_error(exc)

    @staticmethod
    def _status_code(error: Exception) -> int | None:
        return getattr(getattr(error, "resp", None), "status", None)

    @classmethod
    def _provider_error_details(cls, error: Exception) -> dict[str, Any]:
        exceptions = []
        current = error
        while (
            current is not None
            and len(exceptions) < 6
            and all(current is not candidate for candidate in exceptions)
        ):
            exceptions.append(current)
            current = current.__cause__ or current.__context__

        status_code = None
        payload = None
        for candidate in exceptions:
            status_code = cls._status_code(candidate) or status_code
            payload = cls._exception_payload(candidate)
            if payload is not None:
                break

        code = None
        message = None
        reason = None
        if payload:
            provider_error = payload.get("error")
            if isinstance(provider_error, str):
                code = provider_error
            elif isinstance(provider_error, dict):
                status_code = provider_error.get("code", status_code)
                code = provider_error.get("status") or provider_error.get("code_name")
                message = provider_error.get("message")
                errors = provider_error.get("errors")
                if isinstance(errors, list):
                    reasons = []
                    messages = []
                    for item in errors:
                        if not isinstance(item, dict):
                            continue
                        item_reason = cls._safe_provider_value(item.get("reason"))
                        if item_reason:
                            reasons.append(item_reason)
                        item_message = cls._safe_provider_message(item.get("message"))
                        if item_message:
                            messages.append(item_message)
                    reason = ",".join(dict.fromkeys(reasons)) or None
                    if not message and messages:
                        message = "; ".join(dict.fromkeys(messages))

        if message is None:
            message = payload.get("error_description") if payload else None
        if message is None and not payload:
            message = str(next(
                (
                    candidate for candidate in exceptions
                    if candidate.args
                ),
                error
            ))

        if code is None and not payload:
            for candidate in exceptions:
                match = re.match(
                    r"^\s*([A-Za-z][A-Za-z0-9_.-]{0,63})\s*:",
                    str(candidate)
                )
                if match:
                    code = match.group(1)
                    break

        return {
            "provider_status": status_code if isinstance(status_code, int) else None,
            "provider_code": cls._safe_provider_value(code),
            "provider_message": cls._safe_provider_message(message),
            "provider_reason": cls._safe_provider_value(reason),
        }

    @staticmethod
    def _exception_payload(error: Exception) -> dict[str, Any] | None:
        for argument in getattr(error, "args", ()):
            if isinstance(argument, dict):
                return argument

        content = getattr(error, "content", None)
        if not content:
            return None
        try:
            if isinstance(content, bytes):
                content = content.decode("utf-8")
            decoded = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return None
        return decoded if isinstance(decoded, dict) else None

    @staticmethod
    def _safe_provider_value(value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        if re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value):
            return value
        return None

    @staticmethod
    def _safe_provider_message(value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        message = value
        message = re.sub(r"https?://\S+", "[url]", message)
        message = re.sub(
            r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            "[email]",
            message,
            flags=re.IGNORECASE
        )
        message = re.sub(
            r"\b[A-Za-z0-9_./+-]{32,}\b",
            "[redacted]",
            message
        )
        message = re.sub(r"\s+", " ", message).strip()
        return message[:240] or None

    @classmethod
    def _raise_provider_error(cls, error: Exception):
        status_code = cls._status_code(error)
        if status_code in (401, 403):
            details = cls._provider_error_details(error)
            raise CalendarAuthorizationError(
                "Google Calendar authorization failed.",
                **details
            ) from error
        if status_code == 429:
            raise CalendarRateLimitError(
                "Google Calendar rate limit was reached."
            ) from error
        details = cls._provider_error_details(error)
        raise CalendarUnavailableError(
            "Google Calendar is temporarily unavailable.",
            provider_status=details["provider_status"],
            provider_code=details["provider_code"],
        ) from error
