from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from app.booking.calendar import (
    CalendarNotConfigured,
    GoogleCalendarProvider,
)
from app.core.config import Settings


def _provider_with_mock_service():
    service = MagicMock()
    config = Settings(_env_file=None, GOOGLE_CALENDAR_ID="nav-calendar@example.com")
    return GoogleCalendarProvider(config, service=service), service


def test_google_calendar_reads_timezone_from_configured_calendar():
    provider, service = _provider_with_mock_service()
    service.calendars.return_value.get.return_value.execute.return_value = {
        "timeZone": "Asia/Kolkata"
    }

    assert provider.get_timezone() == "Asia/Kolkata"
    service.calendars.return_value.get.assert_called_once_with(
        calendarId="nav-calendar@example.com"
    )


def test_google_calendar_freebusy_returns_actual_busy_periods():
    provider, service = _provider_with_mock_service()
    service.freebusy.return_value.query.return_value.execute.return_value = {
        "calendars": {
            "nav-calendar@example.com": {
                "busy": [{
                    "start": "2026-10-09T03:30:00Z",
                    "end": "2026-10-09T04:00:00Z"
                }]
            }
        }
    }
    start = datetime(2026, 10, 9, 3, tzinfo=timezone.utc)
    end = datetime(2026, 10, 9, 12, tzinfo=timezone.utc)

    busy = provider.get_busy_periods(start, end)

    assert busy == [(
        datetime(2026, 10, 9, 3, 30, tzinfo=timezone.utc),
        datetime(2026, 10, 9, 4, 0, tzinfo=timezone.utc)
    )]
    service.freebusy.return_value.query.assert_called_once()


def test_google_calendar_lists_events_for_reschedule_conflict_checks():
    provider, service = _provider_with_mock_service()
    expected = [{"id": "event-1", "status": "confirmed"}]
    service.events.return_value.list.return_value.execute.return_value = {"items": expected}
    start = datetime(2026, 10, 9, 3, tzinfo=timezone.utc)
    end = datetime(2026, 10, 9, 3, 30, tzinfo=timezone.utc)

    events = provider.list_events(start, end)

    assert events == expected
    service.events.return_value.list.assert_called_once_with(
        calendarId="nav-calendar@example.com",
        timeMin=start.isoformat(),
        timeMax=end.isoformat(),
        singleEvents=True,
        orderBy="startTime"
    )


def test_google_calendar_updates_and_deletes_events():
    provider, service = _provider_with_mock_service()
    event = {"id": "event-1", "summary": "Updated appointment"}
    service.events.return_value.patch.return_value.execute.return_value = event

    assert provider.update_event("event-1", event) == event
    provider.delete_event("event-1")

    service.events.return_value.patch.assert_called_once_with(
        calendarId="nav-calendar@example.com",
        eventId="event-1",
        body=event,
        sendUpdates="all"
    )
    service.events.return_value.delete.assert_called_once_with(
        calendarId="nav-calendar@example.com",
        eventId="event-1",
        sendUpdates="all"
    )


def test_google_calendar_does_not_construct_client_without_oauth_settings():
    provider = GoogleCalendarProvider(Settings(_env_file=None))

    with pytest.raises(CalendarNotConfigured):
        provider.get_timezone()


def test_google_oauth_refresh_error_exposes_only_safe_error_code():
    from google.auth.exceptions import RefreshError

    provider = GoogleCalendarProvider(Settings(_env_file=None))
    error = RefreshError(
        "invalid_grant: token response",
        {"error": "invalid_grant", "error_description": "sensitive response detail"}
    )

    assert provider._provider_error_details(error) == {
        "provider_status": None,
        "provider_code": "invalid_grant",
        "provider_message": "sensitive response detail",
        "provider_reason": None
    }


def test_google_api_authorization_error_extracts_status_and_reason():
    import json

    class FakeHttpError(Exception):
        resp = type("Response", (), {"status": 403})()
        content = json.dumps({
            "error": {
                "code": 403,
                "status": "PERMISSION_DENIED",
                "message": "Denied person@example.com https://example.test/token "
                + ("a" * 48),
                "errors": [{"reason": "insufficientPermissions"}]
            }
        }).encode()

    wrapped_error = RuntimeError("calendar request failed")
    wrapped_error.__cause__ = FakeHttpError()
    details = GoogleCalendarProvider._provider_error_details(wrapped_error)

    assert details == {
        "provider_status": 403,
        "provider_code": "PERMISSION_DENIED",
        "provider_message": "Denied [email] [url] [redacted]",
        "provider_reason": "insufficientPermissions"
    }


def test_google_api_error_message_is_sanitized_and_bounded():
    import json

    class FakeHttpError(Exception):
        resp = type("Response", (), {"status": 403})()
        content = json.dumps({
            "error": {
                "status": "PERMISSION_DENIED",
                "message": "Access denied for user person@example.com at "
                "https://example.test/?token=hidden "
                "with credential " + ("a" * 48),
                "errors": [{"reason": "accessNotConfigured"}]
            }
        }).encode()

    details = GoogleCalendarProvider._provider_error_details(FakeHttpError())

    assert details["provider_message"] == (
        "Access denied for user [email] at [url] with credential [redacted]"
    )
    assert details["provider_reason"] == "accessNotConfigured"
