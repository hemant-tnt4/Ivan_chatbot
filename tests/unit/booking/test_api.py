from types import SimpleNamespace
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from app.api.v1 import dependencies
from app.booking.schemas import (
    AppointmentAvailability,
    BookingState,
)
from app.booking.service import SlotUnavailable
from app.db.session import get_db_session
from app.main import app


@pytest.fixture
def appointment_api_key(monkeypatch):
    monkeypatch.setattr(
        dependencies.settings,
        "IVAN_API_KEY",
        SecretStr("test-appointment-api-key")
    )
    monkeypatch.setattr(dependencies.settings, "IVAN_AUTH_DISABLED", False)


@pytest.mark.asyncio
async def test_start_appointment_returns_owned_context_ids(monkeypatch, appointment_api_key):
    conversation_id = uuid4()
    booking_id = uuid4()
    session_id = "s" * 32
    token_hash = "a" * 64

    class GuestSessionsStub:
        def __init__(self, _db):
            pass

        async def resolve(self, _supplied_session_id):
            return SimpleNamespace(
                session_id=session_id,
                token_hash=token_hash
            )

    class ConversationContextStub:
        def __init__(self, _db):
            pass

        async def get_or_create_conversation_context(
            self,
            _session_id,
            owner_session_hash
        ):
            assert owner_session_hash == token_hash
            return SimpleNamespace(
                conversation_id=str(conversation_id),
                owner_session_hash=token_hash
            )

    class BookingServiceStub:
        def __init__(self, _db):
            pass

        async def start_booking(self, actual_conversation_id, details):
            assert actual_conversation_id == conversation_id
            assert details.name == "Anish Example"
            return SimpleNamespace(
                id=booking_id,
                state=BookingState.READY_FOR_AVAILABILITY
            )

    async def override_db_session():
        yield object()

    monkeypatch.setattr(
        "app.api.v1.appointments.GuestSessionService",
        GuestSessionsStub
    )
    monkeypatch.setattr(
        "app.api.v1.appointments.ConversationContextService",
        ConversationContextStub
    )
    monkeypatch.setattr(
        "app.api.v1.appointments.AppointmentBookingService",
        BookingServiceStub
    )
    app.dependency_overrides[get_db_session] = override_db_session
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/v1/appointments/start",
                headers={"X-Ivan-API-Key": "test-appointment-api-key"},
                json={
                    "name": "Anish Example",
                    "email": "anish@example.com",
                    "phone": "+14155552671",
                    "company_name": "Example Organization",
                    "issue": "AI strategy discussion"
                }
            )
    finally:
        app.dependency_overrides.pop(get_db_session, None)

    assert response.status_code == 200
    assert response.json() == {
        "booking_id": str(booking_id),
        "conversation_id": str(conversation_id),
        "session_id": session_id,
        "state": "READY_FOR_AVAILABILITY"
    }


def test_direct_appointment_api_routes_are_registered():
    route_paths = set(app.openapi()["paths"])

    assert {
        "/api/v1/appointments/start",
        "/api/v1/appointments/availability",
        "/api/v1/appointments/book",
        "/api/v1/appointments/reschedule",
        "/api/v1/appointments/cancel",
        "/api/v1/verification/email/send",
        "/api/v1/verification/email/resend",
        "/api/v1/verification/email/verify",
        "/api/v1/verification/status",
    } <= route_paths


@pytest.mark.asyncio
async def test_conflicting_booking_slot_returns_http_409(
    monkeypatch,
    appointment_api_key
):
    booking_id = uuid4()
    conversation_id = uuid4()
    availability = AppointmentAvailability(
        booking_id=booking_id,
        timezone="UTC",
        slots=[]
    )

    class BookingServiceStub:
        def __init__(self, _db):
            pass

        async def book_selected_slot(self, *_args):
            raise SlotUnavailable(availability)

    async def override_db_session():
        yield object()

    monkeypatch.setattr(
        "app.api.v1.appointments.AppointmentBookingService",
        BookingServiceStub
    )
    app.dependency_overrides[get_db_session] = override_db_session
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/v1/appointments/book",
                headers={"X-Ivan-API-Key": "test-appointment-api-key"},
                json={
                    "booking_id": str(booking_id),
                    "conversation_id": str(conversation_id),
                    "session_id": "test-session-token-" + ("x" * 24),
                    "start_time": "2030-01-02T09:00:00+00:00",
                    "timezone": "UTC"
                }
            )
    finally:
        app.dependency_overrides.pop(get_db_session, None)

    assert response.status_code == 409
    assert response.json()["detail"]["error"] == "slot_unavailable"
