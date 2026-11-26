from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import uuid

import httpx
import pytest

from app.booking.email_otp import EmailOTPError, EmailOTPService, _hash_otp
from app.booking.email_provider import BrevoEmailProvider, EmailDeliveryError
from app.core.config import Settings


def test_otp_hash_is_salted_and_not_plaintext():
    first = _hash_otp("004281", "a" * 32)
    second = _hash_otp("004281", "b" * 32)
    assert first != "004281"
    assert first != second


def test_email_template_has_escaped_code_and_expected_copy():
    html = EmailOTPService._email_html("<12345")
    assert "&lt;12345" in html
    assert "five minutes" in html
    assert "Do not share" in html
    assert "ignore this email" in html


@pytest.mark.asyncio
async def test_brevo_accepts_success_response_without_claiming_delivery():
    transport = httpx.MockTransport(lambda request: httpx.Response(201, json={"messageId": "abc"}))
    async with httpx.AsyncClient(transport=transport) as client:
        provider = BrevoEmailProvider(
            Settings(_env_file=None, BREVO_API_KEY="secret", EMAIL_FROM_ADDRESS="ivan@example.com"), client
        )
        assert await provider.send_transactional_email("user@example.com", "Subject", "<p>Code</p>") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [
    httpx.Response(401, json={"message": "api-key secret"}),
    httpx.Response(500, text="unavailable"),
    httpx.Response(201, text="not-json"),
])
async def test_brevo_rejects_errors_and_invalid_responses(response):
    transport = httpx.MockTransport(lambda request: response)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = BrevoEmailProvider(
            Settings(_env_file=None, BREVO_API_KEY="secret", EMAIL_FROM_ADDRESS="ivan@example.com"), client
        )
        with pytest.raises(EmailDeliveryError) as error:
            await provider.send_transactional_email("user@example.com", "Subject", "<p>Code</p>")
        assert "secret" not in str(error.value)


@pytest.mark.asyncio
async def test_otp_incorrect_then_correct_and_reuse_prevented():
    row = SimpleNamespace(
        session_hash="session-hash", email="user@example.com", verified_at=None,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5), attempts=0,
        otp_salt="a" * 32, otp_hash=_hash_otp("004281", "a" * 32),
    )
    db = AsyncMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = row
    db.execute.return_value = result
    svc = EmailOTPService(db)
    svc._resolve_booking = AsyncMock(return_value=(SimpleNamespace(id="booking"), "session-hash"))

    with pytest.raises(EmailOTPError, match="invalid"):
        await svc.verify("opaque-token", "USER@example.com", "111111")
    assert row.attempts == 1
    await svc.verify("opaque-token", "user@example.com", "004281")
    assert row.verified_at is not None
    assert row.otp_hash == ""
    with pytest.raises(EmailOTPError, match="already verified"):
        await svc.verify("opaque-token", "user@example.com", "004281")


@pytest.mark.asyncio
async def test_appointment_bound_verification_resolves_exact_session_booking_and_email():
    db = AsyncMock()
    svc = EmailOTPService(db)
    booking_id = uuid.uuid4()
    booking = SimpleNamespace(id=booking_id)
    svc._resolve_booking_by_id = AsyncMock(return_value=(booking, "session-hash"))
    svc._verify_for_booking = AsyncMock()

    await svc.verify_for_appointment("opaque-token", booking_id, "USER@example.com", "004281")

    svc._resolve_booking_by_id.assert_awaited_once_with(
        "opaque-token", booking_id, "user@example.com"
    )
    svc._verify_for_booking.assert_awaited_once_with(
        booking, "session-hash", "user@example.com", "004281"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("resend", [False, True])
async def test_send_for_appointment_preserves_cooldown_even_for_resend(resend):
    now = datetime.now(timezone.utc)
    row = SimpleNamespace(
        email="user@example.com", created_at=now - timedelta(seconds=10),
        verified_at=None, otp_hash="existing-hash", otp_salt="a" * 32,
    )
    db = AsyncMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = row
    db.execute.return_value = result
    config = Settings(
        _env_file=None,
        BREVO_API_KEY="test-key",
        EMAIL_FROM_ADDRESS="ivan@example.com",
        EMAIL_OTP_RESEND_COOLDOWN=60,
    )
    provider = MagicMock()
    provider.send_transactional_email = AsyncMock()
    svc = EmailOTPService(db, provider=provider, config=config)
    booking = SimpleNamespace(id=uuid.uuid4())
    svc._resolve_booking_by_id = AsyncMock(return_value=(booking, "session-hash"))

    with pytest.raises(EmailOTPError, match="wait") as error:
        await svc.send_for_appointment("opaque-session", booking.id, "user@example.com", resend=resend)

    assert error.value.code == "resend_cooldown"
    provider.send_transactional_email.assert_not_awaited()
    db.flush.assert_not_awaited()
    db.commit.assert_not_awaited()
    assert row.otp_hash == "existing-hash"


@pytest.mark.asyncio
async def test_expired_appointment_code_can_be_rotated_after_cooldown():
    now = datetime.now(timezone.utc)
    old_hash = _hash_otp("004281", "a" * 32)
    row = SimpleNamespace(
        email="user@example.com", created_at=now - timedelta(minutes=2),
        verified_at=None, otp_hash=old_hash, otp_salt="a" * 32,
        expires_at=now - timedelta(seconds=1), attempts=4, session_hash="old-session",
    )
    db = AsyncMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = row
    db.execute.return_value = result
    config = Settings(
        _env_file=None,
        BREVO_API_KEY="test-key",
        EMAIL_FROM_ADDRESS="ivan@example.com",
        EMAIL_OTP_RESEND_COOLDOWN=60,
    )
    provider = MagicMock()
    provider.send_transactional_email = AsyncMock(return_value=True)
    svc = EmailOTPService(db, provider=provider, config=config)
    booking = SimpleNamespace(id=uuid.uuid4())
    svc._resolve_booking_by_id = AsyncMock(return_value=(booking, "session-hash"))

    await svc.send_for_appointment("opaque-session", booking.id, "user@example.com", resend=True)

    assert row.otp_hash != old_hash
    assert row.session_hash == "session-hash"
    assert row.attempts == 0
    assert row.verified_at is None
    assert row.expires_at > datetime.now(timezone.utc)
    assert row.created_at > now
    provider.send_transactional_email.assert_awaited_once()
    db.flush.assert_awaited_once()
    db.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_provider_false_is_not_reported_as_accepted_otp_submission():
    db = AsyncMock()
    db.add = MagicMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = None
    db.execute.return_value = result
    provider = MagicMock()
    provider.send_transactional_email = AsyncMock(return_value=False)
    config = Settings(
        _env_file=None,
        BREVO_API_KEY="test-key",
        EMAIL_FROM_ADDRESS="ivan@example.com",
        EMAIL_OTP_RESEND_COOLDOWN=1,
    )
    service = EmailOTPService(db, provider=provider, config=config)
    booking = SimpleNamespace(id=uuid.uuid4())
    service._resolve_booking_by_id = AsyncMock(return_value=(booking, "session-hash"))

    with pytest.raises(EmailOTPError) as error:
        await service.send_for_appointment("opaque-session", booking.id, "user@example.com")

    assert error.value.code == "email_unavailable"
    assert "could not submit" in str(error.value).lower()
    db.commit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("changes, error", [
    ({"expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)}, "expired"),
    ({"attempts": 5}, "Too many"),
    ({"session_hash": "different"}, "invalid"),
    ({"email": "other@example.com"}, "invalid"),
])
async def test_otp_expiry_attempt_cap_and_binding(changes, error):
    fields = dict(
        session_hash="session-hash", email="user@example.com", verified_at=None,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5), attempts=0,
        otp_salt="a" * 32, otp_hash=_hash_otp("004281", "a" * 32),
    )
    fields.update(changes)
    row = SimpleNamespace(**fields)
    db = AsyncMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = row
    db.execute.return_value = result
    svc = EmailOTPService(db)
    svc._resolve_booking = AsyncMock(return_value=(SimpleNamespace(id="booking"), "session-hash"))

    with pytest.raises(EmailOTPError, match=error):
        await svc.verify("opaque-token", "user@example.com", "004281")

