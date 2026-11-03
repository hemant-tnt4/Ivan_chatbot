"""Persistent, one-time email verification for appointment bookings."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from html import escape
from typing import Optional

from email_validator import EmailNotValidError, validate_email
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.booking.email_provider import BrevoEmailProvider, EmailDeliveryError
from app.core.config import Settings, settings
from app.booking.schemas import BookingState
from app.db.models import AppointmentModel, ConversationModel, EmailOTPVerificationModel, GuestSessionModel
from app.conversation.guest_sessions import hash_session_token


class EmailOTPError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def normalize_email(value: str) -> str:
    try:
        return validate_email(value, check_deliverability=False).normalized.lower()
    except EmailNotValidError as exc:
        raise EmailOTPError("invalid_email", "Please provide a valid email address.", 422) from exc


def _hash_otp(otp: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", otp.encode(), bytes.fromhex(salt), 200_000).hex()


def redact_otp_codes(text: str) -> str:
    """Redact standalone six-digit codes before chat text reaches logs."""
    return re.sub(r"(?<!\d)\d{6}(?!\d)", "[redacted code]", text or "")


class EmailOTPService:
    def __init__(self, session: AsyncSession, provider: BrevoEmailProvider | None = None, config: Settings = settings):
        self.session = session
        self.config = config
        self.provider = provider or BrevoEmailProvider(config)

    async def _resolve_booking(self, session_id: str, email: str):
        token_hash = hash_session_token(session_id)
        now = datetime.now(timezone.utc)
        guest = await self.session.get(GuestSessionModel, token_hash)
        if guest is None or guest.expires_at <= now:
            raise EmailOTPError("invalid_session", "Appointment session is not available.", 404)
        result = await self.session.execute(
            select(AppointmentModel, ConversationModel)
            .join(ConversationModel, AppointmentModel.conversation_id == ConversationModel.id)
            .where(
                ConversationModel.owner_session_hash == token_hash,
                AppointmentModel.status == "pending",
                AppointmentModel.email == email,
            )
            .order_by(AppointmentModel.updated_at.desc())
            .limit(1)
            .with_for_update(of=AppointmentModel)
        )
        pair = result.first()
        if pair is None:
            raise EmailOTPError("booking_not_found", "No active appointment matches this session and email.", 404)
        return pair[0], token_hash

    async def _resolve_booking_by_id(self, session_id: str, booking_id: uuid.UUID, email: str):
        """Resolve an exact pending booking and prove its ownership by this session."""
        token_hash = hash_session_token(session_id)
        now = datetime.now(timezone.utc)
        guest = await self.session.get(GuestSessionModel, token_hash)
        if guest is None or guest.expires_at <= now:
            raise EmailOTPError("invalid_session", "Appointment session is not available.", 404)
        result = await self.session.execute(
            select(AppointmentModel)
            .join(ConversationModel, AppointmentModel.conversation_id == ConversationModel.id)
            .where(
                AppointmentModel.id == booking_id,
                AppointmentModel.status == "pending",
                AppointmentModel.email == email,
                ConversationModel.owner_session_hash == token_hash,
            )
            .with_for_update(of=AppointmentModel)
        )
        booking = result.scalar_one_or_none()
        if booking is None:
            raise EmailOTPError("booking_not_found", "No active appointment matches this session and email.", 404)
        return booking, token_hash

    @staticmethod
    def _email_html(otp: str, link: Optional[str] = None) -> str:
        code = escape(otp)
        link_block = ""
        instruction = "Please use the verification code below to verify your email address in chat:"
        if link:
            instruction = "You can verify your email by clicking the link below or by copying the OTP code:"
            link_block = f"""<div style="text-align:center;margin:24px 0">
  <a href="{escape(link)}" style="background:#2563eb;color:#ffffff;text-decoration:none;padding:12px 24px;border-radius:6px;font-size:16px;font-weight:bold;display:inline-block">Click here to verify email</a>
</div>
<p style="font-size:12px;color:#64748b;text-align:center;word-break:break-all">Or click this link directly:<br><a href="{escape(link)}" style="color:#2563eb">{escape(link)}</a></p>"""
        return f"""<!doctype html><html><body style="margin:0;background:#f4f6f8;font-family:Arial,sans-serif;color:#17202a">
<table role="presentation" width="100%" cellspacing="0" cellpadding="0"><tr><td align="center" style="padding:32px 12px">
<table role="presentation" width="100%" style="max-width:560px;background:#fff;border-radius:12px;padding:32px">
<tr><td><p style="color:#52606d">Ivan · Nav Thethi's AI Digital Twin</p><h1 style="font-size:22px">Verify your email address</h1>
<p>Hello,</p><p>You requested an appointment with Nav Thethi. {instruction}</p>
{link_block}
<p style="text-align:center;font-size:14px;color:#64748b;margin-top:20px">Verification Code (OTP):</p>
<p style="font-size:32px;letter-spacing:8px;font-weight:bold;text-align:center;padding:16px;background:#f4f6f8">{code}</p>
<p>This code expires in five minutes. Do not share it with anyone. If you did not request this appointment, you can ignore this email.</p>
<p style="color:#687684;font-size:13px">Ivan · Nav Thethi's AI Digital Twin</p></td></tr></table></td></tr></table></body></html>"""

    async def send(self, session_id: str, raw_email: str, *, resend: bool = False) -> None:
        email = normalize_email(raw_email)
        booking, token_hash = await self._resolve_booking(session_id, email)
        await self._send_for_booking(booking, token_hash, email)

    async def send_for_appointment(
        self, session_id: str, booking_id: uuid.UUID, raw_email: str, *, resend: bool = False
    ) -> None:
        email = normalize_email(raw_email)
        booking, token_hash = await self._resolve_booking_by_id(session_id, booking_id, email)
        await self._send_for_booking(booking, token_hash, email)

    async def get_verification_for_appointment(
        self, session_id: str, booking_id: uuid.UUID, raw_email: str
    ) -> EmailOTPVerificationModel | None:
        """Return the record only when its persisted booking/session/email binding matches."""
        email = normalize_email(raw_email)
        booking, token_hash = await self._resolve_booking_by_id(session_id, booking_id, email)
        result = await self.session.execute(
            select(EmailOTPVerificationModel).where(
                EmailOTPVerificationModel.booking_id == booking.id
            )
        )
        row = result.scalar_one_or_none()
        if row is None or row.session_hash != token_hash or row.email != email:
            return None
        return row

    async def _send_for_booking(self, booking: AppointmentModel, token_hash: str, email: str) -> None:
        row_result = await self.session.execute(
            select(EmailOTPVerificationModel).where(EmailOTPVerificationModel.booking_id == booking.id).with_for_update()
        )
        row = row_result.scalar_one_or_none()
        now = datetime.now(timezone.utc)
        if row and row.email != email:
            row.verified_at = None
        if row and row.email == email and now - row.created_at < timedelta(seconds=self.config.EMAIL_OTP_RESEND_COOLDOWN):
            raise EmailOTPError("resend_cooldown", "Please wait before requesting another code.", 429)
        otp = f"{secrets.randbelow(10 ** self.config.EMAIL_OTP_LENGTH):0{self.config.EMAIL_OTP_LENGTH}d}"
        salt = secrets.token_hex(16)
        if row is None:
            row = EmailOTPVerificationModel(booking_id=booking.id, session_hash=token_hash, email=email,
                                           otp_hash=_hash_otp(otp, salt), otp_salt=salt,
                                           expires_at=now + timedelta(seconds=self.config.EMAIL_OTP_EXPIRY_SECONDS),
                                           attempts=0, verified_at=None)
            self.session.add(row)
        else:
            row.session_hash = token_hash
            row.email = email
            row.otp_hash = _hash_otp(otp, salt)
            row.otp_salt = salt
            row.expires_at = now + timedelta(seconds=self.config.EMAIL_OTP_EXPIRY_SECONDS)
            row.attempts = 0
            row.verified_at = None
            row.created_at = now
        await self.session.flush()
        try:
            await self.provider.send_transactional_email(email, "Verify your email address - Ivan", self._email_html(otp))
        except EmailDeliveryError as exc:
            # The undisclosed code remains unusable to the caller and is invalidated.
            row.expires_at = now
            await self.session.commit()
            raise EmailOTPError("email_unavailable", "We could not submit the verification email. Please try again later.", 503) from exc
        await self.session.commit()

    async def verify(self, session_id: str, raw_email: str, otp: str) -> None:
        email = normalize_email(raw_email)
        booking, token_hash = await self._resolve_booking(session_id, email)
        await self._verify_for_booking(booking, token_hash, email, otp)

    async def verify_for_appointment(
        self, session_id: str, booking_id: uuid.UUID, raw_email: str, otp: str
    ) -> None:
        email = normalize_email(raw_email)
        booking, token_hash = await self._resolve_booking_by_id(session_id, booking_id, email)
        await self._verify_for_booking(booking, token_hash, email, otp)

    async def _verify_for_booking(
        self, booking: AppointmentModel, token_hash: str, email: str, otp: str
    ) -> None:
        result = await self.session.execute(
            select(EmailOTPVerificationModel).where(EmailOTPVerificationModel.booking_id == booking.id).with_for_update()
        )
        row = result.scalar_one_or_none()
        if row is None or row.session_hash != token_hash or row.email != email:
            raise EmailOTPError("code_invalid", "The verification code is invalid or expired.", 400)
        if row.verified_at is not None:
            raise EmailOTPError("already_verified", "This email address is already verified.", 409)
        now = datetime.now(timezone.utc)
        if row.expires_at <= now:
            raise EmailOTPError("code_expired", "The verification code has expired. Request a new code.", 400)
        if row.attempts >= self.config.EMAIL_OTP_MAX_ATTEMPTS:
            raise EmailOTPError("attempts_exceeded", "Too many incorrect attempts. Request a new code.", 429)
        row.attempts += 1
        expected = _hash_otp(otp, row.otp_salt)
        if not hmac.compare_digest(row.otp_hash, expected):
            await self.session.commit()
            raise EmailOTPError("code_invalid", "The verification code is invalid.", 400)
        row.verified_at = now
        row.otp_hash = ""
        row.otp_salt = ""
        booking.state = BookingState.COLLECTING_DETAILS.value
        await self.session.commit()

    async def status(self, session_id: str, raw_email: str) -> bool:
        email = normalize_email(raw_email)
        booking, token_hash = await self._resolve_booking(session_id, email)
        result = await self.session.execute(select(EmailOTPVerificationModel).where(
            EmailOTPVerificationModel.booking_id == booking.id,
            EmailOTPVerificationModel.session_hash == token_hash,
            EmailOTPVerificationModel.email == email,
        ))
        row = result.scalar_one_or_none()
        return bool(row and row.verified_at is not None)
