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
from urllib.parse import urlsplit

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
    def _email_html(
        otp: str,
        link: Optional[str] = None,
        *,
        expiry_seconds: int = 300,
        logo_url: str = "",
        avatar_url: str = "",
    ) -> str:
        code = escape(otp)
        expiry_minutes, remainder_seconds = divmod(expiry_seconds, 60)
        if remainder_seconds:
            expiry_copy = f"{expiry_seconds} seconds"
        elif expiry_minutes == 1:
            expiry_copy = "one minute"
        else:
            minute_words = {
                2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
                7: "seven", 8: "eight", 9: "nine", 10: "ten",
            }
            expiry_copy = f"{minute_words.get(expiry_minutes, expiry_minutes)} minutes"

        parsed_avatar = urlsplit(avatar_url.strip()) if avatar_url.strip() else None
        safe_avatar_url = (
            escape(avatar_url.strip(), quote=True)
            if parsed_avatar and parsed_avatar.scheme == "https" and parsed_avatar.netloc
            else ""
        )
        avatar = (
            f'<img src="{safe_avatar_url}" width="40" height="40" alt="Ivan" '
            'style="display:block;width:40px;height:40px;border:0;border-radius:50%;object-fit:cover">'
            if safe_avatar_url else ""
        )
        parsed_logo = urlsplit(logo_url.strip()) if logo_url.strip() else None
        safe_logo_url = (
            escape(logo_url.strip(), quote=True)
            if parsed_logo and parsed_logo.scheme == "https" and parsed_logo.netloc
            else ""
        )
        # Updated fallback text color to white (#ffffff) to contrast with the new dark blue header
        logo_block = (
            f'<img src="{safe_logo_url}" width="160" alt="TNT4 | Ivan" '
            'style="display:block;width:160px;height:auto;max-width:100%;border:0">'
            if safe_logo_url
            else '<span style="margin:0;color:#ffffff;font-size:13px;line-height:20px;font-weight:bold;letter-spacing:1.4px">TNT4 <span style="color:#789196">|</span> IVAN</span>'
        )
        link_block = ""
        instruction = "Please use the verification code below to verify your email address in chat:"
        if link:
            safe_link = escape(link, quote=True)
            safe_link_text = escape(link)
            instruction = "You can verify your email by clicking the link below or by copying the OTP code:"
            link_block = f"""<tr><td align="center" style="padding:8px 40px 0">
<a href="{safe_link}" style="background-color:#153c46;color:#ffffff;text-decoration:none;padding:13px 22px;border-radius:4px;font-size:15px;font-weight:bold;display:inline-block">Verify email</a>
<p style="font-size:12px;line-height:18px;color:#68777a;text-align:center;word-break:break-all;margin:14px 0 0">Or open this link:<br><a href="{safe_link}" style="color:#153c46">{safe_link_text}</a></p>
</td></tr>"""
        return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="x-apple-disable-message-reformatting"><title>Verify your email address</title>
<style>@media only screen and (max-width:600px){{.email-shell{{width:100% !important}}.email-pad{{padding-left:22px !important;padding-right:22px !important}}.mobile-heading{{font-size:24px !important;line-height:30px !important}}.otp-code{{font-size:28px !important;letter-spacing:6px !important}}}}</style></head>
<body style="margin:0;padding:0;background-color:#f1f3f3;font-family:Arial,Helvetica,sans-serif;color:#263336;-webkit-text-size-adjust:100%;">
<table role="presentation" width="100%" border="0" cellspacing="0" cellpadding="0" style="background-color:#f1f3f3;border-collapse:collapse"><tr><td align="center" style="padding:32px 12px">
<table role="presentation" class="email-shell" border="0" cellspacing="0" cellpadding="0" style="width:100%;max-width:560px;background-color:#ffffff;border-collapse:collapse">
<!-- Updated top bar to exact brand yellow hex: #FFDB1A -->
<tr><td height="5" style="height:5px;padding:0;background-color:#FFDB1A;font-size:0;line-height:5px">&nbsp;</td></tr>

<!-- Added isolated header row with exact brand blue background: #002157 and reduced top/bottom padding to 14px -->
<tr><td class="email-pad" align="left" style="background-color:#002157;padding:14px 40px 14px 15px;">
<p style="margin:0">{logo_block}</p>
</td></tr>

<tr><td class="email-pad" align="left" style="padding:30px 40px 12px">
<h1 class="mobile-heading" style="margin:0 0 18px;color:#1d2c30;font-size:27px;line-height:34px;font-weight:700">Verify your email address</h1>
<p style="margin:0 0 14px;font-size:15px;line-height:24px;color:#435256">Hello,</p>
<p style="margin:0 0 14px;font-size:15px;line-height:24px;color:#435256">You requested an appointment with Nav Thethi. {instruction}</p>
</td></tr>
{link_block}
<tr><td class="email-pad" style="padding:8px 40px 0">
<p style="margin:12px 0 10px;text-align:center;font-size:13px;line-height:20px;color:#68777a">Your verification code</p>
<table role="presentation" width="100%" border="0" cellspacing="0" cellpadding="0" style="background-color:#f1f3f3;border-collapse:collapse"><tr><td align="center" class="otp-code" style="padding:18px 10px;color:#153c46;font-family:Arial,Helvetica,sans-serif;font-size:34px;line-height:42px;font-weight:bold;letter-spacing:9px">{code}</td></tr></table>
<p style="margin:18px 0 0;font-size:14px;line-height:22px;color:#435256">This code expires in {expiry_copy}. Do not share it with anyone. If you did not request this appointment, you can ignore this email.</p>
</td></tr>
<tr><td class="email-pad" style="padding:26px 40px 28px">
<table role="presentation" border="0" cellspacing="0" cellpadding="0"><tr><td valign="middle" style="padding-right:12px">{avatar}</td><td valign="middle" style="font-size:13px;line-height:19px;color:#435256"><strong style="font-size:15px;color:#1d2c30">Ivan</strong><br>AI Digi Twin &amp; Advisory Representative for <strong>Nav Thethi</strong><br>TNT4 Inc.</td></tr></table>
</td></tr>
<tr><td class="email-pad" style="padding:22px 40px 26px;background-color:#f6f7f7;border-top:1px solid #e2e7e7">
<p style="margin:0 0 6px;font-size:12px;line-height:18px;font-weight:bold;color:#35464a">Privacy &amp; Security Notice:</p>
<p style="margin:0 0 14px;font-size:12px;line-height:18px;color:#566569">This verification code was generated exclusively for your session to schedule an appointment with Nav Thethi. Your contact information and inputs are protected and never sold.</p>
<p style="margin:0 0 14px;font-size:12px;line-height:18px;color:#566569">© 2026 TNT4 Inc. All rights reserved. Governing law: California, USA.</p>
<p style="margin:0 0 14px;font-size:12px;line-height:18px;color:#566569">For data privacy inquiries or governance oversight, visit our <a href="https://www.navthethi.com/privacy" style="color:#153c46;text-decoration:underline">Privacy Policy</a> or contact <a href="mailto:privacy@navthethi.com" style="color:#153c46;text-decoration:underline">privacy@navthethi.com</a>.</p>
<p style="margin:0;font-size:11px;line-height:17px;color:#68777a">Ivan is an autonomous AI representative operating under the TNT4 Veto Protocol framework. Final advisory engagements and calendar commitments remain subject to human review.</p>
</td></tr></table></td></tr></table></body></html>"""

    async def send(self, session_id: str, raw_email: str, *, resend: bool = False) -> None:
        email = normalize_email(raw_email)
        booking, token_hash = await self._resolve_booking(session_id, email)
        await self._send_for_booking(booking, token_hash, email, resend=resend)

    async def send_for_appointment(
        self, session_id: str, booking_id: uuid.UUID, raw_email: str, *, resend: bool = False
    ) -> None:
        email = normalize_email(raw_email)
        booking, token_hash = await self._resolve_booking_by_id(session_id, booking_id, email)
        await self._send_for_booking(booking, token_hash, email, resend=resend)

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

    async def _send_for_booking(
        self, booking: AppointmentModel, token_hash: str, email: str, *, resend: bool = False
    ) -> None:
        row_result = await self.session.execute(
            select(EmailOTPVerificationModel).where(EmailOTPVerificationModel.booking_id == booking.id).with_for_update()
        )
        row = row_result.scalar_one_or_none()
        now = datetime.now(timezone.utc)
        if row and row.email != email:
            row.verified_at = None
        # Explicit resend requests still obey the same cooldown as initial sends.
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
            accepted = await self.provider.send_transactional_email(
                email,
                "Verify your email address - Ivan",
                self._email_html(
                    otp,
                    expiry_seconds=self.config.EMAIL_OTP_EXPIRY_SECONDS,
                    logo_url=self.config.EMAIL_LOGO_URL,
                    avatar_url=self.config.EMAIL_AVATAR_URL,
                ),
            )
            if accepted is not True:
                raise EmailDeliveryError("Email provider did not accept the message.")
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
        booking.state = (
            BookingState.SLOT_SELECTED.value
            if booking.start_time is not None
            else BookingState.COLLECTING_DETAILS.value
        )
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
