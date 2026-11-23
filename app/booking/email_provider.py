"""Brevo transactional email transport; OTP policy lives in email_otp.py."""

import httpx

from app.core.config import Settings, settings
from app.core.logging import logger


class EmailDeliveryError(Exception):
    """Raised when Brevo did not accept a transactional email request."""


class BrevoEmailProvider:
    API_URL = "https://api.brevo.com/v3/smtp/email"

    def __init__(self, config: Settings = settings, client: httpx.AsyncClient | None = None):
        self.config = config
        self.client = client

    async def send_transactional_email(self, recipient_email: str, subject: str, html_content: str) -> bool:
        if self.config.EMAIL_PROVIDER.lower() != "brevo":
            raise EmailDeliveryError("Email provider is not configured.")
        api_key = self.config.BREVO_API_KEY.get_secret_value().strip()
        sender = self.config.EMAIL_FROM_ADDRESS.strip()
        if not api_key or not sender:
            raise EmailDeliveryError("Email provider is not configured.")
        payload = {
            "sender": {"email": sender, "name": self.config.EMAIL_FROM_NAME},
            "to": [{"email": recipient_email}],
            "subject": subject,
            "htmlContent": html_content,
        }
        headers = {"api-key": api_key, "Content-Type": "application/json", "Accept": "application/json"}
        try:
            if self.client is not None:
                response = await self.client.post(self.API_URL, json=payload, headers=headers, timeout=10.0)
            else:
                async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=3.0)) as client:
                    response = await client.post(self.API_URL, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            logger.warning("Brevo email request timed out")
            raise EmailDeliveryError("Email service timed out.") from exc
        except httpx.RequestError as exc:
            logger.warning("Brevo email request failed: %s", type(exc).__name__)
            raise EmailDeliveryError("Email service is unavailable.") from exc

        if response.status_code not in (200, 201, 202):
            # Never log provider body or credentials; provider errors may contain PII.
            logger.warning("Brevo rejected transactional email (HTTP %s)", response.status_code)
            raise EmailDeliveryError("Email service rejected the request.")
        try:
            body = response.json()
        except (ValueError, TypeError) as exc:
            logger.warning("Brevo returned an invalid email response")
            raise EmailDeliveryError("Email service returned an invalid response.") from exc
        if not isinstance(body, dict) or not body.get("messageId"):
            logger.warning("Brevo returned an incomplete email response")
            raise EmailDeliveryError("Email service returned an invalid response.")
        return True  # Accepted by Brevo; this is not a delivery receipt.
