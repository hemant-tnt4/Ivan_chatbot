# Appointment email verification

## Configuration

Set `EMAIL_PROVIDER=brevo`, `BREVO_API_KEY`, `EMAIL_FROM_ADDRESS`, `EMAIL_FROM_NAME=Ivan (AI Digi Twin) for Nav Thethi`, and (when available) `EMAIL_AVATAR_URL` in the deployment environment. `EMAIL_LOGO_URL` defaults to the supplied public TNT4/Ivan logo link and can be overridden. Keep the current verified sender address in `EMAIL_FROM_ADDRESS`; the sender must be verified in Brevo. `EMAIL_AVATAR_URL` must be a publicly accessible HTTPS URL for the approved Ivan avatar. Never commit the API key. OTP defaults are 300 seconds, six digits, five incorrect attempts, and a 60 second cooldown. The email is sent through the Brevo transactional API using inline `htmlContent`; there is no Brevo template ID or Brevo-side template personalization parameter in this implementation. The OTP is generated and escaped by the backend before insertion into the HTML.

## Database migration

Apply with `alembic upgrade head`. Revision `011_email_otp_verifications` adds an OTP table and a nullable `appointments.phone_verified_at` timestamp. The timestamp is deliberately not populated from chat metadata. Downgrade with `alembic downgrade d36ee924606a` only when rolling back this feature.

## API

All endpoints use the existing `X-Ivan-API-Key` authentication and the guest session token issued by appointment start:

* `POST /api/v1/verification/email/send` with `{ "session_id": "...", "email": "..." }`
* `POST /api/v1/verification/email/resend` with the same body (cooldown enforced)
* `POST /api/v1/verification/email/verify` with `{ "session_id": "...", "email": "...", "otp": "000123" }`
* `GET /api/v1/verification/status?session_id=...&email=...`

Send/resend responses say the request was accepted for processing. Brevo acceptance is not a delivery receipt. Status returns only `verified`.

## OTP lifecycle and errors

Each pending appointment has at most one OTP row. New codes replace the prior hash and reset attempts. Codes are generated with `secrets`, stored as salted PBKDF2 hashes, expire, are rate limited by cooldown, and are consumed on success. Verification requests lock the row to serialize attempts. API errors distinguish invalid/expired codes, cooldown, attempt limit, missing booking, and provider availability without returning provider response bodies or credentials.

## Appointment authorization and integration limitation

Availability and booking check the persisted email verification row against the appointment's current email and require `appointments.phone_verified_at`. Changing the appointment email therefore stops the prior verification from matching. This repository has no phone OTP API/provider or trusted backend code that writes phone verification; chat metadata is user/chat-controlled and is not accepted as proof. Consequently phone verification must be connected to its existing trusted verifier before bookings can proceed. The email API also requires a pending appointment to have been created first. The current chatbot does not drive OTP prompting/resend as part of its natural language state machine, so the UI/client must call these endpoints during that step.

## Testing

Run focused tests with `pytest tests/unit/booking/test_email_otp.py`. Brevo calls are mocked; tests do not send email.
