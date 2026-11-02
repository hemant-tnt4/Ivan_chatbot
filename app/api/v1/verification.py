"""Session authenticated email verification endpoints for appointment bookings."""

from fastapi import APIRouter, Depends, HTTPException, Query, Security
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.dependencies import require_api_key
from app.booking.email_otp import EmailOTPError, EmailOTPService
from app.booking.verification_schemas import (
    EmailOTPRequest, EmailOTPStatusResponse, EmailOTPSendResponse, VerifyEmailOTPRequest,
)
from app.db.session import get_db_session

router = APIRouter(prefix="/verification", tags=["Email Verification"])


def _raise_api_error(error: EmailOTPError) -> None:
    raise HTTPException(status_code=error.status_code, detail={"error": error.code, "message": str(error)})


@router.post("/email/send", response_model=EmailOTPSendResponse, dependencies=[Security(require_api_key)])
async def send_email_otp(request: EmailOTPRequest, db: AsyncSession = Depends(get_db_session)):
    try:
        await EmailOTPService(db).send(request.session_id, str(request.email))
    except EmailOTPError as exc:
        _raise_api_error(exc)
    return EmailOTPSendResponse(accepted=True, message="The verification email was accepted for processing.")


@router.post("/email/resend", response_model=EmailOTPSendResponse, dependencies=[Security(require_api_key)])
async def resend_email_otp(request: EmailOTPRequest, db: AsyncSession = Depends(get_db_session)):
    try:
        await EmailOTPService(db).send(request.session_id, str(request.email), resend=True)
    except EmailOTPError as exc:
        _raise_api_error(exc)
    return EmailOTPSendResponse(accepted=True, message="The verification email was accepted for processing.")


@router.post("/email/verify", status_code=200, dependencies=[Security(require_api_key)])
async def verify_email_otp(request: VerifyEmailOTPRequest, db: AsyncSession = Depends(get_db_session)):
    try:
        await EmailOTPService(db).verify(request.session_id, str(request.email), request.otp)
    except EmailOTPError as exc:
        _raise_api_error(exc)
    return {"verified": True, "message": "Email verification successful."}


@router.get("/status", response_model=EmailOTPStatusResponse, dependencies=[Security(require_api_key)])
async def email_otp_status(
    session_id: str = Query(min_length=24, max_length=128),
    email: str = Query(min_length=3, max_length=320),
    db: AsyncSession = Depends(get_db_session),
):
    try:
        verified = await EmailOTPService(db).status(session_id, email)
    except EmailOTPError as exc:
        _raise_api_error(exc)
    return EmailOTPStatusResponse(verified=verified)
