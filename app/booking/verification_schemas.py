from pydantic import BaseModel, EmailStr, Field


class EmailOTPRequest(BaseModel):
    session_id: str = Field(min_length=24, max_length=128)
    email: EmailStr


class VerifyEmailOTPRequest(EmailOTPRequest):
    otp: str = Field(pattern=r"^\d{6}$")


class EmailOTPStatusResponse(BaseModel):
    verified: bool


class EmailOTPSendResponse(BaseModel):
    accepted: bool
    message: str
