"""
FastAPI Endpoints for GoHighLevel (GHL) Conversation AI Engine.
"""

from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, Depends, status, Request
from pydantic import BaseModel, Field

from app.conversation_ai.schemas import (
    GHLMessageRequest,
    GHLMessageResponse,
    BotConfiguration,
    LeadProfile,
    AppointmentBooking,
    AppointmentSlot,
    ChannelType
)
from app.conversation_ai.orchestrator import conversation_ai
from app.conversation_ai.bot_manager import bot_manager
from app.conversation_ai.lead_service import lead_service
from app.conversation_ai.booking_service import booking_service
from app.conversation_ai.flow_engine import flow_engine
from app.conversation_ai.handoff_service import handoff_service
from app.conversation_ai.workflow_service import workflow_service
from app.conversation_ai.analytics_service import analytics_service
from app.conversation_ai.channel_handler import ChannelHandler
from app.core.logging import logger

router = APIRouter(prefix="/ghl", tags=["Conversation AI (GHL)"])


# ============================================================================
# Core Conversation & Chat
# ============================================================================

@router.post("/chat", response_model=GHLMessageResponse)
async def chat_with_conversation_ai(request: GHLMessageRequest):
    """
    Main multi-channel Conversation AI endpoint.
    Handles auto-pilot, suggestive responses, lead capture, appointment booking,
    flow execution, and activity logging.
    """
    try:
        response = await conversation_ai.process_message(request)
        return response
    except Exception as e:
        logger.error(f"Error in Conversation AI chat: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Conversation AI execution failed: {str(e)}"
        )


# ============================================================================
# Bot Management (Multiple Bots, Tone, Instructions, Modes)
# ============================================================================

@router.get("/bots", response_model=List[BotConfiguration])
async def list_bots():
    """Returns all configured AI bots."""
    return bot_manager.list_bots()


@router.get("/bots/{bot_id}", response_model=BotConfiguration)
async def get_bot(bot_id: str):
    """Retrieves specific bot settings."""
    return bot_manager.get_bot(bot_id)


@router.post("/bots", response_model=BotConfiguration)
async def save_bot(bot: BotConfiguration):
    """Creates or updates an AI bot configuration."""
    return bot_manager.save_bot(bot)


# ============================================================================
# Lead Qualification & Custom Fields
# ============================================================================

@router.get("/leads", response_model=List[LeadProfile])
async def list_leads():
    """Lists all captured leads and qualification metrics."""
    return list(lead_service.list_leads().values())


@router.get("/leads/{lead_id}", response_model=LeadProfile)
async def get_lead(lead_id: str):
    """Retrieves lead profile by ID."""
    lead = lead_service.get_lead(lead_id)
    if not lead:
        raise HTTPException(status_code=404, detail=f"Lead '{lead_id}' not found.")
    return lead


class CustomFieldsUpdate(BaseModel):
    fields: Dict[str, Any] = Field(..., description="Key-value custom fields to attach")


@router.post("/leads/{lead_id}/custom-fields", response_model=LeadProfile)
async def update_lead_custom_fields(lead_id: str, payload: CustomFieldsUpdate):
    """Updates dynamic custom fields for a lead."""
    return lead_service.update_custom_fields(lead_id, payload.fields)


# ============================================================================
# Appointment Booking & Calendar Integration
# ============================================================================

@router.get("/appointments/slots", response_model=List[AppointmentSlot])
async def get_available_slots(calendar_id: str = "default_calendar", days_ahead: int = 5):
    """Returns open appointment slots for scheduling."""
    return booking_service.get_available_slots(calendar_id=calendar_id, days_ahead=days_ahead)


@router.get("/appointments", response_model=List[AppointmentBooking])
async def list_appointments():
    """Lists all booked appointments."""
    return booking_service.list_appointments()


class BookAppointmentRequest(BaseModel):
    lead_id: str
    calendar_id: str = "default_calendar"
    start_time: Optional[str] = None
    notes: Optional[str] = None


@router.post("/appointments/book", response_model=AppointmentBooking)
async def book_appointment(req: BookAppointmentRequest):
    """Books a new appointment."""
    try:
        return booking_service.book_appointment(
            lead_id=req.lead_id,
            calendar_id=req.calendar_id,
            start_time=req.start_time,
            notes=req.notes
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class RescheduleAppointmentRequest(BaseModel):
    lead_id: str
    new_start_time: str
    calendar_id: str = "default_calendar"


@router.post("/appointments/reschedule", response_model=AppointmentBooking)
async def reschedule_appointment(req: RescheduleAppointmentRequest):
    """Reschedules an existing appointment."""
    result = booking_service.reschedule_appointment(
        lead_id=req.lead_id,
        new_start_time=req.new_start_time,
        calendar_id=req.calendar_id
    )
    if not result:
        raise HTTPException(status_code=404, detail="No appointment found to reschedule.")
    return result


class CancelAppointmentRequest(BaseModel):
    lead_id: str


@router.post("/appointments/cancel", response_model=AppointmentBooking)
async def cancel_appointment(req: CancelAppointmentRequest):
    """Cancels an appointment."""
    cancelled = booking_service.cancel_appointment(lead_id=req.lead_id)
    if not cancelled:
        raise HTTPException(status_code=404, detail="No active appointment found to cancel.")
    return cancelled


# ============================================================================
# Human Agent Handoff Controls
# ============================================================================

class HandoffResumeRequest(BaseModel):
    sender_id: str


@router.post("/handoff/resume")
async def resume_ai_after_handoff(req: HandoffResumeRequest):
    """Resumes AI answering after human agent concludes conversation."""
    handoff_service.resume_ai(req.sender_id)
    return {"status": "success", "message": f"AI conversation resumed for {req.sender_id}"}


# ============================================================================
# Conversation Flows & Conditional Logic
# ============================================================================

@router.get("/flows")
async def get_conversation_flows():
    """Returns configured conversation flow builders."""
    return flow_engine.list_flows()


# ============================================================================
# Analytics, Activity Logs & Summaries
# ============================================================================

@router.get("/analytics")
async def get_ai_analytics():
    """Returns conversation AI metrics, latency, and channel breakdown."""
    return analytics_service.get_analytics()


@router.get("/logs")
async def get_activity_logs(limit: int = 50):
    """Returns recent AI activity logs."""
    return analytics_service.list_logs(limit=limit)


# ============================================================================
# Inbound Multi-Channel Webhook Receiver (Twilio, Zapier, GHL)
# ============================================================================

@router.post("/webhooks/incoming")
async def incoming_webhook(request: Request, channel: ChannelType = ChannelType.API):
    """
    Webhook listener for external messaging channels (Twilio SMS/WhatsApp, Zapier, GoHighLevel).
    """
    try:
        body = await request.json()
    except Exception:
        # Form-encoded fallback for Twilio
        form = await request.form()
        body = dict(form)

    normalized = ChannelHandler.normalize_webhook_payload(body, channel)
    ghl_req = GHLMessageRequest(
        message=normalized["message"],
        sender_id=normalized["sender_id"] or "webhook_user",
        channel=channel
    )

    response = await conversation_ai.process_message(ghl_req)
    return response


# ============================================================================
# Bot Testing Sandbox Before Launch
# ============================================================================

class BotTestRequest(BaseModel):
    message: str
    bot_id: str = "default"
    sender_id: str = "sandbox_tester"
    channel: ChannelType = ChannelType.WEBCHAT


@router.post("/test-bot", response_model=GHLMessageResponse)
async def test_bot_sandbox(req: BotTestRequest):
    """
    Interactive testing sandbox allowing bot creators to simulate and verify
    brand tone, instructions, flow transitions, and lead capture before going live.
    """
    ghl_req = GHLMessageRequest(
        message=req.message,
        bot_id=req.bot_id,
        sender_id=req.sender_id,
        channel=req.channel
    )
    return await conversation_ai.process_message(ghl_req)
