"""
FastAPI Endpoints for GoHighLevel (GHL) Conversation AI Engine.
"""

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Request, Security, status
from pydantic import BaseModel, Field, field_validator

from app.api.v1.dependencies import require_api_key
from app.conversation_ai.analytics_service import analytics_service
from app.conversation_ai.bot_manager import bot_manager
from app.conversation_ai.channel_handler import ChannelHandler
from app.conversation_ai.flow_engine import flow_engine
from app.conversation_ai.handoff_service import handoff_service
from app.conversation_ai.lead_service import lead_service
from app.conversation_ai.orchestrator import conversation_ai
from app.conversation_ai.schemas import (
    BotConfiguration,
    ChannelType,
    GHLMessageRequest,
    GHLMessageResponse,
    LeadProfile,
)
from app.core.logging import logger

router = APIRouter(prefix="/ghl", tags=["Conversation AI (GHL)"])


# ============================================================================
# Core Conversation & Chat
# ============================================================================

@router.post(
    "/chat",
    response_model=GHLMessageResponse,
    dependencies=[Security(require_api_key)]
)
async def chat_with_conversation_ai(
    request: GHLMessageRequest
):
    """
    Main multi-channel Conversation AI endpoint.
    Handles auto-pilot, suggestive responses, lead capture, flow execution,
    and activity logging. Appointments are managed by /api/v1/appointments.
    """
    try:
        response = await conversation_ai.process_message(request)
        return response
    except Exception as e:
        logger.exception("Error in Conversation AI chat")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Conversation AI execution failed."
        ) from e


# ============================================================================
# Bot Management (Multiple Bots, Tone, Instructions, Modes)
# ============================================================================

@router.get(
    "/bots",
    response_model=List[BotConfiguration],
    dependencies=[Security(require_api_key)]
)
async def list_bots():
    """Returns all configured AI bots."""
    return bot_manager.list_bots()


@router.get(
    "/bots/{bot_id}",
    response_model=BotConfiguration,
    dependencies=[Security(require_api_key)]
)
async def get_bot(bot_id: str):
    """Retrieves specific bot settings."""
    bot = bot_manager.get_bot(bot_id)
    if not bot:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Bot '{bot_id}' not found.")
    return bot


@router.post(
    "/bots",
    response_model=BotConfiguration,
    dependencies=[Security(require_api_key)]
)
async def save_bot(bot: BotConfiguration):
    """Creates or updates an AI bot configuration."""
    return bot_manager.save_bot(bot)


# ============================================================================
# Lead Qualification & Custom Fields
# ============================================================================

@router.get(
    "/leads",
    response_model=List[LeadProfile],
    dependencies=[Security(require_api_key)]
)
async def list_leads():
    """Lists all captured leads and qualification metrics."""
    return list(lead_service.list_leads().values())


@router.get(
    "/leads/{lead_id}",
    response_model=LeadProfile,
    dependencies=[Security(require_api_key)]
)
async def get_lead(lead_id: str):
    """Retrieves lead profile by ID."""
    lead = lead_service.get_lead(lead_id)
    if not lead:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Lead '{lead_id}' not found.")
    return lead


class CustomFieldsUpdate(BaseModel):
    fields: Dict[str, Any] = Field(..., description="Key-value custom fields to attach")


@router.post(
    "/leads/{lead_id}/custom-fields",
    response_model=LeadProfile,
    dependencies=[Security(require_api_key)]
)
async def update_lead_custom_fields(lead_id: str, payload: CustomFieldsUpdate):
    """Updates dynamic custom fields for a lead."""
    lead = lead_service.get_lead(lead_id)
    if not lead:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Lead '{lead_id}' not found.")
    return lead_service.update_custom_fields(lead_id, payload.fields)


# Appointment Booking & Calendar Integration
# ============================================================================

def _raise_retired_ghl_appointments():
    """Retire legacy GHL paths; appointment booking belongs to the Ivan API."""
    raise HTTPException(
        status_code=status.HTTP_410_GONE,
        detail={
            "message": "GHL appointment routes are retired; use the Ivan appointment API.",
            "replacement": "/api/v1/appointments/start"
        }
    )


@router.get(
    "/appointments",
    dependencies=[Security(require_api_key)],
    deprecated=True
)
async def retired_ghl_appointments_root_get():
    _raise_retired_ghl_appointments()


@router.post(
    "/appointments",
    dependencies=[Security(require_api_key)],
    deprecated=True
)
async def retired_ghl_appointments_root_post():
    _raise_retired_ghl_appointments()


@router.get(
    "/appointments/{legacy_path:path}",
    dependencies=[Security(require_api_key)],
    deprecated=True
)
async def retired_ghl_appointments_legacy_path_get(legacy_path: str):
    _raise_retired_ghl_appointments()


@router.post(
    "/appointments/{legacy_path:path}",
    dependencies=[Security(require_api_key)],
    deprecated=True
)
async def retired_ghl_appointments_legacy_path_post(legacy_path: str):
    _raise_retired_ghl_appointments()


# ============================================================================
# Human Agent Handoff Controls
# ============================================================================

class HandoffResumeRequest(BaseModel):
    sender_id: str


@router.post(
    "/handoff/resume",
    dependencies=[Security(require_api_key)]
)
async def resume_ai_after_handoff(req: HandoffResumeRequest):
    """Resumes AI answering after human agent concludes conversation."""
    handoff_service.resume_ai(req.sender_id)
    return {"status": "success", "message": f"AI conversation resumed for {req.sender_id}"}


# ============================================================================
# Conversation Flows & Conditional Logic
# ============================================================================

@router.get(
    "/flows",
    dependencies=[Security(require_api_key)]
)
async def get_conversation_flows():
    """Returns configured conversation flow builders."""
    return flow_engine.list_flows()


# ============================================================================
# Analytics, Activity Logs & Summaries
# ============================================================================

@router.get(
    "/analytics",
    dependencies=[Security(require_api_key)]
)
async def get_ai_analytics():
    """Returns conversation AI metrics, latency, and channel breakdown."""
    return analytics_service.get_analytics()


@router.get(
    "/logs",
    dependencies=[Security(require_api_key)]
)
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


@router.post(
    "/test-bot",
    response_model=GHLMessageResponse,
    dependencies=[Security(require_api_key)]
)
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
