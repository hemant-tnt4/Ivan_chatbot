"""
Comprehensive Unit & Integration Test Suite for GoHighLevel (GHL) Conversation AI Engine.
"""

import pytest
from httpx import AsyncClient, ASGITransport

from app.main import app
from app.conversation_ai.schemas import (
    GHLMessageRequest,
    ChannelType,
    ConversationAIMode,
    BrandVoiceTone,
    LeadQualificationStatus,
    AppointmentStatus,
    HandoffStatus
)
from app.conversation_ai.bot_manager import bot_manager
from app.conversation_ai.lead_service import lead_service
from app.conversation_ai.booking_service import booking_service
from app.conversation_ai.flow_engine import flow_engine
from app.conversation_ai.handoff_service import handoff_service
from app.conversation_ai.channel_handler import ChannelHandler
from app.conversation_ai.orchestrator import conversation_ai


# ============================================================================
# 1. Bot Configurations & Brand Voice
# ============================================================================

def test_multiple_bot_configurations():
    """Verify multiple distinct bots with customized brand voice and instructions."""
    bots = bot_manager.list_bots()
    assert len(bots) >= 3

    ivan_bot = bot_manager.get_bot("default")
    assert ivan_bot.name == "Ivan Executive AI"
    assert ivan_bot.voice_tone == BrandVoiceTone.CONSULTATIVE

    sales_bot = bot_manager.get_bot("sales_bot")
    assert sales_bot.name == "Apex Lead Qualification & Sales AI"
    assert sales_bot.voice_tone == BrandVoiceTone.AUTHORITATIVE

    prompt = bot_manager.build_system_prompt(ivan_bot)
    assert "Ivan Executive AI" in prompt
    assert "CONSULTATIVE" in prompt
    assert "Operating Rules" in prompt


# ============================================================================
# 2. Lead Qualification & Information Collection
# ============================================================================

def test_lead_extraction_and_qualification():
    """Verify contact info extraction and BANT qualification scoring."""
    sender = "test_lead_001@acme.com"
    message = (
        "Hi, my name is Arthur Dent from Megadodo Publications. "
        "Our phone is 555-234-5678 and we have a $75k budget to begin immediate digital transformation."
    )

    lead = lead_service.get_or_create_lead(sender, ChannelType.WEBCHAT)
    lead, extracted = lead_service.extract_and_update_lead_info(lead.id, message)

    assert lead.name == "Arthur Dent"
    assert lead.company == "Megadodo Publications"
    assert lead.email == "test_lead_001@acme.com"
    assert lead.budget == "$75k"
    assert lead.timeline == "immediate"
    assert lead.qualification_score >= 80
    assert lead.qualification_status == LeadQualificationStatus.QUALIFIED

    # Test custom fields update
    lead_service.update_custom_fields(lead.id, {"crm_stage": "Enterprise", "tech_stack": "AWS"})
    assert lead.custom_fields["crm_stage"] == "Enterprise"
    assert lead.custom_fields["tech_stack"] == "AWS"


# ============================================================================
# 3. Appointment Booking, Rescheduling & Cancellation
# ============================================================================

def test_calendar_and_appointment_booking():
    """Verify slot retrieval, booking, rescheduling, and cancellation."""
    lead_id = "test_lead_booking_001"

    # Get slots
    slots = booking_service.get_available_slots()
    assert len(slots) > 0
    assert slots[0].available is True

    # Book appointment
    booking = booking_service.book_appointment(
        lead_id=lead_id,
        start_time=slots[0].start_time,
        end_time=slots[0].end_time,
        notes="Discovery call"
    )
    assert booking.status == AppointmentStatus.CONFIRMED
    assert booking.lead_id == lead_id

    # Reschedule appointment
    new_slot = slots[1].start_time
    rescheduled = booking_service.reschedule_appointment(lead_id, new_slot)
    assert rescheduled is not None
    assert rescheduled.start_time == new_slot
    assert rescheduled.status == AppointmentStatus.RESCHEDULED

    # Cancel appointment
    cancelled = booking_service.cancel_appointment(lead_id)
    assert cancelled is not None
    assert cancelled.status == AppointmentStatus.CANCELLED


# ============================================================================
# 4. Conversation Flow Engine & Conditional Logic
# ============================================================================

def test_conversation_flow_transitions():
    """Verify step transitions and conditional branching logic."""
    lead = lead_service.get_or_create_lead("lead_flow_test", ChannelType.WEBCHAT)

    # Initial step should be greeting
    step = flow_engine.get_current_step(lead.id)
    assert step.step_id == "step_greeting"

    # Evaluate transition
    next_step = flow_engine.evaluate_transition(lead.id, lead)
    assert next_step.step_id == "step_qualification"

    # Set high qualification score -> conditional branch to booking
    lead.qualification_score = 85
    branch_step = flow_engine.evaluate_transition(lead.id, lead)
    assert branch_step.step_id == "step_booking"


# ============================================================================
# 5. Human Agent Handoff & Sentiment Detection
# ============================================================================

def test_human_agent_handoff():
    """Verify human agent handoff triggers and pause/resume states."""
    sender = "frustrated_user_123"
    bot = bot_manager.get_bot("default")

    # Detect escalation
    frustrated_msg = "This is a terrible experience, I want to talk to a real person right now!"
    assert handoff_service.check_handoff_needed(frustrated_msg, bot) is True

    # Trigger handoff
    handoff_service.trigger_handoff(sender, "User requested agent")
    assert handoff_service.is_ai_paused(sender) is True
    assert handoff_service.get_status(sender) == HandoffStatus.PENDING_AGENT

    # Resume AI
    handoff_service.resume_ai(sender)
    assert handoff_service.is_ai_paused(sender) is False
    assert handoff_service.get_status(sender) == HandoffStatus.RESOLVED


# ============================================================================
# 6. Multi-Channel Formatting
# ============================================================================

def test_channel_handler_formatting():
    """Verify channel adaptations for SMS, WhatsApp, and Webchat."""
    raw_markdown = (
        "# AI Strategy\n"
        "Here are our **key pillars** and [website](https://example.com):\n"
        "| Step | Action |\n"
        "| --- | --- |\n"
        "| 1 | Assess |\n"
    )

    # SMS formatting should strip tables, hash headers, and bold markers
    sms_text = ChannelHandler.format_outgoing_message(raw_markdown, ChannelType.SMS)
    assert "#" not in sms_text
    assert "**" not in sms_text
    assert "website (https://example.com)" in sms_text

    # WhatsApp formatting converts **bold** to *bold*
    wa_text = ChannelHandler.format_outgoing_message(raw_markdown, ChannelType.WHATSAPP)
    assert "*key pillars*" in wa_text


# ============================================================================
# 7. End-to-End API Integration
# ============================================================================

@pytest.mark.asyncio
async def test_ghl_chat_api_endpoint():
    """Verify POST /api/v1/ghl/chat handles message, lead qualification, and response."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/ghl/chat",
            json={
                "message": "Hello, my name is Sarah Connor from Cyberdyne Systems. We want to book a call tomorrow at 3pm.",
                "channel": "webchat",
                "sender_id": "sarah@cyberdyne.com",
                "bot_id": "default"
            }
        )

        assert response.status_code == 200
        data = response.json()
        assert "reply" in data
        assert data["bot_id"] == "default"
        assert data["channel"] == "webchat"
        assert data["lead"]["name"] == "Sarah Connor"
        assert data["lead"]["company"] == "Cyberdyne Systems"
        assert data["appointment"] is not None
        assert data["summary"] is not None


@pytest.mark.asyncio
async def test_ghl_test_bot_sandbox_api():
    """Verify POST /api/v1/ghl/test-bot simulates bot answers in sandbox mode."""
    from unittest.mock import patch, AsyncMock
    with patch("app.conversation_ai.orchestrator.conversation_ai._generate_response",
               new_callable=AsyncMock,
               return_value="The SMAF 5x5 framework assesses organizational AI strategic maturity."):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/v1/ghl/test-bot",
                json={
                    "message": "What is the SMAF 5x5 framework?",
                    "bot_id": "default",
                    "sender_id": "sandbox_tester"
                }
            )

            assert response.status_code == 200
            data = response.json()
            assert "SMAF" in data["reply"] or "maturity" in data["reply"].lower()


@pytest.mark.asyncio
async def test_ghl_analytics_and_bots_api():
    """Verify GET /api/v1/ghl/analytics and GET /api/v1/ghl/bots."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Check bots endpoint
        bots_res = await client.get("/api/v1/ghl/bots")
        assert bots_res.status_code == 200
        bots = bots_res.json()
        assert len(bots) >= 3

        # Check analytics endpoint
        analytics_res = await client.get("/api/v1/ghl/analytics")
        assert analytics_res.status_code == 200
        analytics = analytics_res.json()
        assert "total_messages" in analytics
        assert "channel_distribution" in analytics
