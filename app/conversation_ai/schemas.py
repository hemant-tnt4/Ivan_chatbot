"""
Data schemas for GoHighLevel (GHL) Conversation AI Engine.
"""

from enum import Enum
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone
from pydantic import BaseModel, Field


class ChannelType(str, Enum):
    """Messaging channels supported by Conversation AI."""
    WEBCHAT = "webchat"
    SMS = "sms"
    WHATSAPP = "whatsapp"
    EMAIL = "email"
    FACEBOOK = "facebook"
    INSTAGRAM = "instagram"
    API = "api"


class ConversationAIMode(str, Enum):
    """Execution mode of the Conversation AI."""
    AUTOPILOT = "auto-pilot"     # AI automatically answers and engages
    SUGGESTIVE = "suggestive"    # AI prepares suggested draft for human agent approval


class BotType(str, Enum):
    """Specialized bot purpose."""
    SALES = "sales"
    SUPPORT = "support"
    BOOKING = "booking"
    GENERAL = "general"
    HYBRID = "hybrid"


class BrandVoiceTone(str, Enum):
    """Tone of voice applied to AI responses."""
    PROFESSIONAL = "professional"
    CONSULTATIVE = "consultative"
    FRIENDLY = "friendly"
    CASUAL = "casual"
    AUTHORITATIVE = "authoritative"
    EMPATHETIC = "empathetic"
    WITTY = "witty"


class LeadQualificationStatus(str, Enum):
    """Lead qualification progression status."""
    UNQUALIFIED = "unqualified"
    PROSPECT = "prospect"
    WARM = "warm"
    HOT = "hot"
    QUALIFIED = "qualified"
    DISQUALIFIED = "disqualified"


class AppointmentStatus(str, Enum):
    """Appointment lifecycle status."""
    AVAILABLE = "available"
    BOOKED = "booked"
    CONFIRMED = "confirmed"
    RESCHEDULED = "rescheduled"
    CANCELLED = "cancelled"
    COMPLETED = "completed"


class HandoffStatus(str, Enum):
    """Human agent handoff state."""
    NONE = "none"
    REQUESTED = "requested"
    PENDING_AGENT = "pending_agent"
    RESOLVED = "resolved"


# ============================================================================
# Bot Configuration Schema
# ============================================================================

class BotConfiguration(BaseModel):
    """Configuration for an AI Bot persona."""
    id: str = Field(default="default", description="Unique bot identifier")
    name: str = Field(default="Ivan Executive AI", description="Display name of the bot")
    description: str = Field(default="Strategy, Governance & Conversational Assistant", description="Description")
    bot_type: BotType = Field(default=BotType.HYBRID, description="Specialized bot type")
    mode: ConversationAIMode = Field(default=ConversationAIMode.AUTOPILOT, description="Auto-pilot vs Suggestive")
    voice_tone: BrandVoiceTone = Field(default=BrandVoiceTone.CONSULTATIVE, description="Brand voice & tone")
    custom_instructions: str = Field(
        default="You are Ivan, an executive AI assistant. Be direct, authoritative, and helpful.",
        description="Custom system prompt instructions"
    )
    channels_enabled: List[ChannelType] = Field(
        default_factory=lambda: [ChannelType.WEBCHAT, ChannelType.SMS, ChannelType.WHATSAPP, ChannelType.API]
    )
    response_delay_seconds: float = Field(default=0.5, ge=0.0, le=10.0, description="Simulated response delay")
    operating_hours_enabled: bool = Field(default=False, description="Enforce business operating hours")
    business_hours_start: str = Field(default="09:00", description="HH:MM format in UTC")
    business_hours_end: str = Field(default="18:00", description="HH:MM format in UTC")
    out_of_hours_message: str = Field(
        default="Thanks for reaching out! Our team is currently offline. We will follow up first thing in the morning.",
        description="Auto-responder for out-of-hours messages"
    )
    handoff_trigger_phrases: List[str] = Field(
        default_factory=lambda: [
            "speak to human", "real person", "talk to agent", "representative", "manager", "support agent", "human"
        ]
    )
    qualification_criteria: Dict[str, Any] = Field(
        default_factory=lambda: {
            "require_budget": True,
            "require_timeline": True,
            "min_budget_threshold": 1000
        }
    )
    calendar_id: Optional[str] = Field(default="default_calendar", description="Associated calendar for bookings")
    fallback_message: str = Field(
        default="I want to make sure I get you the best answer. Could you clarify your question or would you like to speak with a specialist?",
        description="Fallback response when confidence is low"
    )
    is_active: bool = Field(default=True, description="Whether the bot is active")


# ============================================================================
# Lead Profile & Custom Fields
# ============================================================================

class LeadProfile(BaseModel):
    """Collected lead information and qualification metrics."""
    id: str = Field(..., description="Unique lead identifier")
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    company: Optional[str] = None
    qualification_score: int = Field(default=0, ge=0, le=100)
    qualification_status: LeadQualificationStatus = Field(default=LeadQualificationStatus.PROSPECT)
    budget: Optional[str] = None
    timeline: Optional[str] = None
    needs: Optional[str] = None
    custom_fields: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    source_channel: ChannelType = Field(default=ChannelType.WEBCHAT)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ============================================================================
# Appointment & Calendar
# ============================================================================

class AppointmentSlot(BaseModel):
    """Single calendar availability slot."""
    slot_id: str
    calendar_id: str
    start_time: str
    end_time: str
    available: bool = True


class AppointmentBooking(BaseModel):
    """Booked appointment details."""
    id: str = Field(..., description="Unique appointment ID")
    lead_id: str = Field(..., description="Associated lead ID")
    bot_id: str = Field(default="default")
    calendar_id: str = Field(default="default_calendar")
    start_time: str = Field(..., description="ISO 8601 start time")
    end_time: str = Field(..., description="ISO 8601 end time")
    status: AppointmentStatus = Field(default=AppointmentStatus.BOOKED)
    title: str = Field(default="AI Strategy & Discovery Call")
    notes: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ============================================================================
# Conversation Flow & Branching Logic
# ============================================================================

class FlowStepType(str, Enum):
    """Step types in a conversation flow."""
    GREETING = "greeting"
    QUESTION = "question"
    QUALIFICATION = "qualification"
    FAQ = "faq"
    BOOKING = "booking"
    HANDOFF = "handoff"
    FOLLOW_UP = "follow_up"
    CUSTOM = "custom"


class FlowStep(BaseModel):
    """Node in a conversation flow builder."""
    step_id: str
    step_type: FlowStepType
    name: str
    prompt_instruction: str
    required_fields: List[str] = Field(default_factory=list)
    next_step_id: Optional[str] = None
    conditions: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Branching logic: [{'field': 'budget', 'op': '>=', 'val': 5000, 'next_step': 'vip_booking'}]"
    )


class ConversationFlow(BaseModel):
    """Complete conversation flow graph."""
    flow_id: str
    name: str
    description: str
    initial_step_id: str
    steps: Dict[str, FlowStep] = Field(default_factory=dict)
    is_active: bool = Field(default=True)


# ============================================================================
# Conversation Summary & Analytics
# ============================================================================

class ConversationSummaryReport(BaseModel):
    """Structured executive conversation summary for CRM."""
    summary: str
    sentiment: str = Field(default="neutral", description="positive, neutral, negative")
    key_points: List[str] = Field(default_factory=list)
    action_items: List[str] = Field(default_factory=list)
    lead_score: int = Field(default=0)
    qualification_status: LeadQualificationStatus = Field(default=LeadQualificationStatus.PROSPECT)
    appointment_booked: bool = False
    handoff_required: bool = False


class AIActivityLog(BaseModel):
    """Log entry of AI activity for auditing and analytics."""
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    bot_id: str
    channel: ChannelType
    sender_id: str
    user_message: str
    ai_response: str
    mode: ConversationAIMode
    intent_detected: Optional[str] = None
    flow_step: Optional[str] = None
    lead_score_change: Optional[int] = None
    handoff_flag: bool = False
    tokens_used: int = 0
    response_time_ms: int = 0


# ============================================================================
# API Message Request & Response
# ============================================================================

class GHLMessageRequest(BaseModel):
    """Incoming multi-channel message to Conversation AI."""
    message: str = Field(..., description="Message text from customer")
    channel: ChannelType = Field(default=ChannelType.WEBCHAT, description="Communication channel")
    sender_id: str = Field(..., description="Identifier of customer (phone number, email, or session ID)")
    bot_id: Optional[str] = Field(default="default", description="Target bot ID")
    lead_id: Optional[str] = Field(default=None, description="Existing lead ID if known")
    image_url: Optional[str] = Field(default=None, description="URL of an attached image")
    audio_base64: Optional[str] = Field(default=None, description="Base64 encoded voice note")
    custom_fields: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Initial or updated custom fields")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)


class GHLMessageResponse(BaseModel):
    """Unified response from Conversation AI."""
    reply: str = Field(..., description="The response text sent or suggested")
    suggested_reply: Optional[str] = Field(default=None, description="Draft response in Suggestive Mode")
    mode: ConversationAIMode
    channel: ChannelType
    bot_id: str
    lead: Optional[LeadProfile] = None
    appointment: Optional[AppointmentBooking] = None
    handoff_status: HandoffStatus = Field(default=HandoffStatus.NONE)
    current_flow_step: Optional[str] = None
    summary: Optional[ConversationSummaryReport] = None
    activity_log: Optional[Dict[str, Any]] = None
    response_time_ms: int = 0
