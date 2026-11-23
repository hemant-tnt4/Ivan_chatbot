"""
GoHighLevel (GHL) Conversation AI Engine.

Comprehensive enterprise conversational AI suite including:
- 24/7 AI-Powered Conversations
- Multi-Channel Support (SMS, WhatsApp, Webchat, Email, Social)
- Lead Qualification, Information Collection & Custom Fields
- Appointment Booking, Rescheduling & Cancellation
- AI FAQ & Knowledge Base Integration
- Custom Voice, Tone & Persona Instructions
- Auto-pilot & Suggestive AI Modes
- Conversation Flow Builder & Conditional Logic
- Human Agent Handoff & Sentiment Monitoring
- Multimodal Audio/Voice & Image Understanding
- Automated Follow-ups & Workflow Webhooks
- Analytics, Activity Logs & Summaries
- Multi-Bot Management & Sandbox Testing
"""

from app.conversation_ai.schemas import (
    ChannelType,
    ConversationAIMode,
    LeadQualificationStatus,
    AppointmentStatus,
    BotConfiguration,
    GHLMessageRequest,
    GHLMessageResponse
)

__all__ = [
    "ChannelType",
    "ConversationAIMode",
    "LeadQualificationStatus",
    "AppointmentStatus",
    "BotConfiguration",
    "GHLMessageRequest",
    "GHLMessageResponse",
]
