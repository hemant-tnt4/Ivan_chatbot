"""
Unified GoHighLevel Conversation AI Master Orchestrator.

Orchestrates:
- 24/7 AI-powered customer conversations
- Multi-channel formatting (SMS, WhatsApp, Webchat, Email, Social)
- Automated lead responses, qualification, information extraction & custom fields
- Appointment booking, rescheduling, and cancellation
- Knowledge Base / Website FAQ retrieval
- Custom AI instructions, brand voice & tone
- Human agent handoff & sentiment monitoring
- Auto-pilot and Suggestive AI modes
- Conversation flow builder & conditional logic
- Multimodal audio/voice & image understanding
- Conversation summaries & analytics logging
- Workflow triggers & automated follow-ups
"""

import time
import asyncio
from typing import Optional, Dict, Any, List

from app.conversation_ai.schemas import (
    GHLMessageRequest,
    GHLMessageResponse,
    ConversationAIMode,
    HandoffStatus,
    ChannelType
)
from app.conversation_ai.bot_manager import bot_manager
from app.conversation_ai.channel_handler import ChannelHandler
from app.conversation_ai.lead_service import lead_service
from app.conversation_ai.booking_service import booking_service
from app.conversation_ai.flow_engine import flow_engine
from app.conversation_ai.handoff_service import handoff_service
from app.conversation_ai.multimodal_service import MultimodalService
from app.conversation_ai.workflow_service import workflow_service
from app.conversation_ai.analytics_service import analytics_service, AIActivityLog
from app.core.logging import logger


class ConversationAIOrchestrator:
    """Master controller executing the complete GHL Conversation AI pipeline."""

    async def process_message(self, request: GHLMessageRequest) -> GHLMessageResponse:
        """
        Executes complete multi-channel conversation processing turn.
        """
        start_time = time.time()
        bot = bot_manager.get_bot(request.bot_id)

        # 1. Audio Voice Note Transcription (if provided)
        message_text = request.message
        if request.audio_base64:
            transcribed = await MultimodalService.process_audio_message(request.audio_base64)
            message_text = f"{message_text}\n[Voice Note]: {transcribed}".strip()

        # 2. Check Human Agent Handoff Status
        if handoff_service.is_ai_paused(request.sender_id):
            logger.info(f"AI is paused for {request.sender_id} due to active human agent handoff.")
            return GHLMessageResponse(
                reply="An agent is currently assigned to this conversation. A representative will be with you shortly.",
                mode=bot.mode,
                channel=request.channel,
                bot_id=bot.id,
                handoff_status=HandoffStatus.PENDING_AGENT,
                response_time_ms=int((time.time() - start_time) * 1000)
            )

        if handoff_service.check_handoff_needed(message_text, bot):
            handoff_service.trigger_handoff(request.sender_id, "User requested human agent or negative sentiment")
            await workflow_service.trigger_event("handoff_triggered", {
                "sender_id": request.sender_id,
                "channel": request.channel.value,
                "message": message_text
            })
            return GHLMessageResponse(
                reply="I have flagged your request for a human team member. A specialist will follow up with you promptly.",
                mode=bot.mode,
                channel=request.channel,
                bot_id=bot.id,
                handoff_status=HandoffStatus.REQUESTED,
                response_time_ms=int((time.time() - start_time) * 1000)
            )

        # 3. Operating Hours Check (24/7 vs Business Hours)
        if not bot_manager.is_within_operating_hours(bot):
            return GHLMessageResponse(
                reply=bot.out_of_hours_message,
                mode=bot.mode,
                channel=request.channel,
                bot_id=bot.id,
                response_time_ms=int((time.time() - start_time) * 1000)
            )

        # 4. Lead Profile & Data Collection
        lead = lead_service.get_or_create_lead(
            sender_id=request.sender_id,
            channel=request.channel,
            initial_fields=request.custom_fields
        )
        lead, extracted_data = lead_service.extract_and_update_lead_info(lead.id, message_text)

        # 5. Conversation Flow Step & Branching
        current_step = flow_engine.evaluate_transition(lead.id, lead)

        # 6. Appointment Booking Intent Detection
        booking_intent = booking_service.detect_booking_intent(message_text)
        appointment = None
        appointment_reply = None

        if booking_intent == "cancel":
            cancelled = booking_service.cancel_appointment(lead.id)
            if cancelled:
                appointment_reply = "Your appointment has been cancelled. Let us know whenever you'd like to reschedule!"
                await workflow_service.trigger_event("appointment_cancelled", {"lead_id": lead.id})
            else:
                appointment_reply = "I couldn't find an active appointment to cancel. Would you like to schedule one?"

        elif booking_intent == "reschedule":
            start_dt, end_dt = booking_service.parse_requested_time(message_text)
            appointment = booking_service.reschedule_appointment(lead.id, start_dt.isoformat())
            appointment_reply = (
                f"Your appointment has been successfully rescheduled to {start_dt.strftime('%A, %B %d at %I:%M %p UTC')}. "
                "A confirmation calendar invite has been updated."
            )
            await workflow_service.trigger_event("appointment_rescheduled", {"lead_id": lead.id, "time": start_dt.isoformat()})

        elif booking_intent == "book":
            start_dt, end_dt = booking_service.parse_requested_time(message_text)
            appointment = booking_service.book_appointment(
                lead_id=lead.id,
                bot_id=bot.id,
                start_time=start_dt.isoformat(),
                end_time=end_dt.isoformat(),
                notes=f"Channel: {request.channel.value}"
            )
            appointment_reply = (
                f"Your appointment is confirmed for {start_dt.strftime('%A, %B %d at %I:%M %p UTC')}! "
                "Looking forward to speaking with you."
            )
            await workflow_service.trigger_event("appointment_booked", {
                "lead_id": lead.id,
                "start_time": appointment.start_time,
                "channel": request.channel.value
            })

        # 7. Response Generation (Booking vs Flow Prompt vs Knowledge Base)
        if appointment_reply:
            raw_reply = appointment_reply
        else:
            # Generate contextual response based on bot instructions, tone, and flow step
            raw_reply = await self._generate_response(bot, current_step, lead, message_text)

        # 8. Channel Specific Formatting
        formatted_reply = ChannelHandler.format_outgoing_message(raw_reply, request.channel)

        # 9. Simulated Response Timing Delay
        if bot.response_delay_seconds > 0:
            await asyncio.sleep(min(bot.response_delay_seconds, 2.0))

        # 10. Conversation Summary & Activity Logging
        history_snapshot = [
            {"role": "user", "content": message_text},
            {"role": "assistant", "content": formatted_reply}
        ]
        summary = analytics_service.generate_conversation_summary(
            history_snapshot,
            lead=lead,
            appointment_booked=(appointment is not None),
            handoff_required=False
        )

        elapsed_ms = int((time.time() - start_time) * 1000)

        log_entry = AIActivityLog(
            bot_id=bot.id,
            channel=request.channel,
            sender_id=request.sender_id,
            user_message=message_text,
            ai_response=formatted_reply,
            mode=bot.mode,
            intent_detected=booking_intent or current_step.step_type.value,
            flow_step=current_step.name,
            lead_score_change=lead.qualification_score,
            handoff_flag=False,
            tokens_used=len(message_text.split()) + len(formatted_reply.split()),
            response_time_ms=elapsed_ms
        )
        analytics_service.log_activity(log_entry)

        # 11. Suggestive vs Auto-pilot Mode Output
        is_suggestive = (bot.mode == ConversationAIMode.SUGGESTIVE)
        user_facing_reply = (
            "[Draft Suggestion for Agent Approval]: " + formatted_reply
            if is_suggestive else formatted_reply
        )

        return GHLMessageResponse(
            reply=user_facing_reply,
            suggested_reply=formatted_reply if is_suggestive else None,
            mode=bot.mode,
            channel=request.channel,
            bot_id=bot.id,
            lead=lead,
            appointment=appointment,
            handoff_status=HandoffStatus.NONE,
            current_flow_step=current_step.name,
            summary=summary,
            activity_log={
                "intent": booking_intent or current_step.step_type.value,
                "step": current_step.name,
                "lead_score": lead.qualification_score
            },
            response_time_ms=elapsed_ms
        )

    async def _generate_response(
        self,
        bot,
        current_step,
        lead,
        user_message: str
    ) -> str:
        """Assembles prompt and calls LLM or provides tailored consultative reply."""
        # Try calling existing LLMGateway if configured
        try:
            from app.llm.gateway import LLMGateway
            from app.context.schemas import LLMMessage
            from app.llm.schemas import LLMRequest

            system_prompt = bot_manager.build_system_prompt(bot)
            step_prompt = f"\nCurrent Flow Goal: {current_step.prompt_instruction}"
            lead_context = (
                f"\nKnown Lead Context: Name={lead.name or 'Unknown'}, "
                f"Company={lead.company or 'Unknown'}, Budget={lead.budget or 'Unknown'}"
            )

            gateway = LLMGateway()
            messages = [
                LLMMessage(role="system", content=f"{system_prompt}\n{step_prompt}\n{lead_context}"),
                LLMMessage(role="user", content=user_message)
            ]

            llm_response = await gateway.generate(messages=messages)
            if llm_response and llm_response.content:
                return llm_response.content
        except Exception as e:
            logger.debug(f"LLM gateway invocation fallback: {e}")

        # Deterministic intelligent fallback aligned with Ivan persona & Flow step
        msg_lower = user_message.lower()

        if any(w in msg_lower for w in ("hello", "hi", "hey", "start", "good morning")):
            return (
                f"Hello! I'm {bot.name}. We help enterprise leaders navigate AI strategy, digital transformation, "
                "and governance maturity. What strategic initiatives or questions are top of mind for your team today?"
            )
        elif any(w in msg_lower for w in ("price", "cost", "pricing", "budget", "package")):
            return (
                "Our AI strategic advisory engagements are customized to your enterprise scale and maturity level. "
                "Could you share your approximate timeline and organization size so I can give you an accurate scope?"
            )
        elif any(w in msg_lower for w in ("smaf", "framework", "maturity", "governance")):
            return (
                "The Strategic Maturity Alignment Framework (SMAF 5x5) evaluates enterprise readiness across Vision, "
                "Data Readiness, Model Validation, Governance, and Scalability. Would you like to schedule an AI discovery session to assess your tier?"
            )
        else:
            return (
                f"Thank you for sharing. In our experience with strategic transformation, aligning organizational readiness "
                f"with clear guardrails is essential. Would you be open to a 30-minute discovery session with our advisory team to discuss this further?"
            )


# Global orchestrator singleton
conversation_ai = ConversationAIOrchestrator()
