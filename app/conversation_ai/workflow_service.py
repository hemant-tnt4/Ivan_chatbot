"""
Workflow Integration, Webhooks, and Automated Lead Follow-up Service.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import httpx
from app.conversation_ai.schemas import LeadProfile, AppointmentBooking
from app.core.logging import logger


class WorkflowService:
    """Dispatches webhook events to CRMs (GHL, Zapier, Make) and manages follow-up sequences."""

    def __init__(self):
        self._webhook_urls: List[str] = []
        self._pending_follow_ups: Dict[str, Dict[str, Any]] = {}

    def register_webhook_url(self, url: str):
        """Registers external webhook endpoint to receive conversation and lead events."""
        if url not in self._webhook_urls:
            self._webhook_urls.append(url)
            logger.info(f"Registered external workflow webhook: {url}")

    async def trigger_event(self, event_name: str, payload: Dict[str, Any]):
        """Dispatches an asynchronous webhook notification for external workflows."""
        event_data = {
            "event": event_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": payload
        }
        logger.info(f"Triggered workflow event: '{event_name}'")

        if not self._webhook_urls:
            return

        async with httpx.AsyncClient(timeout=5.0) as client:
            for url in self._webhook_urls:
                try:
                    await client.post(url, json=event_data)
                except Exception as e:
                    logger.warning(f"Failed to deliver webhook to {url}: {e}")

    def schedule_lead_follow_up(self, lead: LeadProfile, reason: str = "booking_nudge"):
        """Schedules automated lead follow-up reminder."""
        self._pending_follow_ups[lead.id] = {
            "lead_id": lead.id,
            "scheduled_at": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
            "status": "pending"
        }
        logger.info(f"Scheduled automated follow-up for lead {lead.id}: {reason}")

    def generate_follow_up_message(self, lead: LeadProfile) -> str:
        """Crafts personalized follow-up message when lead goes silent."""
        name = lead.name or "there"
        if lead.qualification_score >= 60:
            return (
                f"Hi {name}, Ivan here. Just following up on our discussion regarding your AI strategy initiatives. "
                "Would tomorrow at 10 AM or 2 PM work for a quick discovery call to explore how we can support you?"
            )
        else:
            return (
                f"Hi {name}, checking in to see if you had any other questions about our AI governance frameworks. "
                "Let me know if you would like me to share more details!"
            )


# Global singleton
workflow_service = WorkflowService()
