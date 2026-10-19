"""
Conversation Summaries, AI Activity Logs, and Analytics Engine.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
from app.conversation_ai.schemas import (
    AIActivityLog,
    ConversationSummaryReport,
    LeadProfile,
    LeadQualificationStatus
)
from app.core.logging import logger


class AnalyticsService:
    """Collects AI activity logs, computes metrics, and generates executive summaries."""

    def __init__(self):
        self._logs: List[AIActivityLog] = []

    def log_activity(self, log_entry: AIActivityLog):
        """Records an AI interaction event."""
        self._logs.append(log_entry)
        logger.debug(f"Logged AI activity: {log_entry.sender_id} via {log_entry.channel.value}")

    def generate_conversation_summary(
        self,
        messages: List[Dict[str, str]],
        lead: Optional[LeadProfile] = None,
        appointment_booked: bool = False,
        handoff_required: bool = False
    ) -> ConversationSummaryReport:
        """Generates structured CRM summary, sentiment score, and action items."""
        if not messages:
            return ConversationSummaryReport(summary="Empty conversation.")

        user_messages = [m["content"] for m in messages if m.get("role") == "user"]
        full_text = " ".join(user_messages).lower()

        # Sentiment analysis heuristic
        positive_cues = ("great", "thanks", "perfect", "awesome", "interested", "yes", "book", "sounds good")
        negative_cues = ("no", "bad", "expensive", "slow", "complaint", "frustrated", "terrible")

        pos_count = sum(full_text.count(w) for w in positive_cues)
        neg_count = sum(full_text.count(w) for w in negative_cues)

        if neg_count > pos_count:
            sentiment = "negative"
        elif pos_count > 0:
            sentiment = "positive"
        else:
            sentiment = "neutral"

        # Key points & summary synthesis
        lead_name = (lead.name if lead and lead.name else "The user")
        summary_text = f"{lead_name} engaged via chat discussing AI Strategy & Governance. "

        key_points = []
        if lead and lead.company:
            key_points.append(f"Company: {lead.company}")
        if lead and lead.budget:
            key_points.append(f"Budget: {lead.budget}")
        if lead and lead.timeline:
            key_points.append(f"Timeline: {lead.timeline}")
        if appointment_booked:
            key_points.append("Booked an AI Strategy Discovery Session")

        action_items = []
        if appointment_booked:
            action_items.append("Send calendar invite and preparatory brief")
        if handoff_required:
            action_items.append("Human agent outreach required within 15 minutes")
        if lead and lead.qualification_score >= 60 and not appointment_booked:
            action_items.append("High-value prospect: follow up with booking invite")

        return ConversationSummaryReport(
            summary=summary_text.strip(),
            sentiment=sentiment,
            key_points=key_points,
            action_items=action_items,
            lead_score=lead.qualification_score if lead else 0,
            qualification_status=lead.qualification_status if lead else LeadQualificationStatus.PROSPECT,
            appointment_booked=appointment_booked,
            handoff_required=handoff_required
        )

    def get_analytics(self) -> Dict[str, Any]:
        """Calculates dashboard performance metrics."""
        total_messages = len(self._logs)
        unique_senders = len(set(log.sender_id for log in self._logs))

        # Channel distribution
        channel_counts: Dict[str, int] = {}
        for log in self._logs:
            ch = log.channel.value
            channel_counts[ch] = channel_counts.get(ch, 0) + 1

        avg_latency = (
            sum(log.response_time_ms for log in self._logs) / total_messages
            if total_messages > 0 else 0
        )

        return {
            "total_messages": total_messages,
            "unique_conversations": unique_senders,
            "channel_distribution": channel_counts,
            "average_response_time_ms": round(avg_latency, 1),
            "recent_activity_count": min(total_messages, 50),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

    def list_logs(self, limit: int = 50) -> List[AIActivityLog]:
        """Returns recent activity logs."""
        return self._logs[-limit:]


# Global singleton
analytics_service = AnalyticsService()
