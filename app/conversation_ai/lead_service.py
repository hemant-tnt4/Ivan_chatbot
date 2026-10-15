"""
Lead Information Collection, Qualification, and Custom Fields Service.
"""

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from app.conversation_ai.schemas import ChannelType, LeadProfile, LeadQualificationStatus
from app.core.logging import logger


class LeadService:
    """Manages lead data capture, BANT qualification scoring, and custom fields."""

    # Regex patterns for contact information extraction
    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b")
    PHONE_PATTERN = re.compile(r"(\+?\d{1,3}[-.\s]?)?(\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}")
    BUDGET_PATTERN = re.compile(r"(\$\s*\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:k|grand|thousand|m|million))?|\b\d+\s*(?:k|grand|thousand|m|million)\b)", re.I)

    def __init__(self):
        self._leads: Dict[str, LeadProfile] = {}

    def get_or_create_lead(
        self,
        sender_id: str,
        channel: ChannelType = ChannelType.WEBCHAT,
        initial_fields: Optional[Dict[str, Any]] = None,
        lead_id: Optional[str] = None
    ) -> LeadProfile:
        """Finds existing lead by sender_id or creates a new lead profile."""
        for lead in self._leads.values():
            if lead.id == sender_id or lead.email == sender_id or lead.phone == sender_id:
                if initial_fields:
                    self.update_custom_fields(lead.id, initial_fields)
                return lead

        # Create new lead
        new_id = lead_id or (
            sender_id if "@" in sender_id or sender_id.startswith("+") else str(uuid.uuid4())
        )
        lead = LeadProfile(
            id=new_id,
            source_channel=channel,
            custom_fields=initial_fields or {}
        )

        # If sender_id looks like email or phone, assign immediately
        if self.EMAIL_PATTERN.match(sender_id):
            lead.email = sender_id
        elif self.PHONE_PATTERN.match(sender_id):
            lead.phone = sender_id

        self._leads[new_id] = lead
        logger.info(f"Initialized lead profile: {new_id} via {channel.value}")
        return lead

    def extract_and_update_lead_info(
        self,
        lead_id: str,
        message: str
    ) -> Tuple[LeadProfile, Dict[str, Any]]:
        """
        Extracts contact info, budget, timeline, and company name from message,
        updates lead profile, and recalculates qualification score.
        """
        lead = self._leads.get(lead_id)
        if not lead:
            lead = self.get_or_create_lead(lead_id)

        extracted: Dict[str, Any] = {}

        # 1. Email extraction
        if not lead.email:
            email_match = self.EMAIL_PATTERN.search(message)
            if email_match:
                lead.email = email_match.group(0)
                extracted["email"] = lead.email

        # 2. Phone extraction
        if not lead.phone:
            phone_match = self.PHONE_PATTERN.search(message)
            if phone_match and len(re.sub(r"\D", "", phone_match.group(0))) >= 10:
                lead.phone = phone_match.group(0)
                extracted["phone"] = lead.phone

        # 3. Name extraction ("My name is John", "I am Alice", "This is Bob")
        if not lead.name:
            name_match = re.search(r"\b(?:my name is|i am|this is|i'm)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", message, re.I)
            if name_match:
                lead.name = name_match.group(1).strip()
                extracted["name"] = lead.name

        # 4. Company extraction ("at [Company]", "from [Company]", "with [Company]")
        if not lead.company:
            company_match = re.search(r"\b(?:from|at|company is|work with|represent)\s+([A-Z][a-zA-Z0-9&]+(?:\s+[A-Z][a-zA-Z0-9&]+)*)", message)
            if company_match:
                lead.company = company_match.group(1).strip()
                extracted["company"] = lead.company

        # 5. Budget extraction
        budget_match = self.BUDGET_PATTERN.search(message)
        if not budget_match:
            budget_match = re.search(r"(?:budget|spend|cost|invest(?:ment)?)\s*(?:is|of|around|about)?\s*(\$?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[kKmM])?)", message, re.I)
        if budget_match:
            lead.budget = budget_match.group(1 if budget_match.lastindex else 0).strip()
            extracted["budget"] = lead.budget

        # 6. Timeline extraction
        timeline_keywords = ("immediate", "asap", "this month", "next quarter", "within 3 months", "soon", "1-2 weeks")
        for kw in timeline_keywords:
            if kw in message.lower():
                lead.timeline = kw
                extracted["timeline"] = lead.timeline
                break

        # Recalculate qualification score
        self._calculate_qualification(lead)
        lead.updated_at = datetime.now(timezone.utc).isoformat()

        if extracted:
            logger.info(f"Updated lead {lead_id} with extracted fields: {extracted}")

        return lead, extracted

    def update_custom_fields(self, lead_id: str, fields: Dict[str, Any]) -> LeadProfile:
        """Adds or updates arbitrary custom data fields on a lead."""
        lead = self._leads.get(lead_id)
        if not lead:
            lead = self.get_or_create_lead(lead_id)

        lead.custom_fields.update(fields)
        lead.updated_at = datetime.now(timezone.utc).isoformat()
        return lead

    def _calculate_qualification(self, lead: LeadProfile):
        """Computes BANT qualification score (0 - 100) and status."""
        score = 0

        # Identity points
        if lead.name:
            score += 15
        if lead.email:
            score += 20
        if lead.phone:
            score += 20
        if lead.company:
            score += 15

        # BANT criteria points
        if lead.budget:
            score += 15
            # Bonus for high budget
            if any(h in lead.budget.lower() for h in ("50k", "100k", "million", "m")):
                score += 5
        if lead.timeline:
            score += 15

        lead.qualification_score = min(score, 100)

        # Update status according to score
        if lead.qualification_score >= 80:
            lead.qualification_status = LeadQualificationStatus.QUALIFIED
        elif lead.qualification_score >= 60:
            lead.qualification_status = LeadQualificationStatus.HOT
        elif lead.qualification_score >= 35:
            lead.qualification_status = LeadQualificationStatus.WARM
        elif lead.qualification_score > 0:
            lead.qualification_status = LeadQualificationStatus.PROSPECT
        else:
            lead.qualification_status = LeadQualificationStatus.UNQUALIFIED

    def get_lead(self, lead_id: str) -> Optional[LeadProfile]:
        """Retrieves a lead profile."""
        return self._leads.get(lead_id)

    def list_leads(self) -> Dict[str, LeadProfile]:
        """Returns all lead profiles."""
        return self._leads


# Global singleton
lead_service = LeadService()
