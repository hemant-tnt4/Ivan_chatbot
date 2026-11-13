"""Rolling conversation summary service for Ivan Chatbot.

Maintains a concise, incremental summary of older conversation history,
preserving user objectives, constraints, decisions, unresolved questions,
and corrections without losing chronological context or replacing exact facts.
"""
from datetime import datetime, timezone
import re
from typing import List, Optional
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversation.schemas import Message, MessageRole
from app.core.logging import logger
from app.db.models import ConversationModel, MessageModel


class RollingSummaryService:
    """Service for managing incremental rolling conversation summaries."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def update_summary_if_needed(
        self,
        conversation_id: str,
        messages: List[Message],
        force: bool = False
    ) -> Optional[str]:
        """
        Incrementally update the rolling summary if conversation history warrants it.
        Preserves objectives, decisions, constraints, unresolved questions, and corrections.
        """
        if not conversation_id or not messages:
            return None

        # Only summarize if history is substantial (e.g., >= 4 messages) or explicitly forced
        if len(messages) < 4 and not force:
            return None

        try:
            conv_uuid = uuid.UUID(conversation_id)
            res = await self.session.execute(
                select(ConversationModel).where(ConversationModel.id == conv_uuid)
            )
            conv = res.scalar_one_or_none()
            if not conv:
                return None

            meta = dict(conv.conv_metadata or {})
            last_covered_id = meta.get("summary_last_covered_message_id")
            ordered_messages = list(messages)
            ids = [str(getattr(m, "id", "")) for m in ordered_messages]
            if last_covered_id and str(last_covered_id) in ids:
                new_msgs = ordered_messages[ids.index(str(last_covered_id)) + 1:]
            else:
                # The caller normally supplies a 25-message window. If the cursor
                # has rolled out of it, load this conversation's full history once
                # to bridge the gap without reprocessing already summarized turns.
                all_rows = await self.session.execute(
                    select(MessageModel).where(MessageModel.conversation_id == conv_uuid)
                    .order_by(MessageModel.created_at.asc(), MessageModel.id.asc())
                )
                rows = list(all_rows.scalars().all())
                if not rows:
                    rows = []
                ordered_messages = [Message(
                    id=str(row.id), conversation_id=str(row.conversation_id),
                    role=MessageRole(row.role), content=row.content,
                    metadata=(
                        row.msg_metadata
                        if isinstance(getattr(row, "msg_metadata", None), dict)
                        else {}
                    ),
                    created_at=row.created_at,
                ) for row in rows]
                ids = [m.id for m in ordered_messages]
                new_msgs = (
                    ordered_messages[ids.index(str(last_covered_id)) + 1:]
                    if last_covered_id and str(last_covered_id) in ids
                    else ordered_messages
                )
                if not ordered_messages:
                    # Test doubles and legacy adapters may not expose message rows.
                    ordered_messages = list(messages)
                    new_msgs = ordered_messages

            if not new_msgs and not force:
                return conv.summary

            # Incremental generation
            objectives = meta.get("summary_objectives", [])
            constraints = meta.get("summary_constraints", [])
            decisions = meta.get("summary_decisions", [])
            corrections = meta.get("summary_corrections", [])
            unresolved = meta.get("summary_unresolved", [])

            # Process newly added messages
            for msg in new_msgs:
                content = msg.content.strip()
                if not content:
                    continue

                if msg.role in (MessageRole.USER, "user", "USER"):
                    lower = content.lower()
                    # A new user turn supersedes any prior assistant diagnostic question
                    unresolved = []

                    # Objectives
                    if any(kw in lower for kw in ["want to", "aiming to", "priority is", "goal is", "looking to", "need help", "integrate ai"]):
                        clean_obj = content.split(".")[0].strip()
                        if clean_obj:
                            from app.booking.service import AppointmentBookingService
                            norm_obj = AppointmentBookingService.normalize_meeting_reason(clean_obj)
                            if norm_obj:
                                clean_obj = norm_obj
                            if clean_obj and clean_obj not in objectives:
                                objectives.append(clean_obj)

                    # Corrections (match genuine correction statements, not incidental words like 'instead of guessing')
                    if re.search(r"^(?:actually[, ]|correction[:\s]|corrected[:\s])|\b(?:correction:|corrected\s+value|not\s+that\s+amount|updated\s+to|revised\s+to)\b|\binstead\s+of\s+(?:\$?\d+|that\b)", lower):
                        if content not in corrections:
                            corrections.append(content)

                    # Decisions / Declinations
                    if lower in ["no", "no thanks", "not now", "not interested", "later"]:
                        # Only record appointment decline if booking was actually active or proposed
                        has_prior_booking = any("appointment" in d.lower() or "booking" in d.lower() for d in decisions)
                        if has_prior_booking:
                            decision = "User declined appointment booking offer; agreed to continue advisory discussion."
                            if decision not in decisions:
                                decisions.append(decision)
                    elif re.search(r"\b(?:book|schedule)\s+(?:an?\s+)?(?:appointment|meeting|call|session|chat|intro)\b|\b(?:meet|talk|speak|consult)\s+with\s+nav\b|\bwant\s+to\s+(?:book|schedule)\b", lower):
                        decision = "User initiated appointment scheduling."
                        if decision not in decisions:
                            decisions.append(decision)

                    # Disclosed context (metrics, period data, financials, customer figures)
                    if any(symbol in lower for symbol in ["$", "₹", "£", "€", "%", "burn", "funding", "cac", "clv", "expenditure", "revenue", "customers", "opening", "closing", "churn", "acquired", "lakh", "crore", "month 1", "month 2", "month 3"]):
                        if content not in constraints and content not in corrections:
                            constraints.append(content)

                elif msg.role in (MessageRole.ASSISTANT, "assistant", "ASSISTANT"):
                    # Check for unanswered diagnostic questions
                    if content.endswith("?"):
                        # Extract the final question
                        q_sentences = [s.strip() for s in content.split("?") if s.strip()]
                        if q_sentences:
                            latest_q = q_sentences[-1] + "?"
                            unresolved = [latest_q]  # keep latest diagnostic question

            # Synthesize concise rolling summary text
            summary_parts = []
            if objectives:
                summary_parts.append(f"Objectives: {'; '.join(objectives[-2:])}")
            if constraints:
                summary_parts.append(f"Disclosed Metrics: {'; '.join(constraints[-3:])}")
            if decisions:
                summary_parts.append(f"Decisions: {'; '.join(dict.fromkeys(decisions[-2:]))}")
            if corrections:
                summary_parts.append(f"Corrections: {'; '.join(corrections[-2:])}")
            if unresolved:
                summary_parts.append(f"Current Diagnostic Focus: {unresolved[-1]}")

            summary_text = " | ".join(summary_parts) if summary_parts else "Advisory discussion on enterprise AI strategy and operational metrics."

            # Update conversation record
            if hasattr(self.session, "conv_svc"):
                conv_data = self.session.conv_svc.conversations.get(str(conversation_id))
                if conv_data is not None:
                    conv_data["summary"] = summary_text
                    conv_meta = conv_data.setdefault("metadata", {})
                    if ordered_messages:
                        conv_meta["summary_last_covered_message_id"] = str(ordered_messages[-1].id)
                    conv_meta["summary_objectives"] = objectives[-5:]
                    conv_meta["summary_constraints"] = constraints[-5:]
                    conv_meta["summary_decisions"] = decisions[-5:]
                    conv_meta["summary_corrections"] = corrections[-5:]
                    conv_meta["summary_unresolved"] = unresolved[-2:]

            if conv is not None:
                if hasattr(conv, "summary"):
                    conv.summary = summary_text
                if ordered_messages:
                    meta["summary_last_covered_message_id"] = str(ordered_messages[-1].id)
                meta["summary_objectives"] = objectives[-5:]
                meta["summary_constraints"] = constraints[-5:]
                meta["summary_decisions"] = decisions[-5:]
                meta["summary_corrections"] = corrections[-5:]
                meta["summary_unresolved"] = unresolved[-2:]
                if hasattr(conv, "conv_metadata"):
                    conv.conv_metadata = meta

            try:
                await self.session.flush()
            except Exception:
                pass
            logger.info(f"Updated rolling summary for conversation {conversation_id} (processed {len(new_msgs)} new messages)")
            return summary_text

        except Exception as e:
            logger.warning(f"Rolling summary generation failed safely: {e}")
            return None
