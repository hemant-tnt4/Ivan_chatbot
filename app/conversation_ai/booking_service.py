"""
Appointment Booking, Rescheduling, Cancellation, and Calendar Integration Service.
"""

import re
import uuid
from typing import List, Optional, Dict, Tuple
from datetime import datetime, timedelta, timezone

from app.conversation_ai.schemas import (
    AppointmentBooking,
    AppointmentSlot,
    AppointmentStatus
)
from app.core.logging import logger


class BookingService:
    """Manages appointment calendar slots, booking, rescheduling, and cancellations."""

    # Keywords signaling booking, reschedule, or cancellation intents
    BOOKING_KEYWORDS = ("book", "schedule", "meeting", "call", "appointment", "demo", "consultation", "session")
    RESCHEDULE_KEYWORDS = ("reschedule", "change time", "move meeting", "change appointment", "different time", "postpone")
    CANCEL_KEYWORDS = ("cancel meeting", "cancel appointment", "cancel call", "don't want to meet", "abort booking")

    def __init__(self):
        self._appointments: Dict[str, AppointmentBooking] = {}
        self._booked_slots: Dict[str, str] = {}  # slot_key -> appointment_id

    def get_available_slots(
        self,
        calendar_id: str = "default_calendar",
        days_ahead: int = 5,
        slot_duration_minutes: int = 30
    ) -> List[AppointmentSlot]:
        """Generates available calendar slots during business hours (9:00 - 17:00 UTC)."""
        slots = []
        now = datetime.now(timezone.utc)

        # Generate slots for upcoming business days
        for day_offset in range(1, days_ahead + 1):
            date = (now + timedelta(days=day_offset)).date()
            if date.weekday() >= 5:  # Skip weekends
                continue

            for hour in (10, 11, 14, 15, 16):  # 10 AM, 11 AM, 2 PM, 3 PM, 4 PM
                start_dt = datetime(date.year, date.month, date.day, hour, 0, tzinfo=timezone.utc)
                end_dt = start_dt + timedelta(minutes=slot_duration_minutes)
                slot_id = f"{calendar_id}_{start_dt.strftime('%Y%m%d_%H%M')}"

                is_available = slot_id not in self._booked_slots

                slots.append(AppointmentSlot(
                    slot_id=slot_id,
                    calendar_id=calendar_id,
                    start_time=start_dt.isoformat(),
                    end_time=end_dt.isoformat(),
                    available=is_available
                ))

        return slots

    def detect_booking_intent(self, message: str) -> Optional[str]:
        """Identifies if the user is asking to book, reschedule, or cancel."""
        msg_lower = message.lower()

        if any(w in msg_lower for w in self.CANCEL_KEYWORDS):
            return "cancel"
        if any(w in msg_lower for w in self.RESCHEDULE_KEYWORDS):
            return "reschedule"
        if any(w in msg_lower for w in self.BOOKING_KEYWORDS):
            return "book"
        return None

    def parse_requested_time(self, message: str) -> Optional[Tuple[datetime, datetime]]:
        """Extracts desired appointment date/time from natural language."""
        msg_lower = message.lower()
        now = datetime.now(timezone.utc)

        target_date = None
        if "tomorrow" in msg_lower:
            target_date = (now + timedelta(days=1)).date()
        elif "today" in msg_lower:
            target_date = now.date()
        else:
            # Check for weekday names ("friday", "monday", etc.)
            weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
            for idx, day_name in enumerate(weekdays):
                if day_name in msg_lower:
                    days_ahead = (idx - now.weekday()) % 7
                    if days_ahead == 0:
                        days_ahead = 7
                    target_date = (now + timedelta(days=days_ahead)).date()
                    break

        if not target_date:
            target_date = (now + timedelta(days=1)).date()

        # Parse hour (e.g., "3pm", "3:00 pm", "10am", "14:00", "2 pm")
        hour_match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", msg_lower)
        hour = 14  # Default 2 PM
        minute = 0

        if hour_match:
            raw_hour = int(hour_match.group(1))
            raw_minute = int(hour_match.group(2) or 0)
            ampm = (hour_match.group(3) or "").lower()

            if ampm == "pm" and raw_hour < 12:
                raw_hour += 12
            elif ampm == "am" and raw_hour == 12:
                raw_hour = 0
            elif not ampm and raw_hour < 9:
                raw_hour += 12  # Assume afternoon for single digits without AM

            hour = raw_hour
            minute = raw_minute

        start_dt = datetime(target_date.year, target_date.month, target_date.day, hour, minute, tzinfo=timezone.utc)
        end_dt = start_dt + timedelta(minutes=30)
        return start_dt, end_dt

    def book_appointment(
        self,
        lead_id: str,
        bot_id: str = "default",
        calendar_id: str = "default_calendar",
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        notes: Optional[str] = None
    ) -> AppointmentBooking:
        """Books a confirmed appointment slot."""
        if not start_time:
            # Pick first available slot
            available = [s for s in self.get_available_slots(calendar_id) if s.available]
            if not available:
                raise ValueError("No available slots found for calendar.")
            slot = available[0]
            start_time = slot.start_time
            end_time = slot.end_time

        appointment_id = str(uuid.uuid4())
        booking = AppointmentBooking(
            id=appointment_id,
            lead_id=lead_id,
            bot_id=bot_id,
            calendar_id=calendar_id,
            start_time=start_time,
            end_time=end_time or (datetime.fromisoformat(start_time) + timedelta(minutes=30)).isoformat(),
            status=AppointmentStatus.CONFIRMED,
            notes=notes
        )

        slot_key = f"{calendar_id}_{start_time}"
        self._booked_slots[slot_key] = appointment_id
        self._appointments[appointment_id] = booking

        logger.info(f"Booked appointment {appointment_id} for lead {lead_id} at {start_time}")
        return booking

    def reschedule_appointment(
        self,
        lead_id: str,
        new_start_time: str,
        calendar_id: str = "default_calendar"
    ) -> Optional[AppointmentBooking]:
        """Reschedules existing appointment for lead."""
        # Find active appointment for lead
        booking = self.get_lead_appointment(lead_id)
        if not booking:
            # If no existing booking, create new
            return self.book_appointment(lead_id=lead_id, calendar_id=calendar_id, start_time=new_start_time)

        # Free old slot
        old_slot_key = f"{booking.calendar_id}_{booking.start_time}"
        if old_slot_key in self._booked_slots:
            del self._booked_slots[old_slot_key]

        # Book new slot
        booking.start_time = new_start_time
        booking.end_time = (datetime.fromisoformat(new_start_time) + timedelta(minutes=30)).isoformat()
        booking.status = AppointmentStatus.RESCHEDULED

        new_slot_key = f"{calendar_id}_{new_start_time}"
        self._booked_slots[new_slot_key] = booking.id

        logger.info(f"Rescheduled appointment {booking.id} to {new_start_time}")
        return booking

    def cancel_appointment(self, lead_id: str) -> Optional[AppointmentBooking]:
        """Cancels an appointment for a lead and frees the calendar slot."""
        booking = self.get_lead_appointment(lead_id)
        if not booking:
            return None

        old_slot_key = f"{booking.calendar_id}_{booking.start_time}"
        if old_slot_key in self._booked_slots:
            del self._booked_slots[old_slot_key]

        booking.status = AppointmentStatus.CANCELLED
        logger.info(f"Cancelled appointment {booking.id} for lead {lead_id}")
        return booking

    def get_lead_appointment(self, lead_id: str) -> Optional[AppointmentBooking]:
        """Retrieves active appointment for a given lead."""
        for appt in self._appointments.values():
            if appt.lead_id == lead_id and appt.status in (AppointmentStatus.BOOKED, AppointmentStatus.CONFIRMED, AppointmentStatus.RESCHEDULED):
                return appt
        return None

    def list_appointments(self) -> List[AppointmentBooking]:
        """Returns all appointments."""
        return list(self._appointments.values())


# Global singleton
booking_service = BookingService()
