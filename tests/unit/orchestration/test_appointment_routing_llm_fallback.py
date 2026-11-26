"""Appointment routing: validated LLM intent classification may satisfy the
positive escalation qualification when the deterministic regexes miss the
phrasing. Regex vetoes always take precedence over the LLM signal."""

from types import SimpleNamespace

import pytest

from app.booking.service import AppointmentBookingService
from app.core.config import settings
from app.intelligence.schemas import IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator

# Phrasing no qualification regex covers (IMPLICIT_TALK_NAV / BOOKING_INTENT /
# EXPLICIT_CONSENT_BOOKING all miss it), and that no veto pattern matches.
SEMANTIC_BOOKING_MESSAGE = (
    "we would like him personally involved in shaping our ai adoption roadmap "
    "before we invest further"
)

# The live transcript message that was misrouted to the consultative clarify
# loop: "communicate directly with Nav" was missing from the talk-to-Nav verbs.
TRANSCRIPT_MESSAGE = (
    "I am facing a problem in integrating AI in my existing business, and I hear that "
    "Nav has a expertise to help me with this so I need to communicate directly with Nav "
    "regarding that."
)


class TestTalkToNavVerbCoverage:
    def test_communicate_directly_with_nav_matches(self):
        assert AppointmentBookingService.IMPLICIT_TALK_NAV_PATTERN.search(TRANSCRIPT_MESSAGE)

    def test_communicate_with_him_matches(self):
        assert AppointmentBookingService.IMPLICIT_TALK_NAV_PATTERN.search(
            "I want to communicate with him about our data pipeline"
        )

    def test_non_nav_communication_is_not_meeting_intent(self):
        assert not AppointmentBookingService.IMPLICIT_TALK_NAV_PATTERN.search(
            "communicate with your team through the API"
        )

    def test_existing_verbs_still_match(self):
        for message in (
            "I need to speak directly with Nav regarding that",
            "I want to talk to him about our roadmap",
            "I need to get in touch with him about the proposal",
        ):
            assert AppointmentBookingService.IMPLICIT_TALK_NAV_PATTERN.search(message), message

    def test_transcript_message_qualifies_deterministically(self):
        """Live-case regression: the fast path now enters the offer flow without LLM."""
        assert ConversationQAOrchestrator._is_appointment_escalation_eligible(TRANSCRIPT_MESSAGE)


class TestLLMIntentRoutingFallback:
    @staticmethod
    def _intent(intent_type, metadata=None):
        return SimpleNamespace(intent_type=intent_type, metadata=metadata or {})

    def test_semantic_message_routed_by_llm_classification(self):
        gate = ConversationQAOrchestrator._is_appointment_escalation_eligible
        assert not gate(SEMANTIC_BOOKING_MESSAGE)
        assert gate(
            SEMANTIC_BOOKING_MESSAGE,
            intent_result=self._intent(IntentType.APPOINTMENT_BOOKING),
        )

    def test_unknown_intent_does_not_route(self):
        gate = ConversationQAOrchestrator._is_appointment_escalation_eligible
        assert not gate(
            SEMANTIC_BOOKING_MESSAGE,
            intent_result=self._intent(IntentType.UNKNOWN),
        )

    def test_missing_intent_result_does_not_route(self):
        gate = ConversationQAOrchestrator._is_appointment_escalation_eligible
        assert not gate(SEMANTIC_BOOKING_MESSAGE)

    def test_deterministic_qualification_unchanged_without_intent(self):
        gate = ConversationQAOrchestrator._is_appointment_escalation_eligible
        assert gate("I want to book a meeting with Nav to discuss AI strategy", intent_result=None)
        assert gate("I want to book a meeting with Nav to discuss AI strategy", intent_result=self._intent(IntentType.UNKNOWN))

    def test_vetoes_take_precedence_over_llm_classification(self):
        gate = ConversationQAOrchestrator._is_appointment_escalation_eligible
        intent = self._intent(IntentType.APPOINTMENT_BOOKING)
        # Static contact-info request
        assert not gate("Can I have his email address", intent_result=intent)
        # Assessment access request
        assert not gate("Where can I take the assessment", intent_result=intent)
        # Objection / declination
        assert not gate(
            "I am not satisfied with your answer and that's not private",
            intent_result=intent,
        )
        # Praise / recast of "what does Nav recommend" with no booking verbs
        assert not gate(
            "what would nav recommend for our ai governance roadmap",
            intent_result=intent,
        )

    def test_disabled_flag_restores_regex_only_routing(self, monkeypatch):
        monkeypatch.setattr(settings, "APPOINTMENT_ROUTING_LLM_FALLBACK", False)
        gate = ConversationQAOrchestrator._is_appointment_escalation_eligible
        assert not gate(
            SEMANTIC_BOOKING_MESSAGE,
            intent_result=self._intent(IntentType.APPOINTMENT_BOOKING),
        )
