"""Comprehensive regression tests for Webinar Accuracy, Temporal Reasoning,
Source Verification, and Markdown Formatting.

Verifies:
1. Event-date handling (June 22, 2026 past on October 16, 2026; future event handling; undated events; absence of fabricated events).
2. Pricing and participation claim grounding (unknown pricing; free/paid evidence; invitation-only non-speculation; participation instructions).
3. Registration and recording URL verification (verified URL; unverified URL; profile URL mislabeled as registration; recording URL association).
4. Repeated-question handling (multi-turn repeated inquiries with distinction of known vs unknown).
5. Trusted-source metadata flow through retrieval, prompt building, and validation.
6. Markdown formatting preservation and security in backend pipeline.
7. End-to-end conversation orchestration for webinar inquiries with retry gating.
"""

import uuid
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.clock import frozen_clock, get_current_datetime
from app.conversation.guest_sessions import GuestSession, GuestSessionService
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.conversation.service import ConversationContextService
from app.conversation.user_memory import UserMemoryService
from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.schemas import IntentAnalysisInput, IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationResult,
    ValidationSeverity,
    ValidationStatus,
    ValidationViolation,
)
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalResult, RetrievedEvidence


# ==============================================================================
# Fixtures & In-Memory Mocks
# ==============================================================================

@pytest.fixture
def mock_db_session():
    session = AsyncMock(spec=AsyncSession)
    query_result = MagicMock()
    query_result.scalars.return_value.all.return_value = [
        "Nav Persona", "Governance Framework", "SMAF Framework", "Company", "Website Export", "Media"
    ]
    query_result.scalars.return_value.first.return_value = None
    session.execute.return_value = query_result
    return session


@pytest.fixture
def grounding_validator():
    return GroundingValidator()


@pytest.fixture
def validation_request_factory():
    def _factory(response_text, evidence=None, current_user_message="Tell me about the webinar"):
        gen_result = ResponseGenerationResult(
            response=response_text,
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        return ValidationRequest(
            generated_response=response_text,
            generation_result=gen_result,
            current_user_message=current_user_message,
            retrieved_evidence=evidence or [],
            intent_result=IntentResult(
                query=current_user_message,
                intent_type=IntentType.INFORMATIONAL,
                confidence=0.95,
                requires_knowledge=True,
                selected_knowledge_bases=["Website Export", "SMAF Framework", "Media"]
            )
        )
    return _factory


class InMemoryConversationService:
    def __init__(self):
        self.conversations = {}
        self.messages = {}

    async def create_conversation(
        self, session_id, user_id=None, contact_id=None, metadata=None, owner_session_hash=None
    ):
        cid = str(uuid.uuid4())
        owner_hash = owner_session_hash or "b" * 64
        self.conversations[cid] = {
            "conversation_id": cid,
            "session_id": session_id,
            "user_id": user_id,
            "contact_id": contact_id,
            "owner_session_hash": owner_hash,
            "metadata": dict(metadata or {}),
        }
        self.messages[cid] = []
        return ConversationContext(
            conversation_id=cid,
            session_id=session_id,
            user_id=user_id,
            contact_id=contact_id,
            owner_session_hash=owner_hash,
            recent_messages=[],
            metadata=dict(metadata or {}),
        )

    async def get_or_create_conversation_context(
        self, session_id, contact_id=None, owner_session_hash=None
    ):
        for cid, conv in self.conversations.items():
            if conv["session_id"] == session_id:
                return await self.get_conversation_context(cid)
        return await self.create_conversation(
            session_id=session_id, contact_id=contact_id, owner_session_hash=owner_session_hash
        )

    async def get_conversation_context(self, conversation_id, **kwargs):
        conv = self.conversations.get(conversation_id)
        if not conv:
            return None
        return ConversationContext(
            conversation_id=conversation_id,
            session_id=conv["session_id"],
            user_id=conv.get("user_id"),
            contact_id=conv.get("contact_id"),
            owner_session_hash=conv.get("owner_session_hash"),
            recent_messages=list(self.messages.get(conversation_id, [])),
            metadata=dict(conv.get("metadata", {})),
        )

    async def append_message(self, conversation_id, role, content, **kwargs):
        msg = Message(
            id=str(uuid.uuid4()),
            role=role if isinstance(role, MessageRole) else MessageRole(role),
            content=content,
            conversation_id=conversation_id,
            created_at=datetime.now(timezone.utc),
        )
        self.messages.setdefault(conversation_id, []).append(msg)
        return msg

    async def update_conversation_metadata(self, conversation_id, metadata, **kwargs):
        if conversation_id in self.conversations:
            self.conversations[conversation_id]["metadata"].update(metadata)


class InMemoryGuestSessionService:
    def __init__(self):
        self.sessions = {}

    async def resolve(self, session_id=None, **kwargs):
        sid = session_id or str(uuid.uuid4())
        thash = self.sessions.setdefault(sid, "b" * 64)
        return GuestSession(session_id=sid, token_hash=thash, was_reissued=False)


class InMemoryUserMemoryService:
    async def remember_from_message(self, token_hash, message, user_id=None):
        return {}

    async def remember_facts(self, token_hash, facts, user_id=None):
        return facts


@pytest.fixture
def in_memory_store():
    return {
        "conv_svc": InMemoryConversationService(),
        "guest_svc": InMemoryGuestSessionService(),
        "mem_svc": InMemoryUserMemoryService(),
    }


# ==============================================================================
# Phase 2A: Event-Date Handling & Temporal Reasoning Tests
# ==============================================================================

class TestEventDateTemporalGrounding:
    """Verifies temporal reasoning and event date handling with frozen clock."""

    FROZEN_TIME = datetime(2026, 10, 16, 12, 0, tzinfo=timezone.utc)

    def test_past_event_flagged_when_presented_as_upcoming(self, grounding_validator, validation_request_factory):
        """June 22, 2026 must NOT be presented as upcoming when system clock is October 16, 2026."""
        with frozen_clock(self.FROZEN_TIME):
            evidence = [
                RetrievedEvidence(
                    chunk_id="chunk-webinar-1",
                    document_id="doc-webinar",
                    document_name="Webinar Overview",
                    content="Nav hosted a masterclass on June 22, 2026 with Scott Brinker and Antonio Nieto-Rodriguez.",
                    source_type="FACTUAL",
                    scope_type="shared",
                    token_count=50,
                    similarity_score=0.95,
                    metadata={
                        "event_date": "2026-06-22",
                        "event_title": "AI Strategy & MarTech Webinar",
                        "event_status": "past"
                    }
                )
            ]
            response = "Our next upcoming webinar will be on June 22, 2026 featuring Scott Brinker and Nav."
            request = validation_request_factory(response, evidence)
            result = grounding_validator.validate(request)

            assert result.status == ValidationStatus.FAIL
            violation_codes = [v.code for v in result.violations]
            assert "OUTDATED_EVENT_AS_UPCOMING" in violation_codes

    def test_past_event_passes_when_accurately_described_as_past(self, grounding_validator, validation_request_factory):
        """June 22, 2026 passes when accurately described as a past/completed session."""
        with frozen_clock(self.FROZEN_TIME):
            evidence = [
                RetrievedEvidence(
                    chunk_id="chunk-webinar-1",
                    document_id="doc-webinar",
                    document_name="Webinar Overview",
                    content="Nav hosted a masterclass on June 22, 2026 with Scott Brinker and Antonio Nieto-Rodriguez.",
                    source_type="FACTUAL",
                    scope_type="shared",
                    token_count=50,
                    similarity_score=0.95,
                    metadata={
                        "event_date": "2026-06-22",
                        "event_title": "AI Strategy & MarTech Webinar"
                    }
                )
            ]
            response = (
                "The previous webinar took place on June 22, 2026, featuring Scott Brinker and Nav. "
                "Current records do not establish a scheduled date for the next upcoming session."
            )
            request = validation_request_factory(response, evidence)
            result = grounding_validator.validate(request)

            assert result.status == ValidationStatus.PASS
            assert len(result.violations) == 0

    def test_future_event_supported_by_evidence_passes(self, grounding_validator, validation_request_factory):
        """A genuinely future event supported by evidence can be presented as upcoming."""
        with frozen_clock(self.FROZEN_TIME):
            evidence = [
                RetrievedEvidence(
                    chunk_id="chunk-webinar-future",
                    document_id="doc-future",
                    document_name="Future Events",
                    content="The next executive roundtable is scheduled for December 15, 2026.",
                    source_type="FACTUAL",
                    scope_type="shared",
                    token_count=50,
                    similarity_score=0.95,
                    metadata={
                        "event_date": "2026-12-15",
                        "event_title": "Executive AI Roundtable",
                        "event_status": "upcoming"
                    }
                )
            ]
            response = "The next upcoming executive roundtable is scheduled for December 15, 2026."
            request = validation_request_factory(response, evidence)
            result = grounding_validator.validate(request)

            assert result.status == ValidationStatus.PASS
            assert len(result.violations) == 0

    def test_fabricated_future_date_flagged(self, grounding_validator, validation_request_factory):
        """Fabricating a future event date without evidence fails grounding validation."""
        with frozen_clock(self.FROZEN_TIME):
            evidence = [
                RetrievedEvidence(
                    chunk_id="chunk-webinar-past",
                    document_id="doc-webinar",
                    document_name="Webinar",
                    content="Past webinar held on June 22, 2026.",
                    source_type="FACTUAL",
                    scope_type="shared",
                    token_count=30,
                    similarity_score=0.9,
                    metadata={"event_date": "2026-06-22"}
                )
            ]
            response = "The next upcoming webinar is scheduled for November 25, 2026."
            request = validation_request_factory(response, evidence)
            result = grounding_validator.validate(request)

            assert result.status == ValidationStatus.FAIL
            violation_codes = [v.code for v in result.violations]
            assert "UNSUPPORTED_DATE_CLAIM" in violation_codes

    def test_undated_event_not_treated_as_upcoming(self, grounding_validator, validation_request_factory):
        """An undated event is not automatically described as upcoming."""
        with frozen_clock(self.FROZEN_TIME):
            evidence = [
                RetrievedEvidence(
                    chunk_id="chunk-webinar-undated",
                    document_id="doc-undated",
                    document_name="Webinar Series",
                    content="Nav coordinates periodic executive roundtables on AI orchestration.",
                    source_type="FACTUAL",
                    scope_type="shared",
                    token_count=30,
                    similarity_score=0.85
                )
            ]
            response = (
                "Nav hosts periodic executive roundtables on AI orchestration. "
                "However, our current records do not establish the next scheduled event date."
            )
            request = validation_request_factory(response, evidence)
            result = grounding_validator.validate(request)

            assert result.status == ValidationStatus.PASS

    def test_missing_or_malformed_event_dates_handled_safely(self, grounding_validator, validation_request_factory):
        """Malformed date strings do not crash validation or cause false passes for fabricated upcoming dates."""
        with frozen_clock(self.FROZEN_TIME):
            evidence = [
                RetrievedEvidence(
                    chunk_id="chunk-malformed",
                    document_id="doc-malformed",
                    document_name="Webinar Notes",
                    content="Session happened in Summer 2026.",
                    source_type="FACTUAL",
                    scope_type="shared",
                    token_count=30,
                    similarity_score=0.8,
                    metadata={"event_date": "Summer 2026 (approx)"}
                )
            ]
            response = "A session was organized around Summer 2026, but no future dates are established."
            request = validation_request_factory(response, evidence)
            result = grounding_validator.validate(request)

            assert result.status == ValidationStatus.PASS

    def test_publication_date_distinguished_from_event_date(self, grounding_validator, validation_request_factory):
        """A source published on October 1, 2026 about a June 22, 2026 event distinguishes pub date from event date."""
        with frozen_clock(self.FROZEN_TIME):
            evidence = [
                RetrievedEvidence(
                    chunk_id="chunk-pub-date",
                    document_id="doc-pub",
                    document_name="Article",
                    content="Published October 1, 2026: Nav reflected on the masterclass held on June 22, 2026.",
                    source_type="FACTUAL",
                    scope_type="shared",
                    token_count=40,
                    similarity_score=0.9,
                    metadata={
                        "event_date": "2026-06-22",
                        "publication_date": "2026-10-01"
                    }
                )
            ]
            response = "The upcoming masterclass is on June 22, 2026, as recently announced on October 1, 2026."
            request = validation_request_factory(response, evidence)
            result = grounding_validator.validate(request)

            assert result.status == ValidationStatus.FAIL
            violation_codes = [v.code for v in result.violations]
            assert "OUTDATED_EVENT_AS_UPCOMING" in violation_codes


# ==============================================================================
# Phase 2B: Pricing and Participation Claims Tests
# ==============================================================================

class TestWebinarPricingAndParticipation:
    """Verifies that pricing and participation claims are strictly grounded."""

    def test_unknown_price_fabrication_flagged(self, grounding_validator, validation_request_factory):
        """Claiming a specific ticket price when pricing is unknown must fail."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_name="Webinar",
                content="Webinar with Antonio Nieto-Rodriguez and Scott Brinker.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=30,
                similarity_score=0.9
            )
        ]
        response = "Tickets for the webinar cost $299 per attendee."
        request = validation_request_factory(response, evidence, current_user_message="How much does it cost?")
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.FAIL
        violation_codes = [v.code for v in result.violations]
        assert "UNSUPPORTED_EVENT_PRICING_CLAIM" in violation_codes

    def test_inferred_paid_from_invitation_curation_flagged(self, grounding_validator, validation_request_factory):
        """Inferring an event is paid because it is curated/invitation-only must fail."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_name="Webinar",
                content="This is a curated, invitation-only executive session on AI governance.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=30,
                similarity_score=0.9,
                metadata={"pricing_status": "unconfirmed"}
            )
        ]
        response = "Because this is an invitation-only curated session for executives, it is a paid event."
        request = validation_request_factory(response, evidence, current_user_message="Is it paid?")
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.FAIL
        violation_codes = [v.code for v in result.violations]
        assert "UNSUPPORTED_EVENT_PRICING_CLAIM" in violation_codes

    def test_unknown_pricing_abstention_passes(self, grounding_validator, validation_request_factory):
        """Stating that pricing is not confirmed in available records passes."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_name="Webinar",
                content="Curated session on AI governance.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=20,
                similarity_score=0.9
            )
        ]
        response = (
            "Pricing details for this session are not confirmed in our available records. "
            "We do not have verified information indicating whether admission is free or requires a fee."
        )
        request = validation_request_factory(response, evidence, current_user_message="Is this webinar paid?")
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.PASS
        assert len(result.violations) == 0

    def test_explicitly_supported_free_event_passes(self, grounding_validator, validation_request_factory):
        """Stating an event is free passes when supported by explicit evidence."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_name="Webinar",
                content="This public webinar is free to attend with prior registration.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=30,
                similarity_score=0.95,
                metadata={"pricing_status": "free"}
            )
        ]
        response = "This webinar is free to attend with prior registration."
        request = validation_request_factory(response, evidence, current_user_message="Is it free?")
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.PASS

    def test_explicitly_supported_paid_event_passes(self, grounding_validator, validation_request_factory):
        """Stating an event has a registration fee passes when supported by explicit evidence."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_name="Masterclass",
                content="Admission for the 3-day masterclass is $495 per participant.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=30,
                similarity_score=0.95,
                metadata={"pricing_status": "paid"}
            )
        ]
        response = "Admission for the masterclass is $495 per participant."
        request = validation_request_factory(response, evidence, current_user_message="How much does it cost?")
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.PASS

    def test_missing_guest_instructions_acknowledged_safely(self, grounding_validator, validation_request_factory):
        """Absent guest-joining instructions are acknowledged rather than fabricated."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_name="Webinar",
                content="Webinar featuring guest speakers.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=20,
                similarity_score=0.9
            )
        ]
        response = "Guest selection criteria and joining instructions have not been confirmed in our current records."
        request = validation_request_factory(response, evidence, current_user_message="How do I join as a guest?")
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.PASS

    def test_guest_inquiry_recommends_dm_nav_on_linkedin(self, grounding_validator, validation_request_factory):
        """Guest inquiry recommends messaging Nav directly on LinkedIn with verified link."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-webinar",
                document_id="doc-webinar",
                document_name="Webinar",
                content="Webinar overview with guest experts.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=30,
                similarity_score=0.9
            )
        ]
        response = (
            "Specific guest-selection criteria and speaker invitation processes are not confirmed in our current records. "
            "If you would like to express interest in joining as a guest or participating in future webinars, "
            "you can message Nav directly on LinkedIn: [Nav Thethi on LinkedIn](https://www.linkedin.com/in/navthethi/)."
        )
        request = validation_request_factory(response, evidence, current_user_message="How can I come as a guest in the webinar?")
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.PASS
        assert len(result.violations) == 0

    def test_future_marker_on_thread_flagged_as_violation(self, grounding_validator, validation_request_factory):
        """Instructing user to leave a 'FUTURE' marker or comment on a thread must fail validation."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-webinar",
                document_id="doc-webinar",
                document_name="Webinar",
                content="Webinar on June 22, 2026. Leave a 'FUTURE' marker on this thread.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=30,
                similarity_score=0.9
            )
        ]
        bad_response = (
            "To express interest in joining as a guest, you leave a 'FUTURE' marker on the relevant LinkedIn thread, "
            "and Nav follows up with an early-access briefing in your inbox."
        )
        request = validation_request_factory(bad_response, evidence, current_user_message="How can I come as a guest in the webinar?")
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.FAIL
        violation_codes = [v.code for v in result.violations]
        assert "DISALLOWED_THREAD_MARKER_INSTRUCTION" in violation_codes


# ==============================================================================
# Phase 2C: URL Verification Tests
# ==============================================================================

class TestWebinarUrlVerification:
    """Verifies that registration and recording URLs are strictly verified."""

    def test_verified_registration_url_passes(self, grounding_validator, validation_request_factory):
        """Direct registration URL supported by evidence passes."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-url-1",
                document_id="doc-url",
                document_name="Webinar Source",
                content="Registration page: https://tnt4.com/webinars/ai-strategy",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=30,
                similarity_score=0.95,
                metadata={"registration_url": "https://tnt4.com/webinars/ai-strategy"}
            )
        ]
        response = "You can register for the session at https://tnt4.com/webinars/ai-strategy."
        request = validation_request_factory(response, evidence)
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.PASS

    def test_unverified_registration_url_flagged(self, grounding_validator, validation_request_factory):
        """Fabricated registration URL fails validation."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-url-1",
                document_id="doc-url",
                document_name="Webinar Source",
                content="Webinar details without external links.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=20,
                similarity_score=0.9
            )
        ]
        response = "You can sign up directly at https://tnt4.com/register-now-fake-link."
        request = validation_request_factory(response, evidence)
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.FAIL
        violation_codes = [v.code for v in result.violations]
        assert "UNVERIFIED_REGISTRATION_URL" in violation_codes

    def test_profile_url_mislabeled_as_registration_flagged(self, grounding_validator, validation_request_factory):
        """Presenting a generic LinkedIn profile page as a direct registration link must fail."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-url-profile",
                document_id="doc-profile",
                document_name="Nav Profile",
                content="Nav LinkedIn: https://www.linkedin.com/in/nav-tnt4",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=30,
                similarity_score=0.9,
                metadata={"source_url": "https://www.linkedin.com/in/nav-tnt4"}
            )
        ]
        response = "You can register for the webinar at https://www.linkedin.com/in/nav-tnt4."
        request = validation_request_factory(response, evidence)
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.FAIL
        violation_codes = [v.code for v in result.violations]
        assert "UNVERIFIED_REGISTRATION_URL" in violation_codes

    def test_unverified_recording_url_flagged(self, grounding_validator, validation_request_factory):
        """Claiming a video link is a recording of the webinar without evidence fails."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-rec-1",
                document_id="doc-rec",
                document_name="General Video",
                content="TNT4 general company overview video.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=20,
                similarity_score=0.85
            )
        ]
        response = "You can watch the recording of the webinar at https://www.youtube.com/watch?v=unrelated123."
        request = validation_request_factory(response, evidence)
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.FAIL
        violation_codes = [v.code for v in result.violations]
        assert "UNVERIFIED_RECORDING_URL" in violation_codes

    def test_missing_url_clean_abstention_passes(self, grounding_validator, validation_request_factory):
        """Stating that no confirmed direct registration URL is available passes."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-no-url",
                document_id="doc-no-url",
                document_name="Webinar Info",
                content="Webinar information without links.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=20,
                similarity_score=0.85
            )
        ]
        response = (
            "No confirmed direct registration link is available in our current records. "
            "Please check the official TNT4 website or contact the team directly."
        )
        request = validation_request_factory(response, evidence)
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.PASS

    def test_deceptive_direct_link_masked_title_flagged(self, grounding_validator, validation_request_factory):
        """Channel URL masked as the specific webinar title fails validation."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-ch-1",
                document_id="doc-ch-1",
                document_name="Webinar Info",
                content="Webinar details.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=20,
                similarity_score=0.85
            )
        ]
        bad_response = "You can watch the session here: [The State of Strategic Maturity Audit Webinar](https://www.youtube.com/@MaturityCode/)."
        request = validation_request_factory(bad_response, evidence)
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.FAIL
        violation_codes = [v.code for v in result.violations]
        assert "DECEPTIVE_DIRECT_LINK_LABEL" in violation_codes

    def test_deceptive_direct_link_homepage_flagged(self, grounding_validator, validation_request_factory):
        """Root homepage labeled as direct link to an article fails validation."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-hp-1",
                document_id="doc-hp-1",
                document_name="Article Info",
                content="Article details.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=20,
                similarity_score=0.85
            )
        ]
        bad_response = "Here is the direct link to the article: [navthethi.com](https://www.navthethi.com/)."
        request = validation_request_factory(bad_response, evidence)
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.FAIL
        violation_codes = [v.code for v in result.violations]
        assert "DECEPTIVE_DIRECT_LINK_LABEL" in violation_codes

    def test_official_channel_link_with_proper_anchor_passes(self, grounding_validator, validation_request_factory):
        """Properly labeled official YouTube channel link passes validation."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-ch-ok",
                document_id="doc-ch-ok",
                document_name="Webinar Info",
                content="Webinar details.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=20,
                similarity_score=0.85
            )
        ]
        good_response = "The full session recording is hosted on the official Maturity Code YouTube channel: [Maturity Code on YouTube](https://www.youtube.com/@MaturityCode/)."
        request = validation_request_factory(good_response, evidence)
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.PASS
        assert len(result.violations) == 0


# ==============================================================================
# Phase 2D: Repeated Question Handling & Context
# ==============================================================================

class TestRepeatedQuestionHandling:
    """Verifies that repeated questions are detected and handled with context."""

    def test_prompt_builder_detects_repeated_query_and_injects_clock(self):
        """ResponsePromptBuilder detects repeated question and injects clock and repeated-inquiry guidelines."""
        builder = ResponsePromptBuilder(ivan_prompt="Canonical Ivan Prompt")
        context = ConversationContext(
            conversation_id="conv-1",
            session_id="test-session",
            recent_messages=[
                Message(id="1", conversation_id="conv-1", role=MessageRole.USER, content="When is the next webinar?", created_at=datetime.now(timezone.utc)),
                Message(id="2", conversation_id="conv-1", role=MessageRole.ASSISTANT, content="The previous webinar was on June 22, 2026. The next date is not confirmed.", created_at=datetime.now(timezone.utc)),
            ]
        )
        request = ResponseGenerationRequest(
            current_user_message="Tell me again about the webinar, is it paid?",
            conversation_context=context
        )
        messages = builder.build(request)
        user_content = messages[-1].content

        # Must contain system clock
        assert "TEMPORAL CONTEXT (CURRENT SYSTEM CLOCK)" in user_content
        # Must contain repeated inquiry alert
        assert "Repeated Inquiry Detected: True" in user_content
        assert "explicitly correct it" in user_content.lower()

    def test_prompt_builder_formats_event_metadata(self):
        """ResponsePromptBuilder correctly serializes structured event metadata for the LLM."""
        builder = ResponsePromptBuilder(ivan_prompt="Canonical Ivan Prompt")
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-ev-meta",
                document_id="doc-ev-meta",
                document_name="Event Details",
                content="Executive AI workshop.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=30,
                similarity_score=0.95,
                metadata={
                    "event_date": "2026-06-22",
                    "event_title": "AI Executive Masterclass",
                    "event_status": "past",
                    "pricing_status": "unconfirmed",
                    "registration_url": "https://tnt4.com/events/past"
                }
            )
        ]
        request = ResponseGenerationRequest(
            current_user_message="When is the workshop?",
            retrieved_evidence=evidence
        )
        messages = builder.build(request)
        user_content = messages[1].content

        assert "Event Date: 2026-06-22" in user_content
        assert "Event Title: AI Executive Masterclass" in user_content
        assert "Event Status: past" in user_content
        assert "Pricing: unconfirmed" in user_content
        assert "Registration URL: https://tnt4.com/events/past" in user_content


# ==============================================================================
# Phase 2E & Retrieval: Retrieval & Intent Routing
# ==============================================================================

class TestWebinarRetrievalAndIntent:
    """Verifies retrieval and intent routing for webinars and follow-ups."""

    @pytest.mark.asyncio
    async def test_retriever_lookup_webinar_returns_authoritative_chunk(self, mock_db_session):
        """Retriever returns authoritative webinar chunk with metadata on webinar queries."""
        embedding_service = AsyncMock()
        embedding_service.embed_text.return_value = [0.0] * 1536

        chunk_mock = MagicMock()
        chunk_mock.id = uuid.uuid4()
        chunk_mock.document_id = uuid.uuid4()
        chunk_mock.document = MagicMock()
        chunk_mock.document.name = "Webinar Overview"
        chunk_mock.content = "Nav hosted a webinar on June 22, 2026 with Scott Brinker and Antonio Nieto-Rodriguez."
        chunk_mock.heading_path = None
        chunk_mock.section = None
        chunk_mock.subsection = None
        chunk_mock.source_type = "FACTUAL"
        chunk_mock.scope_type = "shared"
        chunk_mock.persona_id = "nav"
        chunk_mock.token_count = 50
        chunk_mock.chunk_metadata = {}

        scalars_mock = MagicMock()
        scalars_mock.all.return_value = []
        exec_mock = MagicMock()
        exec_mock.scalars.return_value = scalars_mock
        exec_mock.scalar_one_or_none.return_value = chunk_mock
        mock_db_session.execute = AsyncMock(return_value=exec_mock)

        retriever = Retriever(session=mock_db_session, embedding_service=embedding_service)
        query = RetrievalQuery(
            query_text="When is the next webinar with Scott Brinker and Antonio?",
            knowledge_base_filters=["Website Export", "Media"]
        )
        result = await retriever.retrieve(query)

        assert len(result.evidence) > 0
        webinar_chunk = result.evidence[0]
        assert "June 22, 2026" in webinar_chunk.content
        assert webinar_chunk.metadata.get("event_date") == "2026-06-22"
        assert webinar_chunk.metadata.get("pricing_status") == "unconfirmed"
        assert webinar_chunk.metadata.get("event_status") == "past"

    @pytest.mark.asyncio
    async def test_intent_analyzer_webinar_classification(self):
        """Intent analyzer classifies webinar queries as knowledge inquiry with appropriate categories."""
        analyzer = IntentAnalyzer(llm_gateway=AsyncMock())
        user_input = IntentAnalysisInput(
            current_message="When is the next webinar?"
        )
        result = await analyzer.analyze(user_input)

        assert result.requires_knowledge is True
        assert any(cat in result.selected_knowledge_bases for cat in ["Website Export", "Media", "SMAF Framework"])

    @pytest.mark.asyncio
    async def test_intent_analyzer_repeated_pricing_followup(self):
        """Follow-up 'Is it paid?' after webinar inquiry maintains conversation context and knowledge requirement."""
        analyzer = IntentAnalyzer(llm_gateway=AsyncMock())
        user_input = IntentAnalysisInput(
            current_message="Is it paid?",
            recent_context=[
                {"role": "user", "content": "When is the next webinar?"},
                {"role": "assistant", "content": "The last webinar took place on June 22, 2026."}
            ]
        )
        result = await analyzer.analyze(user_input)

        assert result.requires_knowledge is True
        assert result.requires_conversation_context is True


# ==============================================================================
# Phase 3: Markdown Formatting & Pipeline Tests
# ==============================================================================

class TestMarkdownFormattingPipeline:
    """Verifies Markdown formatting, bold syntax adherence, and sanitization in backend."""

    def test_markdown_prompt_mandates_bold_syntax(self):
        """Prompt file contains explicit rules mandating **word** for emphasis."""
        with open("prompt/ivan_response_generation.txt", "r", encoding="utf-8") as f:
            prompt_content = f.read()

        assert "MARKDOWN FORMATTING AND TYPOGRAPHY POLICY" in prompt_content
        assert "**word**" in prompt_content
        assert "**within**" in prompt_content
        assert "Single asterisks must only be used if genuine italicization is explicitly required" in prompt_content

    def test_backend_preserves_bold_markdown_syntax(self, grounding_validator, validation_request_factory):
        """Grounding validator and backend pipeline preserve **within** without stripping or error."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-smaf",
                document_id="doc-smaf",
                document_name="SMAF Overview",
                content="AI coordination operates within governance pillars.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=30,
                similarity_score=0.9
            )
        ]
        response = (
            "AI coordination is a dimension **within** those pillars—particularly around "
            "whether teams move from ad-hoc prompting to orchestrated, governed AI workflows."
        )
        request = validation_request_factory(response, evidence)
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.PASS
        # Assert the formatted bold syntax remains intact in the payload
        assert "**within**" in request.generated_response

    def test_markdown_preserves_arithmetic_asterisks(self, grounding_validator, validation_request_factory):
        """Math expressions with asterisks such as '2 * 3 = 6' pass cleanly."""
        evidence = [
            RetrievedEvidence(
                chunk_id="chunk-math",
                document_id="doc-math",
                document_name="Math Note",
                content="Calculation example: 2 * 3 = 6.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=20,
                similarity_score=0.9
            )
        ]
        response = "The formula multiplies factors: 2 * 3 = 6."
        request = validation_request_factory(response, evidence)
        result = grounding_validator.validate(request)

        assert result.status == ValidationStatus.PASS


# ==============================================================================
# Phase 4: Multi-Turn Orchestrator Integration Regression
# ==============================================================================

class TestOrchestratorWebinarIntegration:
    """Verifies end-to-end orchestration retry gating on webinar violations."""

    FROZEN_TIME = datetime(2026, 10, 16, 12, 0, tzinfo=timezone.utc)

    @pytest.mark.asyncio
    async def test_orchestrator_retries_on_outdated_event_as_upcoming(self, in_memory_store):
        """ConversationQAOrchestrator gates retry when LLM generates OUTDATED_EVENT_AS_UPCOMING."""
        from app.db.models import ConversationModel

        session = AsyncMock(spec=AsyncSession)
        res = MagicMock()
        res.scalars.return_value.first.return_value = None
        res.scalars.return_value.all.return_value = [
            "Nav Persona", "Governance Framework", "SMAF Framework", "Company", "Website Export", "Media"
        ]
        conv_mock = MagicMock(spec=ConversationModel)
        conv_mock.id = uuid.uuid4()
        conv_mock.session_id = str(uuid.uuid4())
        conv_mock.conv_metadata = {}
        res.scalar_one_or_none.return_value = conv_mock
        session.execute.return_value = res
        session.commit = AsyncMock()
        session.rollback = AsyncMock()

        orchestrator = ConversationQAOrchestrator(
            session=session,
            conversation_service=in_memory_store["conv_svc"],
            guest_session_service=in_memory_store["guest_svc"],
            user_memory_service=in_memory_store["mem_svc"],
        )

        webinar_evidence = [
            RetrievedEvidence(
                chunk_id="chunk-webinar",
                document_id="doc-webinar",
                document_name="Webinar",
                content="Webinar held on June 22, 2026 with Scott Brinker.",
                source_type="FACTUAL",
                scope_type="shared",
                token_count=30,
                similarity_score=0.95,
                metadata={
                    "event_date": "2026-06-22",
                    "event_title": "AI Strategy Webinar",
                    "event_status": "past"
                }
            )
        ]
        orchestrator._retrieve = AsyncMock(return_value=RetrievalResult(
            query="When is the next webinar?",
            evidence=webinar_evidence,
            total_found=1
        ))

        guest = await in_memory_store["guest_svc"].resolve(None)
        ctx = await in_memory_store["conv_svc"].create_conversation(
            session_id=guest.session_id,
            owner_session_hash=guest.token_hash
        )

        bad_gen = ResponseGenerationResult(
            response="Our next upcoming webinar is on June 22, 2026 with Scott Brinker.",
            model="test-offline-model",
            finish_reason="stop"
        )
        good_gen = ResponseGenerationResult(
            response="The previous webinar took place on June 22, 2026. Current records do not establish the next scheduled event.",
            model="test-offline-model",
            finish_reason="stop"
        )

        fail_val = ValidationResult(
            status=ValidationStatus.FAIL,
            violations=[
                ValidationViolation(
                    validator="grounding_validator",
                    code="OUTDATED_EVENT_AS_UPCOMING",
                    message="Event date 2026-06-22 is in the past relative to current date 2026-10-16",
                    severity=ValidationSeverity.ERROR
                )
            ],
            warnings=[]
        )
        pass_val = ValidationResult(
            status=ValidationStatus.PASS,
            violations=[],
            warnings=[]
        )

        with frozen_clock(self.FROZEN_TIME):
            with patch.object(orchestrator, "_generate_response") as mock_gen, \
                 patch.object(orchestrator, "_validate_response") as mock_val:
                mock_gen.side_effect = [bad_gen, good_gen]
                mock_val.side_effect = [fail_val, pass_val]

                request = QARequest(
                    question="When is the next webinar?",
                    conversation_id=ctx.conversation_id,
                    session_id=guest.session_id,
                )
                response = await orchestrator.answer(request)

        # Retry was gated and succeeded
        assert mock_gen.call_count == 2
        assert mock_val.call_count == 2
        assert response.status == QAStatus.SUCCESS
        assert "June 22, 2026" in response.answer
        assert "do not establish the next scheduled event" in response.answer
