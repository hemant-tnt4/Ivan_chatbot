"""Hybrid meeting-topic extraction: deterministic rules first, LLM proposal only
when the rules fail, and proposals re-validated deterministically before use."""

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.booking.service import AppointmentBookingService
from app.booking.topic_normalizer import LLMTopicNormalizer
from app.conversation.guest_sessions import hash_session_token
from app.core.config import settings
from app.db.models import AppointmentModel, ConversationModel, EmailOTPVerificationModel

# Free-form message the deterministic extractor cannot parse (single sentence,
# over the 100-character intro guard, no extraction trigger words).
HARD_MESSAGE = (
    "our customers wait three days for answers because the support team handles "
    "every email manually and nobody uses automation yet"
)


def _fake_normalizer(topic):
    return SimpleNamespace(extract_topic=AsyncMock(return_value=topic))


@pytest.fixture
def service(topic_normalizer=None):
    return AppointmentBookingService(AsyncMock(), topic_normalizer=topic_normalizer)


class TestLLMTopicFallbackPolicy:
    @pytest.mark.asyncio
    async def test_regex_clean_result_short_circuits_llm(self):
        topic = AsyncMock()
        service = AppointmentBookingService(AsyncMock(), topic_normalizer=topic)
        result = await service._extract_issue_with_llm_fallback(
            "I want to discuss AI strategy with Nav"
        )
        assert result == "AI strategy"
        topic.extract_topic.assert_not_called()

    @pytest.mark.asyncio
    async def test_regex_failure_uses_validated_llm_proposal(self):
        service = AppointmentBookingService(
            AsyncMock(),
            topic_normalizer=_fake_normalizer("manual customer email replies"),
        )
        result = await service._extract_issue_with_llm_fallback(HARD_MESSAGE)
        assert result == "manual customer email replies"

    @pytest.mark.asyncio
    async def test_unsafe_llm_proposal_is_rejected(self):
        service = AppointmentBookingService(
            AsyncMock(),
            topic_normalizer=_fake_normalizer("book a meeting with Nav right now"),
        )
        assert await service._extract_issue_with_llm_fallback(HARD_MESSAGE) is None

    @pytest.mark.asyncio
    async def test_clause_like_llm_proposal_is_rejected(self):
        service = AppointmentBookingService(
            AsyncMock(),
            topic_normalizer=_fake_normalizer("I want to talk to Nav and get his help"),
        )
        assert await service._extract_issue_with_llm_fallback(HARD_MESSAGE) is None

    @pytest.mark.asyncio
    async def test_llm_none_yields_none(self):
        service = AppointmentBookingService(
            AsyncMock(), topic_normalizer=_fake_normalizer(None)
        )
        assert await service._extract_issue_with_llm_fallback(HARD_MESSAGE) is None

    @pytest.mark.asyncio
    async def test_llm_failure_degrades_to_none(self):
        failing = SimpleNamespace(extract_topic=AsyncMock(side_effect=RuntimeError("boom")))
        service = AppointmentBookingService(AsyncMock(), topic_normalizer=failing)
        assert await service._extract_issue_with_llm_fallback(HARD_MESSAGE) is None

    @pytest.mark.asyncio
    async def test_disabled_flag_never_calls_llm(self, monkeypatch):
        topic = AsyncMock()
        service = AppointmentBookingService(AsyncMock(), topic_normalizer=topic)
        monkeypatch.setattr(settings, "APPOINTMENT_TOPIC_LLM_FALLBACK", False)
        assert await service._extract_issue_with_llm_fallback(HARD_MESSAGE) is None
        topic.extract_topic.assert_not_called()

    @pytest.mark.asyncio
    async def test_ineligible_messages_never_call_llm(self):
        topic = AsyncMock()
        service = AppointmentBookingService(AsyncMock(), topic_normalizer=topic)
        # Cost-gated: the LLM must never be reached for these.
        for message in (
            "okay",
            "hemant@example.com and thanks",
            "can you share nav's linkedin profile please",
        ):
            assert await service._extract_issue_with_llm_fallback(message) is None, message
        # Greeting/chit-chat is rejected and never reaches the LLM.
        assert await service._extract_issue_with_llm_fallback("Hi how are you") is None
        topic.extract_topic.assert_not_called()


class TestLLMTopicNormalizer:
    @staticmethod
    def _gateway(content):
        return SimpleNamespace(generate=AsyncMock(return_value=SimpleNamespace(content=content)))

    @pytest.mark.asyncio
    async def test_plain_json_topic(self):
        normalizer = LLMTopicNormalizer(llm_gateway=self._gateway('{"topic": "manual customer email replies"}'))
        assert await normalizer.extract_topic(HARD_MESSAGE) == "manual customer email replies"

    @pytest.mark.asyncio
    async def test_fenced_json_topic(self):
        normalizer = LLMTopicNormalizer(
            llm_gateway=self._gateway('```json\n{"topic": "manual customer email replies"}\n```')
        )
        assert await normalizer.extract_topic(HARD_MESSAGE) == "manual customer email replies"

    @pytest.mark.asyncio
    async def test_null_topic(self):
        normalizer = LLMTopicNormalizer(llm_gateway=self._gateway('{"topic": null}'))
        assert await normalizer.extract_topic(HARD_MESSAGE) is None

    @pytest.mark.asyncio
    async def test_garbage_content_yields_none(self):
        normalizer = LLMTopicNormalizer(llm_gateway=self._gateway("Sure! Here is the topic: manual replies"))
        assert await normalizer.extract_topic(HARD_MESSAGE) is None

    @pytest.mark.asyncio
    async def test_oversized_topic_yields_none(self):
        normalizer = LLMTopicNormalizer(llm_gateway=self._gateway('{"topic": "' + "word " * 40 + '"}'))
        assert await normalizer.extract_topic(HARD_MESSAGE) is None

    @pytest.mark.asyncio
    async def test_gateway_error_yields_none(self):
        gateway = SimpleNamespace(generate=AsyncMock(side_effect=RuntimeError("unavailable")))
        normalizer = LLMTopicNormalizer(llm_gateway=gateway)
        assert await normalizer.extract_topic(HARD_MESSAGE) is None


# ---------------------------------------------------------------------------
# Integration: handle_chat_turn persists the fallback topic into booking.issue
# ---------------------------------------------------------------------------

def _empty_booking_session(booking, session_id="topic-fallback-test"):
    session = AsyncMock()
    verification = EmailOTPVerificationModel(
        id=uuid.uuid4(),
        booking_id=booking.id,
        session_hash=hash_session_token(session_id),
        email=(booking.email or "").lower(),
        expires_at=datetime.now(timezone.utc) + timedelta(days=1),
        verified_at=None,
    )

    def execute(statement, *_args, **_kwargs):
        entity = statement.column_descriptions[0].get("entity")
        result = MagicMock()
        if entity is AppointmentModel:
            result.scalar_one_or_none.return_value = booking
            result.scalars.return_value.first.return_value = booking
            result.scalars.return_value.all.return_value = [booking]
        elif entity is EmailOTPVerificationModel:
            result.scalar_one_or_none.return_value = None
        else:
            result.scalar_one_or_none.return_value = None
            result.scalars.return_value.first.return_value = None
            result.scalars.return_value.all.return_value = []
        return result

    def get(model, _key):
        if model is ConversationModel:
            return SimpleNamespace(
                id=booking.conversation_id,
                owner_session_hash=hash_session_token(session_id),
                current_topic="",
                conv_metadata={},
            )
        return None

    session.execute.side_effect = execute
    session.get.side_effect = get
    session.add = MagicMock()
    return session


@pytest.mark.asyncio
async def test_handle_chat_turn_persists_llm_fallback_topic():
    booking = AppointmentModel(
        id=uuid.uuid4(),
        conversation_id=uuid.uuid4(),
        status="pending",
        state="BOOKING_REQUESTED",
    )
    session = _empty_booking_session(booking)
    service = AppointmentBookingService(
        session,
        topic_normalizer=_fake_normalizer("manual customer email replies"),
    )

    reply, metadata = await service.handle_chat_turn(
        booking.conversation_id,
        None,
        HARD_MESSAGE,
    )

    assert booking.issue == "manual customer email replies"
    assert metadata["state"] == "collecting_details"
    assert metadata["missing_fields"] == ["name", "email", "company_name", "phone"]
    assert "name" in reply.lower()
    service.topic_normalizer.extract_topic.assert_awaited_once()


@pytest.mark.asyncio
async def test_handle_chat_turn_respects_external_llm_issue_resolution():
    conv_id = uuid.uuid4()
    session = AsyncMock()
    created_bookings = []

    conversation = ConversationModel(
        id=conv_id,
        session_id="test-session",
        owner_session_hash=hash_session_token("test-session"),
        current_topic="stale topic from database",
        conv_metadata={},
    )

    def fake_add(model):
        if isinstance(model, AppointmentModel):
            created_bookings.append(model)

    session.add = MagicMock(side_effect=fake_add)

    def execute(statement, *_args, **_kwargs):
        entity = statement.column_descriptions[0].get("entity") if statement.column_descriptions else None
        result = MagicMock()
        if entity is ConversationModel:
            result.scalar_one_or_none.return_value = conversation
            result.scalars.return_value.first.return_value = conversation
        elif entity is AppointmentModel:
            result.scalar_one_or_none.return_value = None
            result.scalars.return_value.first.return_value = None
            result.scalars.return_value.all.return_value = []
        else:
            result.scalar_one_or_none.return_value = None
            result.scalars.return_value.first.return_value = None
            result.scalars.return_value.all.return_value = []
        return result

    def get(model, _key):
        if model is ConversationModel:
            return conversation
        return None

    session.execute.side_effect = execute
    session.get.side_effect = get

    service = AppointmentBookingService(
        session,
        topic_normalizer=_fake_normalizer("book an appoinment with nav"),
    )
    service._get_prior_issue_from_conversation = AsyncMock(return_value="stale prior issue")

    reply, metadata = await service.handle_chat_turn(
        conv_id,
        None,
        "book an appoinment with nav",
        initial_details={},
        force_booking_intent=True,
        confirmation_context={"booking_issue_resolved_by_llm": True},
    )

    assert len(created_bookings) == 1
    new_booking = created_bookings[0]
    assert new_booking.issue is None
    service._get_prior_issue_from_conversation.assert_not_called()
    assert metadata["state"] == "collecting_details"
    assert "issue" in metadata["missing_fields"]
    assert metadata["missing_fields"][0] == "issue"
    assert "reason for your meeting" in reply.lower()

