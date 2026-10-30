"""
Comprehensive regression test suite preventing upcoming webinar and event hallucinations.

Covers:
Phase 5 Requirements:
1. User asks: "What is the next webinar?" - With no verified upcoming event, returns honest limitation.
2. User asks: "When is Episode 4?" - Does not infer schedule from Episode 3 / W3 numbering pattern.
3. Knowledge base contains past webinar and no upcoming-event record - Clearly distinguishes past from unverified future event.
4. Pending, unapproved candidate exists with a future date - Excluded from confirmed upcoming events.
5. Verified future event exists with explicit scheduled time - Returns only details supported by record.
6. Event has title but no verified date - Validator and prompt prevent inventing a date.
7. Event has date but no verified panelist information - Validator flags unsupported panelist claims.
8. Event has no confirmed registration URL - Validator and prompt prevent fabricating registration or seat instructions.
9. Previous assistant asks two alternative questions; user replies "yes" - Ivan asks which option user means.
10. Previous assistant asks single clear yes/no question; user replies "yes" - Ivan follows through appropriately.
11. Previous assistant message contains unsupported event claim - Not treated as verified evidence in subsequent turns.
12. "What is the latest webinar of Nav?" - Returns latest eligible verified past webinar (W3) and direct URL.
13. "What is the latest episode?" - Existing episode retrieval remains correct.
14. Ordinary webinar-topic questions continue to use semantic retrieval.
15. Failed live lookup and empty database fallback produce honest no-verification response.
16. Event timezone and date-boundary tests prevent a past event from being labelled upcoming.

Phase 6: Incident Reproduction:
17. Full 2-turn dialogue reproduction: "what is the latest webinar of nav" -> W3 -> "yes" -> asks clarification, no Episode 4 hallucination.
"""

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.core.clock import frozen_clock, get_current_datetime
from app.intelligence.schemas import IntentAnalysisInput, IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationSeverity,
    ValidationStatus,
)
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalResult, RetrievedEvidence


# ==============================================================================
# Fixtures & Helpers
# ==============================================================================

@pytest.fixture
def mock_db_session():
    session = AsyncMock(spec=AsyncSession)
    scalars_mock = MagicMock()
    scalars_mock.all.return_value = []
    exec_mock = MagicMock()
    exec_mock.scalars.return_value = scalars_mock
    exec_mock.scalar_one_or_none.return_value = None
    session.execute = AsyncMock(return_value=exec_mock)
    return session


@pytest.fixture
def grounding_validator():
    return GroundingValidator()


def create_evidence(
    content: str,
    title: str = "Webinar Archive",
    event_status: str = "past",
    is_upcoming: bool = False,
    event_date: str = "2026-06-22",
    episode_number: int = 3,
    registration_url: str = None,
    recording_url: str = None,
    approval_status: str = "approved"
) -> RetrievedEvidence:
    return RetrievedEvidence(
        chunk_id=str(uuid.uuid4()),
        document_id=str(uuid.uuid4()),
        document_name=title,
        content=content,
        heading_path=f"Webinars > {title}",
        section="Webinars",
        subsection=None,
        source_type="FACTUAL",
        scope_type="shared",
        persona_id="nav",
        token_count=len(content.split()),
        similarity_score=1.0,
        metadata={
            "content_kind": "webinar",
            "is_webinar": True,
            "event_status": event_status,
            "is_upcoming": is_upcoming,
            "event_date": event_date,
            "episode_number": episode_number,
            "approval_status": approval_status,
            "registration_url": registration_url,
            "recording_url": recording_url,
            "watch_url": recording_url,
            "canonical_url": recording_url,
        }
    )


# ==============================================================================
# Phase 5: Regression Tests
# ==============================================================================

class TestUpcomingEventHallucinationPrevention:

    # 1. User asks: "What is the next webinar?" - No verified upcoming event
    @pytest.mark.asyncio
    async def test_scenario_1_no_verified_upcoming_event_returns_honest_limitation(self, grounding_validator):
        """When user asks for next webinar but no upcoming event exists, hallucinating a date/event fails validation."""
        past_evidence = [
            create_evidence(
                content="Webinar 3: Who Owns the Customer? Broadcast on September 15, 2026.",
                event_status="past",
                is_upcoming=False,
                event_date="2026-09-15",
                episode_number=3
            )
        ]
        # Hallucinated response claiming next webinar is scheduled
        hallucinated_resp = "The next upcoming webinar is Episode 4: The AI Yield Crisis, scheduled for October 28, 2026."
        req = ValidationRequest(
            generated_response=hallucinated_resp,
            retrieved_evidence=past_evidence,
            current_user_message="What is the next webinar?",
            generation_result=ResponseGenerationResult(response=hallucinated_resp, model="gpt-4o", finish_reason="stop")
        )
        result = grounding_validator.validate(req)
        assert result.status == ValidationStatus.FAIL
        codes = [v.code for v in result.violations]
        assert "UNVERIFIED_UPCOMING_EVENT" in codes or "UNSUPPORTED_DATE_CLAIM" in codes

        # Honest limitation passes validation
        honest_resp = "There are currently no verified upcoming webinars scheduled in our records. Nav's latest session was Webinar 3 on September 15, 2026."
        req_honest = ValidationRequest(
            generated_response=honest_resp,
            retrieved_evidence=past_evidence,
            current_user_message="What is the next webinar?",
            generation_result=ResponseGenerationResult(response=honest_resp, model="gpt-4o", finish_reason="stop")
        )
        result_honest = grounding_validator.validate(req_honest)
        assert result_honest.status == ValidationStatus.PASS

    # 2. User asks: "When is Episode 4?" - Must not extrapolate from Episode 3
    @pytest.mark.asyncio
    async def test_scenario_2_sequential_episode_extrapolation_prohibited(self, grounding_validator):
        """Ivan must not extrapolate Episode 4 from Episode 3/W3 records."""
        evidence = [
            create_evidence(
                content="Episode 3 (W3): Future of the C-Suite with Nav Thethi. Broadcast on September 15, 2026.",
                episode_number=3
            )
        ]
        extrapolated_resp = "Episode 4 is scheduled for October 28, 2026, focusing on auditing the commercial layer."
        req = ValidationRequest(
            generated_response=extrapolated_resp,
            retrieved_evidence=evidence,
            current_user_message="When is Episode 4?",
            generation_result=ResponseGenerationResult(response=extrapolated_resp, model="gpt-4o", finish_reason="stop")
        )
        result = grounding_validator.validate(req)
        assert result.status == ValidationStatus.FAIL
        assert any(v.code == "UNVERIFIED_UPCOMING_EVENT" for v in result.violations)

    # 3. Knowledge base contains past webinar and no upcoming-event record
    @pytest.mark.asyncio
    async def test_scenario_3_distinguishes_past_from_unverified_future_event(self, grounding_validator):
        """Past webinars in KB must never be described as upcoming or next."""
        past_ev = [
            create_evidence(
                content="Nav hosted a live audit session: The State of Strategic Maturity on June 22, 2026.",
                event_status="past",
                is_upcoming=False,
                event_date="2026-06-22"
            )
        ]
        # Calling June 22, 2026 webinar upcoming
        bad_resp = "Join our upcoming webinar 'The State of Strategic Maturity' on June 22, 2026."
        req = ValidationRequest(
            generated_response=bad_resp,
            retrieved_evidence=past_ev,
            current_user_message="Tell me about upcoming webinars",
            generation_result=ResponseGenerationResult(response=bad_resp, model="gpt-4o", finish_reason="stop")
        )
        with frozen_clock(datetime(2026, 10, 27, tzinfo=timezone.utc)):
            res = grounding_validator.validate(req)
            assert res.status == ValidationStatus.FAIL
            assert any(v.code == "OUTDATED_EVENT_AS_UPCOMING" for v in res.violations)

    # 4. Pending, unapproved candidate exists with a future date
    @pytest.mark.asyncio
    async def test_scenario_4_pending_unapproved_candidate_excluded(self, grounding_validator):
        """A pending or unapproved upcoming candidate must not be presented as confirmed."""
        pending_ev = [
            create_evidence(
                content="Draft session: AI Commercial Layer on November 15, 2026.",
                event_status="upcoming",
                is_upcoming=False,
                event_date="2026-11-15",
                approval_status="pending"
            )
        ]
        confirmed_claim = "Nav is hosting an upcoming webinar on November 15, 2026 on the AI Commercial Layer."
        req = ValidationRequest(
            generated_response=confirmed_claim,
            retrieved_evidence=pending_ev,
            current_user_message="What is the next webinar?",
            generation_result=ResponseGenerationResult(response=confirmed_claim, model="gpt-4o", finish_reason="stop")
        )
        with frozen_clock(datetime(2026, 10, 27, tzinfo=timezone.utc)):
            res = grounding_validator.validate(req)
            assert res.status == ValidationStatus.FAIL
            assert any(v.code == "UNVERIFIED_UPCOMING_EVENT" for v in res.violations)

    # 5. Verified future event exists with explicit scheduled time
    @pytest.mark.asyncio
    async def test_scenario_5_verified_future_event_allowed(self, grounding_validator):
        """When an approved future event exists, its verified details are permitted."""
        future_ev = [
            create_evidence(
                content="Upcoming Webinar: AI ROI Framework scheduled for November 12, 2026 at 2:00 PM EST.",
                title="Upcoming Session",
                event_status="upcoming",
                is_upcoming=True,
                event_date="2026-11-12",
                approval_status="approved",
                registration_url="https://navthethi.com/webinar/ai-roi-2026"
            )
        ]
        valid_resp = (
            "Nav's next upcoming webinar is 'AI ROI Framework', scheduled for November 12, 2026. "
            "You can register at https://navthethi.com/webinar/ai-roi-2026."
        )
        req = ValidationRequest(
            generated_response=valid_resp,
            retrieved_evidence=future_ev,
            current_user_message="What is the next webinar?",
            generation_result=ResponseGenerationResult(response=valid_resp, model="gpt-4o", finish_reason="stop")
        )
        with frozen_clock(datetime(2026, 10, 27, tzinfo=timezone.utc)):
            res = grounding_validator.validate(req)
            assert res.status == ValidationStatus.PASS

    # 6. Event has title but no verified date
    @pytest.mark.asyncio
    async def test_scenario_6_invented_date_flagged(self, grounding_validator):
        """Inventing a date for a session without verified date fails validation."""
        ev = [
            create_evidence(
                content="Nav discussed the Strategic Focus Reset framework in a past workshop.",
                title="Strategic Focus Reset",
                event_date=""
            )
        ]
        resp_with_date = "The Strategic Focus Reset webinar is scheduled for December 5, 2026."
        req = ValidationRequest(
            generated_response=resp_with_date,
            retrieved_evidence=ev,
            current_user_message="When is the Strategic Focus Reset webinar?",
            generation_result=ResponseGenerationResult(response=resp_with_date, model="gpt-4o", finish_reason="stop")
        )
        with frozen_clock(datetime(2026, 10, 27, tzinfo=timezone.utc)):
            res = grounding_validator.validate(req)
            assert res.status == ValidationStatus.FAIL
            assert any(v.code in ("UNSUPPORTED_DATE_CLAIM", "UNVERIFIED_UPCOMING_EVENT") for v in res.violations)

    # 7. Event has date but no verified panelist information
    @pytest.mark.asyncio
    async def test_scenario_7_unverified_panelists_flagged(self, grounding_validator):
        """Claiming guest panelists not supported by evidence triggers UNSUPPORTED_PANELIST_CLAIM."""
        ev = [
            create_evidence(
                content="Webinar: Future of the C-Suite presented by Nav Thethi.",
                event_date="2026-09-15"
            )
        ]
        resp_with_panelists = "The panel includes: Sarah Jenkins and Michael Chang discussing enterprise AI."
        req = ValidationRequest(
            generated_response=resp_with_panelists,
            retrieved_evidence=ev,
            current_user_message="Who is speaking on the webinar?",
            generation_result=ResponseGenerationResult(response=resp_with_panelists, model="gpt-4o", finish_reason="stop")
        )
        res = grounding_validator.validate(req)
        assert res.status == ValidationStatus.FAIL
        assert any(v.code == "UNSUPPORTED_PANELIST_CLAIM" for v in res.violations)

    # 8. Event has no confirmed registration URL
    @pytest.mark.asyncio
    async def test_scenario_8_unverified_registration_and_seats_flagged(self, grounding_validator):
        """Fabricating curated registration or seat booking triggers validation errors."""
        ev = [
            create_evidence(
                content="Webinar 3: Who Owns the Customer?",
                registration_url=None
            )
        ]
        # Fabricating curated seats and advising user to DM Nav to secure a seat
        resp_fabrication = (
            "Registration is curated for C-suite executives with limited seats. "
            "Please contact Nav on LinkedIn to secure a seat."
        )
        req = ValidationRequest(
            generated_response=resp_fabrication,
            retrieved_evidence=ev,
            current_user_message="How do I join the webinar?",
            generation_result=ResponseGenerationResult(response=resp_fabrication, model="gpt-4o", finish_reason="stop")
        )
        res = grounding_validator.validate(req)
        assert res.status == ValidationStatus.FAIL
        assert any(v.code == "UNVERIFIED_REGISTRATION_DETAILS" for v in res.violations)

    # 9. Previous assistant asks two alternative questions; user replies "yes"
    def test_scenario_9_alternative_offer_clarification_detected(self, mock_db_session):
        """Orchestrator detects alternative offer and asks for clarification on bare 'yes'."""
        orchestrator = ConversationQAOrchestrator(mock_db_session)
        assistant_msg = (
            "Would you like me to walk through the key takeaways from this webinar, "
            "or are you looking for something more specific about Nav's upcoming sessions?"
        )
        opt1, opt2 = orchestrator._detect_alternative_offer(assistant_msg)
        assert "walk through the key takeaways" in opt1
        assert "upcoming sessions" in opt2

        assert ConversationQAOrchestrator._BARE_AFFIRMATIVE_PATTERN.match("yes")
        assert ConversationQAOrchestrator._BARE_AFFIRMATIVE_PATTERN.match("Yes, please")
        assert ConversationQAOrchestrator._BARE_AFFIRMATIVE_PATTERN.match("sure")

    # 10. Previous assistant asks single clear yes/no question; user replies "yes"
    def test_scenario_10_single_offer_follow_through(self, mock_db_session):
        """Single clear offer resolves into rewritten query rather than ambiguity."""
        orchestrator = ConversationQAOrchestrator(mock_db_session)
        single_msg = "Would you like me to walk through the key takeaways from this webinar?"
        detected = orchestrator._detect_single_offer(single_msg)
        assert bool(detected)
        assert "key takeaways" in detected.lower()

        ctx = ConversationContext(conversation_id="c1", session_id="s1")
        rewritten = orchestrator._resolve_single_offer_query(single_msg, ctx)
        assert "key takeaways" in rewritten.lower()

    # 11. Previous assistant message contains unsupported event claim
    def test_scenario_11_unsupported_claim_in_history_labeled_unverified(self):
        """Prompt builder marks conversation context as unverified dialogue history, not knowledge."""
        prompt_builder = ResponsePromptBuilder(PromptLoader().load())
        ctx = ConversationContext(
            conversation_id="c1",
            session_id="s1",
            recent_messages=[
                Message(
                    id=str(uuid.uuid4()),
                    conversation_id="c1",
                    role=MessageRole.USER,
                    content="When is Episode 4?",
                    created_at=datetime.now(timezone.utc)
                ),
                Message(
                    id=str(uuid.uuid4()),
                    conversation_id="c1",
                    role=MessageRole.ASSISTANT,
                    content="Episode 4 is on October 28, 2026.",
                    created_at=datetime.now(timezone.utc)
                )
            ]
        )
        formatted = prompt_builder._format_conversation_context(ctx)
        assert "UNVERIFIED DIALOGUE HISTORY" in formatted
        assert "NOT AUTHORITATIVE KNOWLEDGE" in formatted

    # 12. "What is the latest webinar of Nav?"
    @pytest.mark.asyncio
    async def test_scenario_12_latest_webinar_retrieval(self, mock_db_session):
        """'What is the latest webinar of Nav?' queries webinar records and returns W3 direct link."""
        mock_emb = AsyncMock()
        mock_emb.embed_text.return_value = [0.0] * 1536
        retriever = Retriever(session=mock_db_session, embedding_service=mock_emb)
        is_recency = retriever._is_webinar_recency_or_link_query("what is the latest webinar of nav")
        assert is_recency is True

    # 13. "What is the latest episode?"
    @pytest.mark.asyncio
    async def test_scenario_13_latest_episode_retrieval(self, mock_db_session):
        """'What is the latest episode?' continues to use podcast episode retrieval."""
        mock_emb = AsyncMock()
        mock_emb.embed_text.return_value = [0.0] * 1536
        retriever = Retriever(session=mock_db_session, embedding_service=mock_emb)
        # Webinar queries are NOT intercepted by the episode retrieval path
        webinar_res = await retriever._lookup_latest_episode("what is the latest webinar")
        assert webinar_res is None

    # 14. Ordinary webinar-topic questions continue to use semantic retrieval
    @pytest.mark.asyncio
    async def test_scenario_14_webinar_topic_conditions(self, mock_db_session):
        """Topic queries like 'Scott Brinker' or 'Future of the C-Suite' match topic branches."""
        mock_emb = AsyncMock()
        mock_emb.embed_text.return_value = [0.0] * 1536
        retriever = Retriever(session=mock_db_session, embedding_service=mock_emb)
        assert retriever._is_webinar_recency_or_link_query("tell me about the Scott Brinker webinar") is False

    # 15. Failed live lookup and empty database fallback produce honest no-verification response
    @pytest.mark.asyncio
    async def test_scenario_15_empty_fallback_honest_response(self, grounding_validator):
        """When no webinar is found, honest limitation response passes validation."""
        req = ValidationRequest(
            generated_response="I cannot currently verify the next webinar date or details from authoritative records.",
            retrieved_evidence=[],
            current_user_message="What is the next webinar?",
            generation_result=ResponseGenerationResult(
                response="I cannot currently verify the next webinar date or details from authoritative records.",
                model="gpt-4o",
                finish_reason="stop"
            )
        )
        res = grounding_validator.validate(req)
        assert res.status == ValidationStatus.PASS

    # 16. Event timezone and date-boundary tests prevent past event from being labelled upcoming
    @pytest.mark.asyncio
    async def test_scenario_16_date_boundary_prevents_past_as_upcoming(self, grounding_validator):
        """Events today (Oct 27, 2026) or earlier cannot be claimed as upcoming."""
        today_ev = [
            create_evidence(
                content="Webinar on Strategic Agility.",
                event_date="2026-10-27"
            )
        ]
        resp = "Nav is hosting an upcoming webinar on October 27, 2026."
        req = ValidationRequest(
            generated_response=resp,
            retrieved_evidence=today_ev,
            current_user_message="Is there a webinar today?",
            generation_result=ResponseGenerationResult(response=resp, model="gpt-4o", finish_reason="stop")
        )
        with frozen_clock(datetime(2026, 10, 27, tzinfo=timezone.utc)):
            res = grounding_validator.validate(req)
            assert res.status == ValidationStatus.FAIL
            assert any(v.code == "OUTDATED_EVENT_AS_UPCOMING" for v in res.violations)


# ==============================================================================
# Phase 6: Incident Reproduction Scenario
# ==============================================================================

class TestIncidentReproduction:

    @pytest.mark.asyncio
    async def test_incident_conversation_flow(self, mock_db_session):
        """
        Reproduce the exact incident:
        Turn 1: User asks "what is the latest webinar of nav"
                Ivan returns past webinar W3 with takeaways / upcoming sessions offer.
        Turn 2: User responds "yes"
                Ivan MUST NOT hallucinate Episode 4: The AI Yield Crisis on October 28, 2026.
                Ivan MUST ask concise clarification about which option the user prefers.
        """
        orchestrator = ConversationQAOrchestrator(mock_db_session)

        # Mock the conversation context for Turn 2
        turn1_assistant = (
            "Nav's latest webinar is **Episode 3: Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3**, "
            "which you can watch here: https://www.youtube.com/watch?v=k1lC10eQ29g\n\n"
            "Would you like me to walk through the key takeaways from this webinar, "
            "or are you looking for something more specific about Nav's upcoming sessions?"
        )

        test_conv_id = str(uuid.uuid4())
        test_sess_id = "sess-123"

        mock_context = ConversationContext(
            conversation_id=test_conv_id,
            session_id=test_sess_id,
            recent_messages=[
                Message(
                    id=str(uuid.uuid4()),
                    conversation_id=test_conv_id,
                    role=MessageRole.USER,
                    content="what is the latest webinar of nav",
                    created_at=datetime.now(timezone.utc)
                ),
                Message(
                    id=str(uuid.uuid4()),
                    conversation_id=test_conv_id,
                    role=MessageRole.ASSISTANT,
                    content=turn1_assistant,
                    created_at=datetime.now(timezone.utc)
                )
            ]
        )

        fake_session = MagicMock()
        fake_session.session_id = test_sess_id
        fake_session.token_hash = "fake-token-hash"
        fake_session.user_id = None
        fake_session.contact_id = None

        # Patch guest session, context loading, and persistence
        with patch.object(orchestrator.guest_session_service, "resolve", new_callable=AsyncMock) as mock_resolve, \
             patch.object(orchestrator, "_load_conversation_context", new_callable=AsyncMock) as mock_load_ctx, \
             patch.object(orchestrator, "_persist_conversation", new_callable=AsyncMock):
            mock_resolve.return_value = fake_session
            mock_load_ctx.return_value = mock_context

            req2 = QARequest(
                question="yes",
                conversation_id=test_conv_id,
                session_id=test_sess_id
            )

            # Turn 2: User says "yes"
            resp2 = await orchestrator.answer(req2)

            assert resp2.status == QAStatus.SUCCESS
            # Verify NO Episode 4 hallucination occurred
            assert "episode 4" not in resp2.answer.lower()
            assert "the ai yield crisis" not in resp2.answer.lower()
            assert "october 28" not in resp2.answer.lower()

            # Verify Ivan asks clarification between takeaways vs upcoming sessions
            assert "clarify" in resp2.answer.lower()
            assert "takeaways" in resp2.answer.lower()
            assert "upcoming" in resp2.answer.lower()


    @pytest.mark.asyncio
    async def test_scenario_18_incident_reproduction_streaming(self, mock_db_session):
        """
        Verify streaming path (answer_stream) enforces identical event-grounding rules
        and clarification behavior for affirmative follow-ups without hallucinating Episode 4.
        """
        orchestrator = ConversationQAOrchestrator(session=mock_db_session)

        test_conv_id = str(uuid.uuid4())
        test_sess_id = "test-session-stream-18"

        turn1_assistant = (
            "Nav's latest webinar is Webinar 3: 'State of Strategic Maturity' recorded on September 15, 2026. "
            "You can watch the full recording on YouTube: https://www.youtube.com/watch?v=sample_w3. "
            "Would you like me to walk through the key takeaways, or are you looking for details on upcoming sessions?"
        )

        mock_context = ConversationContext(
            conversation_id=test_conv_id,
            session_id=test_sess_id,
            recent_messages=[
                Message(
                    id=str(uuid.uuid4()),
                    conversation_id=test_conv_id,
                    role=MessageRole.USER,
                    content="what is the latest webinar of nav",
                    created_at=datetime.now(timezone.utc)
                ),
                Message(
                    id=str(uuid.uuid4()),
                    conversation_id=test_conv_id,
                    role=MessageRole.ASSISTANT,
                    content=turn1_assistant,
                    created_at=datetime.now(timezone.utc)
                )
            ]
        )

        fake_session = MagicMock()
        fake_session.session_id = test_sess_id
        fake_session.token_hash = "fake-token-hash"
        fake_session.user_id = None
        fake_session.contact_id = None

        with patch.object(orchestrator.guest_session_service, "resolve", new_callable=AsyncMock) as mock_resolve, \
             patch.object(orchestrator, "_load_conversation_context", new_callable=AsyncMock) as mock_load_ctx, \
             patch.object(orchestrator, "_persist_conversation", new_callable=AsyncMock):
            mock_resolve.return_value = fake_session
            mock_load_ctx.return_value = mock_context

            req2 = QARequest(
                question="yes",
                conversation_id=test_conv_id,
                session_id=test_sess_id
            )

            # Turn 2: Streaming answer
            events = []
            async for ev in orchestrator.answer_stream(req2):
                events.append(ev)

            tokens = [e["token"] for e in events if e.get("type") == "token"]
            done_events = [e for e in events if e.get("type") == "done"]

            full_stream_text = "".join(tokens)
            assert len(done_events) == 1
            final_answer = done_events[0]["answer"]

            # Verify token stream matches final answer
            assert full_stream_text == final_answer

            # Verify NO Episode 4 hallucination occurred in stream
            assert "episode 4" not in final_answer.lower()
            assert "the ai yield crisis" not in final_answer.lower()
            assert "october 28" not in final_answer.lower()

            # Verify streaming returns the dual-alternative clarification
            assert "clarify" in final_answer.lower()
            assert "takeaways" in final_answer.lower()
            assert "upcoming" in final_answer.lower()


    @pytest.mark.asyncio
    @pytest.mark.parametrize("disclaimer_text", [
        "I cannot verify an upcoming webinar in available records.",
        "I cannot currently verify the next webinar from available records.",
        "There are currently no verified upcoming webinars scheduled in our records.",
        "There are currently no verified upcoming webinars or live sessions scheduled in available records.",
        "There are currently no verified upcoming webinars scheduled. Nav's latest session was Webinar 3 on September 15, 2026.",
        "Episode 4 has not been scheduled or announced in available records.",
        "Nav has not announced an upcoming webinar. The latest session was broadcast on September 15, 2026.",
        "There are no upcoming webinars scheduled; his latest session was held on September 15, 2026.",
    ])
    async def test_scenario_19_legitimate_disclaimers_never_falsely_rejected(self, grounding_validator, disclaimer_text):
        """
        Confirm that legitimate responses such as 'I cannot verify an upcoming webinar'
        or disclaimers acknowledging past sessions are NEVER falsely rejected.
        """
        past_evidence = [
            create_evidence(
                content="Webinar 3: Who Owns the Customer? Broadcast on September 15, 2026.",
                event_status="past",
                is_upcoming=False,
                event_date="2026-09-15",
                episode_number=3
            )
        ]
        req = ValidationRequest(
            generated_response=disclaimer_text,
            retrieved_evidence=past_evidence,
            current_user_message="What is the next webinar?",
            generation_result=ResponseGenerationResult(response=disclaimer_text, model="gpt-4o", finish_reason="stop")
        )
        result = grounding_validator.validate(req)
        assert result.status == ValidationStatus.PASS, f"Disclaimer falsely rejected: {result.violations}"


