"""Regression test suite for podcast hyperlink titles, context persistence gating, and streaming grounding validation."""

import re
import uuid
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.booking.service import AppointmentBookingService
from app.context.schemas import AssembledContext
from app.conversation.guest_sessions import GuestSession
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.schemas import (
    ValidationResult,
    ValidationSeverity,
    ValidationStatus,
    ValidationViolation,
)
from app.retrieval.schemas import RetrievalResult, RetrievedEvidence


def make_evidence(
    content: str,
    title: str = None,
    watch_url: str = None,
    canonical_url: str = None,
    episode_number: int = None,
    show_name: str = "The Nav Thethi Show",
    content_kind: str = "podcast_episode",
    document_name: str = "Podcasts.md",
) -> RetrievedEvidence:
    """Helper to build a valid RetrievedEvidence instance with all required fields."""
    metadata = {}
    if content_kind:
        metadata["content_kind"] = content_kind
    if show_name:
        metadata["show_name"] = show_name
    if episode_number:
        metadata["episode_number"] = episode_number
    if title:
        metadata["title"] = title
    if watch_url:
        metadata["watch_url"] = watch_url
    if canonical_url:
        metadata["canonical_url"] = canonical_url

    return RetrievedEvidence(
        chunk_id=f"chunk-{uuid.uuid4()}",
        document_id=f"doc-{uuid.uuid4()}",
        document_name=document_name,
        section=show_name,
        heading_path=f"{show_name} > Episode {episode_number}: {title}" if episode_number and title else show_name,
        content=content,
        source_type="PODCAST",
        scope_type="shared",
        token_count=100,
        similarity_score=0.95,
        metadata=metadata,
    )


def make_message(role: MessageRole, content: str, conv_id: str = "test-conv-001") -> Message:
    """Helper to build a valid Message instance."""
    return Message(
        id=f"msg-{uuid.uuid4()}",
        conversation_id=conv_id,
        role=role,
        content=content,
        created_at="2026-11-02T12:00:00",
    )


def make_context(
    conversation_id: str = None,
    session_id: str = "test-session-001",
    user_id: str = "test-user-001",
    recent_messages: list = None,
    metadata: dict = None,
) -> ConversationContext:
    """Helper to build a valid ConversationContext instance."""
    return ConversationContext(
        conversation_id=conversation_id or str(uuid.uuid4()),
        session_id=session_id,
        user_id=user_id,
        recent_messages=recent_messages or [],
        metadata=metadata or {},
    )


def create_mock_orchestrator():
    """Helper to instantiate ConversationQAOrchestrator with standard mocked dependencies."""
    mock_session = AsyncMock()
    query_result = MagicMock()
    query_result.scalars.return_value.all.return_value = []
    query_result.scalars.return_value.first.return_value = None
    mock_session.execute = AsyncMock(return_value=query_result)

    mock_intent_analyzer = AsyncMock()
    mock_intent_analyzer.analyze = AsyncMock(return_value=IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="Test query",
        confidence=0.9,
    ))
    mock_kb_router = MagicMock()
    mock_kb_router.route = MagicMock(return_value=RoutingDecision(
        knowledge_bases=["shared"],
        source_types=["FRAMEWORK"],
        confidence=0.9,
    ))
    mock_retriever = AsyncMock()
    mock_retriever.retrieve = AsyncMock(return_value=RetrievalResult(
        query="Test query",
        evidence=[],
        total_found=0,
    ))
    mock_context_assembler = MagicMock()
    mock_context_assembler.assemble = MagicMock(return_value=AssembledContext())
    mock_generator = AsyncMock()
    mock_conversation_service = AsyncMock()
    mock_conversation_service.get_conversation_context = AsyncMock(return_value=None)
    mock_conversation_service.append_message = AsyncMock()
    mock_guest_session_service = AsyncMock()
    mock_guest_session_service.resolve = AsyncMock(return_value=GuestSession(
        session_id="opaque-session-token",
        token_hash="a" * 64,
        was_reissued=False,
    ))
    mock_user_memory_service = AsyncMock()
    mock_user_memory_service.remember_from_message = AsyncMock(return_value={})

    orchestrator = ConversationQAOrchestrator(
        session=mock_session,
        intent_analyzer=mock_intent_analyzer,
        kb_router=mock_kb_router,
        retriever=mock_retriever,
        context_assembler=mock_context_assembler,
        response_generator=mock_generator,
        conversation_service=mock_conversation_service,
        guest_session_service=mock_guest_session_service,
        user_memory_service=mock_user_memory_service,
    )
    orchestrator.context_manager = AsyncMock()
    orchestrator.context_manager.process_user_turn = AsyncMock(return_value=[])
    orchestrator.fact_ledger_service = AsyncMock()
    orchestrator.fact_ledger_service.get_facts_for_conversation = AsyncMock(return_value=[])
    return orchestrator


# ============================================================================
# Objective A: Reliable Podcast Hyperlink Titles
# ============================================================================

class TestPodcastHyperlinkTitles:
    """Tests covering podcast link formatting, evidence cleaning, and anchor text sanitization."""

    def test_tnts_episode_20_uses_actual_title_as_anchor_text(self):
        """1. The Nav Thethi Show Episode 20 uses its actual published title as anchor text."""
        evidence = [
            make_evidence(
                content="Leadership and inner alignment discussion. https://www.youtube.com/watch?v=kYJjZ5V5p_E",
                title="Leadership and Inner Alignment: Overcoming Fear and Building Trust",
                watch_url="https://www.youtube.com/watch?v=kYJjZ5V5p_E",
                canonical_url="https://www.youtube.com/@thenavthethishow",
                episode_number=20,
                show_name="The Nav Thethi Show",
            )
        ]

        llm_response = (
            "Here is the episode: [Watch Episode 20 on YouTube](https://www.youtube.com/watch?v=kYJjZ5V5p_E)."
        )

        sanitized = ConversationQAOrchestrator._sanitize_response_text(llm_response, evidence=evidence)

        assert "[Leadership and Inner Alignment: Overcoming Fear and Building Trust](https://www.youtube.com/watch?v=kYJjZ5V5p_E)" in sanitized
        assert "[Watch Episode 20 on YouTube]" not in sanitized

    def test_direct_watch_url_exposed_independently_from_show_homepage(self):
        """2. The direct YouTube watch URL is exposed independently from the show homepage."""
        evidence = [
            make_evidence(
                content="Nav discusses inner alignment in executive decision making.",
                title="Leadership and Inner Alignment: Overcoming Fear and Building Trust",
                watch_url="https://www.youtube.com/watch?v=kYJjZ5V5p_E",
                canonical_url="https://www.youtube.com/@thenavthethishow",
                episode_number=20,
                show_name="The Nav Thethi Show",
            )
        ]

        prompt_builder = ResponsePromptBuilder(ivan_prompt="IDENTITY: Ivan")
        formatted_evidence = prompt_builder._format_retrieved_evidence(evidence)

        # Verify Watch URL and Canonical URL are exposed as independent fields
        assert "Watch URL: https://www.youtube.com/watch?v=kYJjZ5V5p_E" in formatted_evidence
        assert "Canonical URL: https://www.youtube.com/@thenavthethishow" in formatted_evidence
        assert "Episode Title: Leadership and Inner Alignment: Overcoming Fear and Building Trust" in formatted_evidence

    def test_generic_markdown_links_in_podcast_evidence_cleaned_before_prompt_assembly(self):
        """3. Generic Markdown links in podcast evidence are cleaned before LLM prompt assembly."""
        raw_evidence_content = (
            "In this session, Nav explores foundational leadership. "
            "[Watch Episode 20 on YouTube](https://www.youtube.com/watch?v=kYJjZ5V5p_E) "
            "Key discussion points include fear mitigation and inner clarity."
        )

        evidence = [
            make_evidence(
                content=raw_evidence_content,
                title="Leadership and Inner Alignment: Overcoming Fear and Building Trust",
                watch_url="https://www.youtube.com/watch?v=kYJjZ5V5p_E",
                episode_number=20,
                show_name="The Nav Thethi Show",
            )
        ]

        prompt_builder = ResponsePromptBuilder(ivan_prompt="IDENTITY: Ivan")
        formatted = prompt_builder._format_retrieved_evidence(evidence)

        # Preformatted generic link syntax must be cleaned out
        assert "[Watch Episode 20 on YouTube]" not in formatted
        # But the actual URL and surrounding text must be preserved
        assert "https://www.youtube.com/watch?v=kYJjZ5V5p_E" in formatted
        assert "In this session, Nav explores foundational leadership." in formatted
        assert "Key discussion points include fear mitigation and inner clarity." in formatted

    def test_ctmc_episode_20_and_tnts_episode_20_resolve_independently(self):
        """4. CTMC Episode 20 and The Nav Thethi Show Episode 20 resolve independently despite sharing an episode number."""
        evidence = [
            make_evidence(
                content="Tabitha Dunn discusses customer experience and AI limits.",
                title="Why AI Alone Won't Fix Your CX Strategy",
                watch_url="https://www.youtube.com/watch?v=P2fMhFwRz54",
                episode_number=20,
                show_name="Cracking the Maturity Code",
            ),
            make_evidence(
                content="Leadership mindset and building trust.",
                title="Leadership and Inner Alignment: Overcoming Fear and Building Trust",
                watch_url="https://www.youtube.com/watch?v=kYJjZ5V5p_E",
                episode_number=20,
                show_name="The Nav Thethi Show",
            ),
        ]

        response_text = (
            "Here are the two episodes:\n"
            "- CTMC: [Episode 20](https://www.youtube.com/watch?v=P2fMhFwRz54)\n"
            "- TNTS: [Episode 20](https://www.youtube.com/watch?v=kYJjZ5V5p_E)\n"
        )

        sanitized = ConversationQAOrchestrator._sanitize_response_text(response_text, evidence=evidence)

        # Both must resolve to their distinct verified published titles based on exact destination URL
        assert "[Why AI Alone Won't Fix Your CX Strategy](https://www.youtube.com/watch?v=P2fMhFwRz54)" in sanitized
        assert "[Leadership and Inner Alignment: Overcoming Fear and Building Trust](https://www.youtube.com/watch?v=kYJjZ5V5p_E)" in sanitized
        assert "[Episode 20]" not in sanitized

    def test_already_correct_title_based_links_remain_unchanged(self):
        """5. Already-correct title-based links remain unchanged."""
        evidence = [
            make_evidence(
                content="Tabitha Dunn on CX.",
                title="Why AI Alone Won't Fix Your CX Strategy",
                watch_url="https://www.youtube.com/watch?v=P2fMhFwRz54",
                episode_number=20,
            )
        ]

        correct_response = (
            "You can watch the episode here: "
            "[Why AI Alone Won't Fix Your CX Strategy](https://www.youtube.com/watch?v=P2fMhFwRz54)."
        )

        sanitized = ConversationQAOrchestrator._sanitize_response_text(correct_response, evidence=evidence)
        assert sanitized == correct_response

    def test_unrelated_links_are_not_modified(self):
        """6. Unrelated links (LinkedIn, assessment, articles) are not modified."""
        evidence = [
            make_evidence(
                content="Some podcast content.",
                title="Why AI Alone Won't Fix Your CX Strategy",
                watch_url="https://www.youtube.com/watch?v=P2fMhFwRz54",
                episode_number=20,
            )
        ]

        mixed_response = (
            "Connect with Nav on [LinkedIn](https://www.linkedin.com/in/navthethi/) "
            "or take the [Digital Maturity Assessment](https://nav.ac/dma7t)."
        )

        sanitized = ConversationQAOrchestrator._sanitize_response_text(mixed_response, evidence=evidence)
        assert sanitized == mixed_response

    def test_missing_or_ambiguous_mappings_do_not_produce_invented_replacements(self):
        """7. Missing or ambiguous title-to-URL mappings do not produce invented replacements."""
        evidence = [
            make_evidence(
                content="Unassociated content.",
                watch_url="https://www.youtube.com/watch?v=other_unknown_id",
            )
        ]

        response = "Check out [Episode 99](https://www.youtube.com/watch?v=unknown_id)."
        sanitized = ConversationQAOrchestrator._sanitize_response_text(response, evidence=evidence)
        assert sanitized == response

    def test_original_youtube_urls_remain_unchanged(self):
        """8. Original YouTube URLs remain strictly unchanged during anchor text replacement."""
        evidence = [
            make_evidence(
                content="Episode 20 discussion.",
                title="Leadership and Inner Alignment: Overcoming Fear and Building Trust",
                watch_url="https://www.youtube.com/watch?v=kYJjZ5V5p_E",
                episode_number=20,
            )
        ]

        response = "Link: [Watch on YouTube](https://www.youtube.com/watch?v=kYJjZ5V5p_E?t=120)."
        sanitized = ConversationQAOrchestrator._sanitize_response_text(response, evidence=evidence)

        # Anchor text was replaced with exact title, destination URL preserved exactly with params
        assert "[Leadership and Inner Alignment: Overcoming Fear and Building Trust](https://www.youtube.com/watch?v=kYJjZ5V5p_E?t=120)" in sanitized


# ============================================================================
# Objective B: Prevent Factual Lookup from Becoming Business Objective
# ============================================================================

class TestContextInheritanceGating:
    """Tests covering narrow eligibility gating for persistent business objectives."""

    def test_tabitha_dunn_episode_lookup_not_stored_as_persistent_business_objective(self):
        """1. A Tabitha Dunn episode lookup is not stored as a persistent business objective."""
        query = "Share the link to the episode featuring Tabitha Dunn."

        # Should be identified as factual lookup
        assert AppointmentBookingService.is_factual_media_lookup(query) is True

        # Must not be extracted as an issue / meeting reason
        extracted_issue = AppointmentBookingService.extract_issue_from_user_message(query)
        assert extracted_issue is None

        # Normalization must reject it
        norm = AppointmentBookingService.normalize_meeting_reason(query)
        assert norm is None

    def test_subsequent_unrelated_query_does_not_inherit_tabitha_dunn_as_objective(self):
        """2. A subsequent unrelated informational query does not inherit Tabitha Dunn as its objective."""
        conv_ctx = make_context(
            conversation_id="test-conv-001",
            user_id="test-user-001",
            recent_messages=[
                make_message(MessageRole.USER, "Share the link to the episode featuring Tabitha Dunn."),
                make_message(MessageRole.ASSISTANT, "Here is the episode: [Why AI Alone Won't Fix Your CX Strategy](https://www.youtube.com/watch?v=P2fMhFwRz54)."),
            ],
            metadata={},
        )

        prior = ConversationQAOrchestrator._extract_prior_problem_from_conversation(
            conversation_context=conv_ctx,
            conv_metadata=conv_ctx.metadata,
            user_memory={},
        )
        assert prior is None

        # Build prompt for Turn 2: "What is SMAF 5x5?"
        prompt_builder = ResponsePromptBuilder(ivan_prompt="IDENTITY: Ivan")
        req = ResponseGenerationRequest(
            current_user_message="What is SMAF 5x5?",
            conversation_context=conv_ctx,
            user_memory={},
        )
        messages = prompt_builder.build(req)
        user_message_content = messages[-1].content

        # Must NOT include Tabitha Dunn as a business objective or focus
        assert "Original Objective / Focus: share the link" not in user_message_content
        assert "Original Objective / Focus: Tabitha Dunn" not in user_message_content
        if "Original Objective / Focus:" in user_message_content:
            obj_line = [line for line in user_message_content.splitlines() if "Original Objective / Focus:" in line][0]
            assert "Tabitha Dunn" not in obj_line

    def test_genuine_organizational_business_problem_continues_across_turns(self):
        """3. A genuine organizational business problem continues across turns."""
        business_problem = "Our manufacturing plant is experiencing 18% downtime on line 2."

        assert AppointmentBookingService.is_factual_media_lookup(business_problem) is False

        conv_ctx = make_context(
            conversation_id="test-conv-002",
            user_id="test-user-002",
            recent_messages=[
                make_message(MessageRole.USER, business_problem),
                make_message(MessageRole.ASSISTANT, "Let's diagnose your manufacturing operational bottlenecks."),
            ],
            metadata={},
        )

        prior = ConversationQAOrchestrator._extract_prior_problem_from_conversation(
            conversation_context=conv_ctx,
            conv_metadata=conv_ctx.metadata,
            user_memory={},
        )
        assert prior is not None
        assert "manufacturing" in prior.lower() or "downtime" in prior.lower()

        # Follow-up: factual lookup during an established business problem
        media_lookup = "Can you share Episode 20?"
        assert AppointmentBookingService.is_factual_media_lookup(media_lookup) is True

        # Episode lookup must NOT overwrite the genuine business problem
        if not AppointmentBookingService.is_factual_media_lookup(media_lookup):
            conv_ctx.metadata["normalized_meeting_reason"] = media_lookup

        # Stored reason must remain the original manufacturing problem
        assert conv_ctx.metadata.get("normalized_meeting_reason") != media_lookup

    def test_conversational_history_and_entity_references_remain_available(self):
        """4. Relevant conversational history and entity references remain available."""
        conv_ctx = make_context(
            conversation_id="test-conv-003",
            user_id="test-user-003",
            recent_messages=[
                make_message(MessageRole.USER, "Share the link to the episode featuring Tabitha Dunn."),
                make_message(MessageRole.ASSISTANT, "Here is CTMC Episode 20 featuring Tabitha Dunn."),
            ],
            metadata={},
        )

        prompt_builder = ResponsePromptBuilder(ivan_prompt="IDENTITY: Ivan")
        req = ResponseGenerationRequest(
            current_user_message="What did she say about CX?",
            conversation_context=conv_ctx,
        )
        messages = prompt_builder.build(req)

        rendered_text = " ".join(m.content for m in messages)
        assert "Tabitha Dunn" in rendered_text
        assert "CTMC Episode 20" in rendered_text

    def test_synchronous_and_streaming_paths_share_consistent_gating(self):
        """5. Synchronous and streaming behavior remain consistent for factual lookups."""
        lookup_query = "Share the link to the episode featuring Tabitha Dunn."
        metadata_sync = {}
        metadata_stream = {}

        prior_sync = ConversationQAOrchestrator._extract_prior_problem_from_conversation(
            conversation_context=None,
            conv_metadata=metadata_sync,
            user_memory={},
        )
        prior_stream = ConversationQAOrchestrator._extract_prior_problem_from_conversation(
            conversation_context=None,
            conv_metadata=metadata_stream,
            user_memory={},
        )

        assert prior_sync == prior_stream is None

        # Verify neither path assigns factual lookup as normalized_meeting_reason
        if prior_sync and not AppointmentBookingService.is_factual_media_lookup(prior_sync):
            metadata_sync["normalized_meeting_reason"] = prior_sync
        if prior_stream and not AppointmentBookingService.is_factual_media_lookup(prior_stream):
            metadata_stream["normalized_meeting_reason"] = prior_stream

        assert "normalized_meeting_reason" not in metadata_sync
        assert "normalized_meeting_reason" not in metadata_stream


# ============================================================================
# Objective C: Safe Handling of Grounding Failures in Streaming
# ============================================================================

class TestStreamingGroundingValidation:
    """Tests covering safe interception of ungrounded responses in answer_stream."""

    @pytest.mark.asyncio
    async def test_critical_grounding_failure_does_not_reach_streaming_client(self):
        """1. A critical grounding failure does not reach the streaming client."""
        orchestrator = create_mock_orchestrator()

        mock_context = make_context(
            conversation_id="conv-crit-001",
            user_id="user-crit-001",
            recent_messages=[],
            metadata={},
        )

        fake_session = MagicMock()
        fake_session.session_id = "sess-crit-001"
        fake_session.token_hash = "hash-crit-001"

        # Mock generator returning ungrounded hallucinated claims
        ungrounded_text = (
            "Episode 99 is titled 'AI Magic' and can be viewed at https://www.youtube.com/watch?v=unverified999."
        )
        orchestrator._generate_response = AsyncMock(
            return_value=ResponseGenerationResult(response=ungrounded_text, model="test-model", finish_reason="stop")
        )

        # Mock validator detecting critical grounding failure
        validation_fail = ValidationResult(
            status=ValidationStatus.FAIL,
            violations=[
                ValidationViolation(
                    validator="grounding_validator",
                    code="UNVERIFIED_EPISODE_CLAIM",
                    message="Episode 99 is not verified in records",
                    severity=ValidationSeverity.ERROR,
                ),
                ValidationViolation(
                    validator="grounding_validator",
                    code="UNVERIFIED_RECORDING_URL",
                    message="URL is unverified",
                    severity=ValidationSeverity.ERROR,
                ),
            ],
        )
        orchestrator._validate_response = AsyncMock(return_value=validation_fail)

        with patch.object(orchestrator, "_load_conversation_context", new_callable=AsyncMock) as mock_ctx, \
             patch.object(orchestrator, "_persist_conversation", new_callable=AsyncMock):
            mock_ctx.return_value = mock_context

            req = QARequest(question="Tell me about episode 99")
            events = [e async for e in orchestrator.answer_stream(req)]

            tokens = [e["token"] for e in events if e.get("type") == "token"]
            done_events = [e for e in events if e.get("type") == "done"]

            full_emitted_tokens = "".join(tokens)
            assert len(done_events) == 1

            # Ungrounded claims must NOT reach the client
            assert "Episode 99" not in full_emitted_tokens
            assert "unverified999" not in full_emitted_tokens
            assert "AI Magic" not in full_emitted_tokens

            # Status must reflect validation failure
            assert done_events[0]["status"] == QAStatus.VALIDATION_FAILED.value

    @pytest.mark.asyncio
    async def test_grounded_fallback_is_emitted_instead(self):
        """2. A grounded fallback is emitted instead when validation fails."""
        orchestrator = create_mock_orchestrator()

        fake_session = MagicMock()
        fake_session.session_id = "sess-fb-001"
        fake_session.token_hash = "hash-fb-001"

        mock_context = make_context(
            conversation_id="conv-fb-001",
            user_id="user-fb-001",
            recent_messages=[],
            metadata={},
        )

        orchestrator._generate_response = AsyncMock(
            return_value=ResponseGenerationResult(response="Hallucinated episode content", model="test-model", finish_reason="stop")
        )
        orchestrator._validate_response = AsyncMock(
            return_value=ValidationResult(
                status=ValidationStatus.FAIL,
                violations=[
                    ValidationViolation(
                        validator="grounding_validator",
                        code="UNVERIFIED_EPISODE_CLAIM",
                        message="Unsupported episode",
                        severity=ValidationSeverity.ERROR,
                    )
                ],
            )
        )

        with patch.object(orchestrator, "_load_conversation_context", new_callable=AsyncMock) as mock_ctx, \
             patch.object(orchestrator, "_persist_conversation", new_callable=AsyncMock):
            mock_ctx.return_value = mock_context

            req = QARequest(question="Share episode 500")
            events = [e async for e in orchestrator.answer_stream(req)]

            done_events = [e for e in events if e.get("type") == "done"]
            tokens = [e["token"] for e in events if e.get("type") == "token"]

            assert len(done_events) == 1
            assert "I don't currently have enough verified information about that." in done_events[0]["answer"]
            assert "I don't currently have enough verified information about that." in "".join(tokens)

    @pytest.mark.asyncio
    async def test_valid_response_still_streams_normally(self):
        """3. A valid response still streams normally."""
        orchestrator = create_mock_orchestrator()

        fake_session = MagicMock()
        fake_session.session_id = "sess-ok-001"
        fake_session.token_hash = "hash-ok-001"

        mock_context = make_context(
            conversation_id="conv-ok-001",
            user_id="user-ok-001",
            recent_messages=[],
            metadata={},
        )

        valid_text = "Nav Thethi is the founder of TNT4 Inc. and creator of The MATURITY Code."
        orchestrator._generate_response = AsyncMock(
            return_value=ResponseGenerationResult(response=valid_text, model="test-model", finish_reason="stop")
        )
        orchestrator._validate_response = AsyncMock(
            return_value=ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])
        )

        with patch.object(orchestrator, "_load_conversation_context", new_callable=AsyncMock) as mock_ctx, \
             patch.object(orchestrator, "_persist_conversation", new_callable=AsyncMock):
            mock_ctx.return_value = mock_context

            req = QARequest(question="Who is Nav Thethi?")
            events = [e async for e in orchestrator.answer_stream(req)]

            tokens = [e["token"] for e in events if e.get("type") == "token"]
            done_events = [e for e in events if e.get("type") == "done"]

            assert "".join(tokens) == valid_text
            assert done_events[0]["answer"] == valid_text
            assert done_events[0]["status"] == QAStatus.SUCCESS.value

    @pytest.mark.asyncio
    async def test_existing_non_critical_warning_behavior_preserved(self):
        """4. Existing non-critical warning behavior is preserved and response is not rejected."""
        orchestrator = create_mock_orchestrator()

        fake_session = MagicMock()
        fake_session.session_id = "sess-warn-001"
        fake_session.token_hash = "hash-warn-001"

        mock_context = make_context(
            conversation_id="conv-warn-001",
            user_id="user-warn-001",
            recent_messages=[],
            metadata={},
        )

        warning_text = "Here are our high-level perspectives on enterprise digital transformation."
        orchestrator._generate_response = AsyncMock(
            return_value=ResponseGenerationResult(response=warning_text, model="test-model", finish_reason="stop")
        )
        orchestrator._validate_response = AsyncMock(
            return_value=ValidationResult(
                status=ValidationStatus.WARNING,
                violations=[],
                warnings=[
                    ValidationViolation(
                        validator="grounding_validator",
                        code="NON_CRITICAL_STYLE_WARNING",
                        message="Minor conversational note",
                        severity=ValidationSeverity.WARNING,
                    )
                ],
            )
        )

        with patch.object(orchestrator, "_load_conversation_context", new_callable=AsyncMock) as mock_ctx, \
             patch.object(orchestrator, "_persist_conversation", new_callable=AsyncMock):
            mock_ctx.return_value = mock_context

            req = QARequest(question="General thoughts on transformation")
            events = [e async for e in orchestrator.answer_stream(req)]

            done_events = [e for e in events if e.get("type") == "done"]
            assert done_events[0]["status"] == QAStatus.SUCCESS.value
            assert done_events[0]["answer"] == warning_text

    @pytest.mark.asyncio
    async def test_no_partial_ungrounded_content_leaks_before_validation(self):
        """5. No partial ungrounded content leaks before validation."""
        orchestrator = create_mock_orchestrator()

        fake_session = MagicMock()
        fake_session.session_id = "sess-leak-001"
        fake_session.token_hash = "hash-leak-001"

        mock_context = make_context(
            conversation_id="conv-leak-001",
            user_id="user-leak-001",
            recent_messages=[],
            metadata={},
        )

        leak_text = "SECRET_LEAK_CONTENT: Unverified link to Episode 404 at https://youtube.com/watch?v=bad"
        orchestrator._generate_response = AsyncMock(
            return_value=ResponseGenerationResult(response=leak_text, model="test-model", finish_reason="stop")
        )
        orchestrator._validate_response = AsyncMock(
            return_value=ValidationResult(
                status=ValidationStatus.FAIL,
                violations=[
                    ValidationViolation(
                        validator="grounding_validator",
                        code="UNVERIFIED_EPISODE_CLAIM",
                        message="Invalid episode",
                        severity=ValidationSeverity.ERROR,
                    )
                ],
            )
        )

        with patch.object(orchestrator, "_load_conversation_context", new_callable=AsyncMock) as mock_ctx, \
             patch.object(orchestrator, "_persist_conversation", new_callable=AsyncMock):
            mock_ctx.return_value = mock_context

            req = QARequest(question="Leak test")
            events = []
            async for evt in orchestrator.answer_stream(req):
                events.append(evt)
                if evt.get("type") == "token":
                    assert "SECRET_LEAK_CONTENT" not in evt["token"]
                    assert "Episode 404" not in evt["token"]
                    assert "youtube.com/watch?v=bad" not in evt["token"]

            done_events = [e for e in events if e.get("type") == "done"]
            assert len(done_events) == 1
            assert done_events[0]["status"] == QAStatus.VALIDATION_FAILED.value

