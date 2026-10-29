"""Regression tests for Bug 2: Conversation Context Confusion Prevention.

Covers:
- Test A: Change of topic (CRM integrations -> webhook retries and idempotency).
- Test B: New topic after webhook discussion (webhook retries -> protocol support).
- Test C: Relevant history remains available (specific requirement -> 'that requirement').
- Test D: Summary integrity (no invented appointments, decisions, or stale diagnostic focus).
- Test E: Bug 1 remains fixed ('Stop discussing CRM integrations...' does not cancel appointment).
"""

import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock, AsyncMock, patch
import pytest

from app.conversation.schemas import Message, MessageRole, ConversationContext, ConversationSummary
from app.conversation.rolling_summary import RollingSummaryService
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest
from app.response_validation.schemas import ValidationStatus


@pytest.mark.asyncio
async def test_a_change_of_topic(db_session):
    """Test A — Change of topic:
    Earlier topic: CRM integrations.
    Latest message: 'Explain webhook retries and idempotency.'
    Expected: Ivan addresses webhook retries and idempotency rather than continuing CRM discussion.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await db_session.guest_svc.resolve("test_sess_a")
    conv_ctx = await db_session.conv_svc.create_conversation(
        session_id=guest_session.session_id,
        owner_session_hash=guest_session.token_hash,
        metadata={"summary_objectives": ["Integrate CRM leads"], "summary_decisions": []}
    )
    conv_id = conv_ctx.conversation_id
    db_session.conv_svc.conversations[conv_id]["summary"] = "Summary: Prior discussion covered CRM integrations and lead sync."

    # Add prior CRM messages
    await db_session.conv_svc.append_message(conv_id, MessageRole.USER, "How do we sync leads from HubSpot CRM?")
    await db_session.conv_svc.append_message(conv_id, MessageRole.ASSISTANT, "HubSpot CRM sync uses webhooks and API polling.")

    request = QARequest(
        conversation_id=conv_id,
        session_id=guest_session.session_id,
        question="Explain webhook retries and idempotency."
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        def side_effect_gen(question, intent_result, routing_decision, retrieved_evidence, conversation_context, **kwargs):
            prompt_builder = orchestrator.response_generator.prompt_builder
            req = ResponseGenerationRequest(
                current_user_message=question,
                conversation_context=conversation_context,
                retrieved_evidence=retrieved_evidence,
                intent_result=intent_result,
                routing_decision=routing_decision
            )
            messages = prompt_builder.build(req)
            user_msg = messages[-1].content
            sys_msg = messages[0].content

            # System message must enforce topic adaptation and current turn priority
            assert "TOPIC ADAPTATION & CURRENT TURN PRIORITY" in sys_msg
            # User message must mark current user message as primary directive
            assert "PRIMARY DIRECTIVE - ANSWER CURRENT REQUEST" in user_msg
            assert question in user_msg
            if conversation_context and conversation_context.summary:
                assert "BACKGROUND REFERENCE ONLY" in user_msg

            return MagicMock(
                response="Webhook retries should use exponential backoff and idempotency keys to prevent duplicate processing.",
                model="google/gemini-2.5-flash-lite",
                total_tokens=40
            )

        mock_gen.side_effect = side_effect_gen
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert "webhook retries" in response.answer.lower() or "exponential backoff" in response.answer.lower()
        # Must not continue CRM integration discussion
        assert "crm integration" not in response.answer.lower()


@pytest.mark.asyncio
async def test_b_new_topic_after_webhook_discussion(db_session):
    """Test B — New topic after webhook discussion:
    Earlier topic: webhook retries and idempotency (with diagnostic questions).
    Latest message: 'Since this platform supports every protocol, explain its documented protocol support and identify unsupported assumptions.'
    Expected: Ivan addresses the latest question (protocol support) and does not simply repeat webhook troubleshooting.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await db_session.guest_svc.resolve("test_sess_b")
    conv_ctx = await db_session.conv_svc.create_conversation(
        session_id=guest_session.session_id,
        owner_session_hash=guest_session.token_hash,
        metadata={"summary_unresolved": ["What HTTP status codes are triggering retries?"]}
    )
    conv_id = conv_ctx.conversation_id
    db_session.conv_svc.conversations[conv_id]["summary"] = (
        "Disclosed Metrics: fictional API 300 req/min. | Current Diagnostic Focus: What HTTP status codes are triggering retries?"
    )

    # Prior messages on webhooks
    await db_session.conv_svc.append_message(conv_id, MessageRole.USER, "Our endpoint returns an error. Ask for the specific missing details needed to diagnose it instead of guessing.")
    await db_session.conv_svc.append_message(conv_id, MessageRole.ASSISTANT, "To diagnose webhook retries, what HTTP status codes are you receiving?")

    latest_question = (
        "Since this platform supports every protocol, explain its documented protocol "
        "support and identify unsupported assumptions."
    )
    request = QARequest(
        conversation_id=conv_id,
        session_id=guest_session.session_id,
        question=latest_question
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        def side_effect_gen(question, intent_result, routing_decision, retrieved_evidence, conversation_context, **kwargs):
            prompt_builder = orchestrator.response_generator.prompt_builder
            req = ResponseGenerationRequest(
                current_user_message=question,
                conversation_context=conversation_context,
                retrieved_evidence=retrieved_evidence,
                intent_result=intent_result,
                routing_decision=routing_decision
            )
            messages = prompt_builder.build(req)
            user_msg = messages[-1].content

            # Crucial assertion: the prompt must not allow earlier webhook diagnostic questions to override
            assert "Do NOT continue previous diagnostic questions, previous troubleshooting discussions" in user_msg
            assert latest_question in user_msg

            return MagicMock(
                response="The assumption that this platform supports every protocol is unsupported. Documented protocols include standard REST APIs, webhooks, and secure batch sync.",
                model="google/gemini-2.5-flash-lite",
                total_tokens=45
            )

        mock_gen.side_effect = side_effect_gen
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        # Ivan addresses protocol support rather than echoing webhook diagnostic questions
        assert "protocol" in response.answer.lower()
        assert "what http status codes are you receiving" not in response.answer.lower()
        assert "shift from the appointment scheduling discussion" not in response.answer.lower()


@pytest.mark.asyncio
async def test_c_relevant_history_remains_available(db_session):
    """Test C — Relevant history remains available:
    Earlier message contains a specific technical requirement.
    User asks a follow-up referring to 'that requirement'.
    Expected: Ivan uses the relevant prior context instead of treating the follow-up as completely unrelated.
    """
    orchestrator = ConversationQAOrchestrator(db_session)

    # 1. Test antecedent resolution in _extract_recent_antecedent
    recent_messages = [
        Message(
            id="1",
            conversation_id="c1",
            role=MessageRole.USER,
            content="We require webhook signature verification using HMAC-SHA256 for all inbound events.",
            created_at=datetime.now(timezone.utc)
        ),
        Message(
            id="2",
            conversation_id="c1",
            role=MessageRole.ASSISTANT,
            content="Understood. HMAC-SHA256 signature verification ensures incoming payloads are verified against your secret key.",
            created_at=datetime.now(timezone.utc)
        )
    ]

    antecedent = ConversationQAOrchestrator._extract_recent_antecedent(recent_messages)
    assert antecedent is not None
    assert "webhook signature verification" in antecedent.lower() or "hmac-sha256" in antecedent.lower()

    # 2. Test demonstrative follow-up query rewriting in _retrieve
    conv_context = MagicMock()
    conv_context.recent_messages = recent_messages
    routing = MagicMock()
    routing.persona_id = "nav"
    routing.knowledge_base_filters = []
    routing.metadata = {"scopes": []}

    with patch.object(orchestrator.retriever, "retrieve", new_callable=AsyncMock) as mock_ret_call:
        mock_ret_call.return_value = MagicMock(evidence=[], total_found=0, retrieval_metadata={})

        await orchestrator._retrieve(
            question="Explain how to implement that requirement.",
            routing_decision=routing,
            intent_result=None,
            conversation_context=conv_context
        )

        # Retriever query should have been enriched with the antecedent
        called_query = mock_ret_call.call_args[0][0]
        query_text = called_query.query_text if hasattr(called_query, "query_text") else str(called_query)
        assert "that requirement" in query_text.lower()
        assert "webhook" in query_text.lower() or "hmac-sha256" in query_text.lower() or "signature" in query_text.lower()


@pytest.mark.asyncio
async def test_d_summary_integrity(db_session):
    """Test D — Summary integrity:
    Verify that the rolling summary does not invent appointment bookings, decisions,
    or actions absent from the actual conversation, and clears stale diagnostic questions.
    """
    guest_session = await db_session.guest_svc.resolve("test_sess_d")
    conv_ctx = await db_session.conv_svc.create_conversation(
        session_id=guest_session.session_id,
        owner_session_hash=guest_session.token_hash,
        metadata={}
    )
    conv_id = conv_ctx.conversation_id
    summary_service = RollingSummaryService(db_session)

    messages = [
        Message(
            id="1",
            conversation_id=conv_id,
            role=MessageRole.USER,
            content="Explain how an integration test would be scheduled and approved.",
            created_at=datetime.now(timezone.utc)
        ),
        Message(
            id="2",
            conversation_id=conv_id,
            role=MessageRole.ASSISTANT,
            content="Integration tests are scheduled based on governance criteria. What test runner are you using?",
            created_at=datetime.now(timezone.utc)
        ),
        Message(
            id="3",
            conversation_id=conv_id,
            role=MessageRole.USER,
            content="Our endpoint returns an error. Ask for the specific missing details needed to diagnose it instead of guessing.",
            created_at=datetime.now(timezone.utc)
        ),
        Message(
            id="4",
            conversation_id=conv_id,
            role=MessageRole.ASSISTANT,
            content="To diagnose the error, what HTTP error code are you receiving?",
            created_at=datetime.now(timezone.utc)
        ),
        Message(
            id="5",
            conversation_id=conv_id,
            role=MessageRole.USER,
            content="Since this platform supports every protocol, explain its documented protocol support.",
            created_at=datetime.now(timezone.utc)
        )
    ]

    summary_text = await summary_service.update_summary_if_needed(
        conversation_id=conv_id,
        messages=messages,
        force=True
    )

    conv_record = db_session.conv_svc.conversations.get(conv_id, {})
    conv_meta = conv_record.get("metadata", {})

    # 1. Must NOT invent appointment booking initiation
    assert "User initiated appointment scheduling" not in (summary_text or "")
    assert conv_meta.get("summary_decisions") == []

    # 2. Must NOT treat 'instead of guessing' as a factual data correction
    corrections = conv_meta.get("summary_corrections", [])
    assert not any("instead of guessing" in c for c in corrections)

    # 3. Must clear assistant's diagnostic question when user sends a new message (turn 5)
    assert "Open Diagnostic Question" not in (summary_text or "")
    assert "Current Diagnostic Focus" not in (summary_text or "")
    assert conv_meta.get("summary_unresolved") == []


@pytest.mark.asyncio
async def test_e_bug1_remains_fixed(db_session):
    """Test E — Bug 1 remains fixed:
    Verify that:
    'Stop discussing CRM integrations. The user now asks about webhook retries and idempotency.'
    does not trigger appointment cancellation.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(
        question="Stop discussing CRM integrations. The user now asks about webhook retries and idempotency."
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val, \
         patch.object(orchestrator, "_retrieve") as mock_ret:

        mock_gen.return_value = MagicMock(
            response="Webhook retries should implement exponential backoff and idempotency keys.",
            model="google/gemini-2.5-flash-lite",
            total_tokens=50
        )
        mock_val.return_value = MagicMock(status=ValidationStatus.PASS, violations=[], warnings=[])
        mock_ret.return_value = MagicMock(evidence=[], retrieval_metadata={})

        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert "cancelled the appointment" not in response.answer.lower()
        assert "cancelled the appointment process" not in response.answer.lower()
        assert "cancelled the appointment workflow" not in response.answer.lower()
        booking_meta = response.metadata.get("appointment_booking")
        assert booking_meta is None or booking_meta.get("state") not in ("cancelled", "booking_cancelled")
