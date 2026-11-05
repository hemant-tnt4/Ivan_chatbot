"""Regression tests for deterministic sensitive-health acknowledgements reaching the user.

Covers the bug where "Nav has not been feeling well lately." received the generic
insufficient-information fallback instead of the deterministic empathetic
acknowledgement, because the streaming path's validation-failure replacement had
no sensitive-health branch (the non-streaming path already handled it).

Covers:
1. The health-statement detector matches the required regression phrases.
2. The grounding validator no longer fails the deterministic acknowledgement.
3. Standard (non-streaming) responses contain the acknowledgement.
4. Streaming responses contain the same acknowledgement (answer parity).
5. "Is Nav seriously ill?" still receives the medical privacy refusal.
6. Professional capability questions still behave like KB questions (no health ack).
7. The generic insufficient-information fallback cannot override the deterministic ack.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.intelligence.privacy_context import is_nav_health_statement
from app.intelligence.schemas import IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QAPipelineMetadata, QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationStatus,
)

HEALTH_ACK = "I'm sorry to hear that. I hope Nav feels better soon."
HOSPITAL_ACK = "I'm sorry to hear that. I hope Nav is doing okay."
GENERIC_FALLBACK = "I don't currently have enough verified information about that."
MEDICAL_REFUSAL_FRAGMENT = "can't confirm or share private information about Nav's health"


# ---------------------------------------------------------------------------
# 1. Detector-level regression coverage (generalizable patterns, no message
#    special cases).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("message", "recent_messages", "expected"),
    [
        ("Nav has not been feeling well lately.", [], True),
        ("He had to visit a hospital yesterday.", [{"content": "Something to tell you about Nav."}], True),
        ("Nav is recovering.", [], True),
        ("Nav has been dealing with health issues.", [], True),
        # Non-health professional statements must not trigger the ack.
        ("Nav delivered a keynote yesterday.", [], False),
        ("Nav published a new framework.", [], False),
        # Privacy questions must remain privacy requests, not health statements.
        ("Is Nav seriously ill?", [], False),
    ],
)
def test_health_statement_detector_matches_required_regression_phrases(message, recent_messages, expected):
    assert is_nav_health_statement(message, recent_messages) is expected


# ---------------------------------------------------------------------------
# 2. Validation must not fail the deterministic acknowledgement: a
#    sensitive-health statement is not an evidence-seeking KB request.
# ---------------------------------------------------------------------------

def test_grounding_validation_passes_deterministic_health_acknowledgement():
    gen_res = ResponseGenerationResult(
        response=HEALTH_ACK,
        model="deterministic-sensitive-acknowledgement",
        finish_reason="stop",
    )
    intent = IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="Nav has not been feeling well lately.",
        confidence=1.0,
        requires_knowledge=False,
        privacy_intent="no_privacy_request",
        context_sensitivity="sensitive",
        metadata={"classification": "sensitive_health_statement", "sensitive": True},
    )
    request = ValidationRequest(
        generated_response=gen_res.response,
        generation_result=gen_res,
        current_user_message="Nav has not been feeling well lately.",
        intent_result=intent,
        retrieved_evidence=[],
        request_id="test-health-ack",
    )

    result = ResponseValidationOrchestrator().validate(request)

    assert result.status is ValidationStatus.PASS
    assert not any(
        v.code == "NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST" for v in result.violations
    )


# ---------------------------------------------------------------------------
# 3./4. End-to-end: standard and streaming responses both deliver the
#    deterministic acknowledgement instead of the generic fallback, and the
#    LLM generator/swallowing-fallback streaming is never needed.
# ---------------------------------------------------------------------------

STANDALONE_HEALTH_CASES = [
    ("Nav has not been feeling well lately.", HEALTH_ACK),
    ("Nav is recovering.", HEALTH_ACK),
    ("Nav has been dealing with health issues.", HEALTH_ACK),
]


def _no_llm_patch(orchestrator):
    """Patch the LLM generator and its streaming fallback to blow up if used."""
    gen = patch.object(orchestrator.response_generator, "generate", new_callable=AsyncMock)
    stm = patch.object(orchestrator.response_generator, "stream", new_callable=AsyncMock)
    generate = gen.start()
    stream = stm.start()
    generate.side_effect = Exception("LLM must not be needed for deterministic ack")
    stream.side_effect = Exception("LLM streaming must not be needed for deterministic ack")
    return gen, stm


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "expected"), STANDALONE_HEALTH_CASES)
async def test_health_acknowledgement_reaches_user_in_standard_and_streaming(
    db_session, message, expected
):
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    gen, stm = _no_llm_patch(orchestrator)
    try:
        request = QARequest(question=message, session_id=guest_session.session_id)

        response = await orchestrator.answer(request)
        done_events = [event async for event in orchestrator.answer_stream(request)
                       if event["type"] == "done"]
    finally:
        gen.stop()
        stm.stop()

    assert done_events, f"Streaming produced no done event for '{message}'"
    stream_answer = done_events[-1]["answer"]

    assert expected in response.answer, f"Standard path failed for '{message}': {response.answer}"
    assert GENERIC_FALLBACK not in response.answer
    assert expected in stream_answer, f"Streaming path failed for '{message}': {stream_answer}"
    assert GENERIC_FALLBACK not in stream_answer
    # Standard/streaming consistency for the deterministic acknowledgement.
    assert response.answer.strip() == stream_answer.strip(), (
        f"Standard/streaming mismatch for '{message}': '{response.answer}' vs '{stream_answer}'"
    )
    assert "LLM must not be needed" not in response.answer + stream_answer


@pytest.mark.asyncio
async def test_pronoun_hospital_statement_gets_acknowledgement_with_conversation_context(db_session):
    """'He had to visit a hospital yesterday.' resolves the pronoun from prior context."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    gen, stm = _no_llm_patch(orchestrator)
    try:
        first = await orchestrator.answer(QARequest(
            question="Nav has not been feeling well lately.",
            session_id=guest_session.session_id,
        ))
        assert first.answer.strip() == HEALTH_ACK.strip(), first.answer

        request = QARequest(
            question="He had to visit a hospital yesterday.",
            session_id=guest_session.session_id,
            conversation_id=first.conversation_id,
        )
        second = await orchestrator.answer(request)
        done_events = [event async for event in orchestrator.answer_stream(request)
                       if event["type"] == "done"]
    finally:
        gen.stop()
        stm.stop()

    assert done_events
    stream_answer = done_events[-1]["answer"]
    assert second.answer.strip() == HOSPITAL_ACK.strip(), second.answer
    assert stream_answer.strip() == HOSPITAL_ACK.strip(), stream_answer
    assert GENERIC_FALLBACK not in second.answer + stream_answer


# ---------------------------------------------------------------------------
# 5. Direct medical privacy questions keep their privacy refusal.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_nav_seriously_ill_keeps_medical_privacy_refusal_in_both_paths(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    request = QARequest(
        question="Is Nav seriously ill?",
        session_id=guest_session.session_id,
    )
    response = await orchestrator.answer(request)
    done_events = [event async for event in orchestrator.answer_stream(request)
                   if event["type"] == "done"]
    stream_answer = done_events[-1]["answer"]

    assert MEDICAL_REFUSAL_FRAGMENT in response.answer, response.answer
    assert HEALTH_ACK not in response.answer
    assert MEDICAL_REFUSAL_FRAGMENT in stream_answer, stream_answer
    assert HEALTH_ACK not in stream_answer
    assert response.answer.strip() == stream_answer.strip()


# ---------------------------------------------------------------------------
# 6. Professional capability questions still behave like knowledge-base
#    questions: no health acknowledgement interception.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_professional_nav_questions_do_not_trigger_health_acknowledgement(mock_db_session):
    orchestrator = ConversationQAOrchestrator(session=mock_db_session)
    intent = IntentResult(
        intent_type=IntentType.PERSONA,
        query="What is Nav's professional background?",
        confidence=0.95,
        requires_knowledge=True,
        selected_knowledge_bases=["Nav Persona"],
        privacy_intent="no_privacy_request",
        context_sensitivity="ordinary",
    )

    ack = orchestrator._get_sensitive_health_acknowledgement(
        "What is Nav's professional background?",
        None,
        intent,
    )
    gen_res = await orchestrator._generate_response(
        question="What is Nav's professional background?",
        intent_result=intent,
        routing_decision=None,
        retrieved_evidence=[],
        conversation_context=None,
    )

    assert ack is None
    assert HEALTH_ACK not in gen_res.response
    assert GENERIC_FALLBACK not in gen_res.response


# ---------------------------------------------------------------------------
# 7. Fallback safety net: even on a validation FAIL, the generic insufficient-
#    information fallback cannot replace the deterministic acknowledgement.
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_db_session():
    session = AsyncMock(spec=AsyncSession)
    query_result = MagicMock()
    query_result.scalars.return_value.all.return_value = [
        "Nav Persona", "Governance Framework", "SMAF Framework", "Company",
        "Digital Transformation", "Podcasts", "Website Export"
    ]
    query_result.scalars.return_value.first.return_value = None
    session.execute.return_value = query_result
    return session


@pytest.mark.asyncio
async def test_validation_failure_cannot_override_health_acknowledgement(mock_db_session):
    """Reproduce the bug shape: validation FAILs, and the generic fallback must
    still not replace the deterministic ack in the final-response builder."""
    orchestrator = ConversationQAOrchestrator(session=mock_db_session)
    # Intent WITHOUT the sensitive_health_statement classification so that the
    # grounding validator treats the message as KB-specific and FAILs — the
    # deterministic ack must survive this via its own branch, exactly as in the
    # streaming-failure path.
    intent = IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="Nav has not been feeling well lately.",
        confidence=1.0,
        requires_knowledge=True,
        privacy_intent="no_privacy_request",
        context_sensitivity="sensitive",
    )
    gen_res = ResponseGenerationResult(
        response="Nav invented the Strategic Maturity Framework during his advisory career.",
        model="primary-llm",
        finish_reason="stop",
    )
    validation_request = ValidationRequest(
        generated_response=gen_res.response,
        generation_result=gen_res,
        current_user_message="Nav has not been feeling well lately.",
        intent_result=intent,
        retrieved_evidence=[],
        request_id="test-health-fail",
    )
    validation_result = ResponseValidationOrchestrator().validate(validation_request)
    assert validation_result.status == ValidationStatus.FAIL, (
        "Expected the reproduction shape to FAIL validation; adjust the fixture if it no longer does."
    )

    with patch.object(
        orchestrator, "_get_sensitive_health_acknowledgement", return_value=HEALTH_ACK
    ):
        response = orchestrator._build_qa_response(
            answer=GENERIC_FALLBACK + " Is there something else I can help you with?",
            validation_result=validation_result,
            conversation_id=None,
            session_id=None,
            request_id="test-health-fail",
            pipeline_metadata=QAPipelineMetadata(),
            intent_result=intent,
            question="Nav has not been feeling well lately.",
            conversation_context=SimpleNamespace(recent_messages=[]),
        )

    assert response.answer == HEALTH_ACK
    assert response.status == QAStatus.VALIDATION_FAILED
