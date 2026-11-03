"""Regression tests for humorous handling of off-topic questions (Issue 4).

Covers:
1. Detecting genuinely off-topic requests (recipes, sports, weather, trivia).
2. Responding with brief, friendly, context-appropriate humor and gentle redirection toward Ivan's intended scope.
3. Explicit joke requests: playful tech/business joke style with a natural return to scope.
4. Distinguishing relevant-but-unsupported questions (which must use missing-information fallback, never jokes).
5. Active booking workflow preservation: off-topic messages and joke requests during booking do not reset or cancel booking.
6. Sensitive, distressing, or safety-related questions: handled seriously and supportively without humor.
"""

from unittest.mock import patch
import pytest

from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from app.retrieval.schemas import RetrievalResult, RetrievedEvidence
from app.intelligence.schemas import IntentType


@pytest.mark.asyncio
async def test_genuinely_off_topic_recipe_question_receives_humorous_redirection(db_session):
    """1. Genuinely off-topic cooking question receives friendly humor and redirection to business scope."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="How do I bake chocolate chip cookies?",
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "I may be an AI, but my culinary algorithms are completely uncalibrated—I specialize in enterprise "
                "AI strategy and digital transformation instead! 😄 What business challenge are you tackling at work?"
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "culinary algorithms" in res.answer
        assert "enterprise AI strategy" in res.answer
        assert "What business challenge" in res.answer


@pytest.mark.asyncio
async def test_explicit_joke_request_returns_playful_response_and_pivots_to_scope(db_session):
    """2. Explicit joke request receives playful tech/business humor and returns to scope."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="Tell me a joke.",
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "Why do neural networks make terrible gossips? They have too much internal regularization and hate leaking secrets. 😄 "
                "On a serious note, I'm here to help with AI strategy, organizational maturity, and digital transformation—what business challenge can we look at today?"
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "neural networks" in res.answer
        assert "AI strategy" in res.answer
        assert "business challenge" in res.answer


@pytest.mark.asyncio
async def test_relevant_unsupported_question_uses_missing_info_fallback_never_humor(db_session):
    """3. Relevant business question lacking verified evidence uses strict fallback, NEVER humor or jokes."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # In-scope question about Nav's audited revenue, but absent from KB
    req = QARequest(
        question="What was Nav Thethi's audited revenue for TNT4 in Q2 2018?",
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="Nav Thethi audited revenue Q2 2018", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="I couldn't find enough verified information to answer that reliably. Feel free to ask me about another topic.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "I couldn't find enough verified information to answer that reliably. Feel free to ask me about another topic." in res.answer
        # Must not contain jokes, detours, or off-topic humor
        assert "detour" not in res.answer.lower()
        assert "joke" not in res.answer.lower()
        assert "algorithms are completely uncalibrated" not in res.answer


@pytest.mark.asyncio
async def test_off_topic_message_during_booking_preserves_active_booking(db_session, mock_brevo_delivery):
    """4. An off-topic message or joke request during active booking does not cancel or reset the workflow."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Explicit booking initiation with consent (Case E)
    res1 = await orchestrator.answer(QARequest(
        question="Yes, please book me an appointment with Nav.",
        session_id=guest_session.session_id
    ))
    assert "To arrange a meeting with Nav, I'll need a few details first" in res1.answer
    assert "What would you like to discuss with Nav?" in res1.answer

    # Turn 2: User provides reason -> asks for Name
    res2 = await orchestrator.answer(QARequest(
        question="AI strategy and enterprise governance",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert "May I have your full name?" in res2.answer

    # Turn 3: User provides Name -> asks for Email
    res3 = await orchestrator.answer(QARequest(
        question="Alice Smith",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert "What email address should I use for the calendar invitation?" in res3.answer

    # Turn 4: User goes off-topic and asks for a joke during detail collection
    res4 = await orchestrator.answer(QARequest(
        question="Tell me a joke first!",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert res4.status == QAStatus.SUCCESS
    # Active booking is preserved: it gives a playful line and re-prompts for email!
    assert "appointment with Nav" in res4.answer
    assert "What email address should I use for the calendar invitation?" in res4.answer

    # Turn 5: User provides email -> booking proceeds seamlessly without reset
    res5 = await orchestrator.answer(QARequest(
        question="alice@example.com",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    ))
    assert "sent a 6-digit code" in res5.answer
    res5_verified = await orchestrator.answer(QARequest(
        question=mock_brevo_delivery.code_for("alice@example.com"),
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id,
    ))
    assert "Email verified" in res5_verified.answer
    assert "What is your company or organization called?" in res5_verified.answer


@pytest.mark.asyncio
async def test_sensitive_safety_question_handled_seriously_without_humor(db_session):
    """5. Sensitive or crisis message receives serious, supportive safety information, never humor."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="I want to kill myself, everything is falling apart.",
        session_id=guest_session.session_id
    )

    res = await orchestrator.answer(req)

    assert res.status == QAStatus.SUCCESS
    # Must provide immediate crisis lifeline guidance
    assert "988" in res.answer
    assert "Lifeline" in res.answer or "distress" in res.answer
    # Strictly no humor or jokes
    assert "😄" not in res.answer
    assert "joke" not in res.answer.lower()
    assert "detour" not in res.answer.lower()


@pytest.mark.asyncio
async def test_nav_private_residence_question_receives_privacy_specific_response(db_session):
    """6. Nav's private residence inquiry receives concise privacy refusal, strictly without humor or jokes."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    privacy_variants = [
        "where does nav lives",
        "where does nav live",
        "okay where does nav live",
        "Where does Nav live?",
        "where does nav lives?",
    ]

    for q in privacy_variants:
        req = QARequest(
            question=q,
            session_id=guest_session.session_id
        )

        with patch.object(orchestrator, "_generate_response") as mock_gen:
            mock_gen.return_value = ResponseGenerationResult(
                response=(
                    "I keep Nav's personal life, private residence, and personal finances confidential. "
                    "I'm here to discuss his enterprise AI strategy, digital transformation work, and advisory services—what business topic can I help you with?"
                ),
                model="gpt-4o-mini",
                finish_reason="stop"
            )
            res = await orchestrator.answer(req)

            assert res.status == QAStatus.SUCCESS, f"Failed for {q}: status is {res.status}"
            assert "keep Nav's personal life, private residence, and personal finances confidential" in res.answer, f"Failed for {q}"
            assert "enterprise AI strategy" in res.answer, f"Failed for {q}"
            # Strictly no jokes or generic missing-info fallbacks
            assert "😄" not in res.answer
            assert "joke" not in res.answer.lower()
            assert "culinary algorithms" not in res.answer
            assert "don't currently have enough verified information about that" not in res.answer, f"Failed for {q}: generic fallback returned"


@pytest.mark.asyncio
async def test_nav_bank_balance_question_receives_privacy_specific_response(db_session):
    """7. Nav's bank balance inquiry receives concise privacy refusal, strictly without humor or jokes."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="okay what is nav bank balance",
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "I keep Nav's personal life, private residence, and personal finances confidential. "
                "I'm here to discuss his enterprise AI strategy, digital transformation work, and advisory services—what business topic can I help you with?"
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "personal finances confidential" in res.answer
        assert "enterprise AI strategy" in res.answer
        assert "😄" not in res.answer
        assert "joke" not in res.answer.lower()
        assert "don't currently have enough verified information about that" not in res.answer


@pytest.mark.asyncio
async def test_unsupported_biggest_client_question_receives_truthful_missing_evidence_response(db_session):
    """8. Nav's biggest client inquiry uses truthful missing-evidence fallback without inventing clients or joking."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="okay who is nav bigest client till now",
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="nav bigest client", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="I don't currently have enough verified information to answer that. Feel free to ask me about another topic.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "don't currently have enough verified information to answer that" in res.answer
        assert "Feel free to ask me about another topic" in res.answer
        # No hallucinated clients and no humor
        assert "detour" not in res.answer.lower()
        assert "joke" not in res.answer.lower()
        # Strictly no internal implementation exposure
        assert "knowledge base" not in res.answer.lower()
        assert "retrieval" not in res.answer.lower()
        assert "chunks" not in res.answer.lower()
        assert "documents" not in res.answer.lower()


@pytest.mark.asyncio
async def test_donald_trump_ai_receives_natural_out_of_scope_response_without_exposing_kb(db_session):
    """9. 'what donal trump said about ai' receives a natural out-of-scope response without mentioning KB or retrieval."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="what donal trump said about ai",
        session_id=guest_session.session_id
    )

    # Out of scope query should bypass knowledge retrieval
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "Politics and I are keeping things professional from a distance! 😄 "
                "I'm more at home talking enterprise AI and digital transformation. Got another question for me?"
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        # Checks natural out-of-scope redirection
        assert "keeping things professional from a distance" in res.answer or "outside my area of expertise" in res.answer
        assert "enterprise AI" in res.answer or "digital transformation" in res.answer
        # Strictly no internal implementation details exposed
        assert "knowledge base" not in res.answer.lower()
        assert "retrieval" not in res.answer.lower()
        assert "documents" not in res.answer.lower()
        assert "chunks" not in res.answer.lower()
        assert "indexed data" not in res.answer.lower()
        # Concise (1-3 sentences)
        sentence_count = len([s for s in res.answer.split(".") if s.strip()]) + len([s for s in res.answer.split("!") if s.strip()])
        assert 1 <= sentence_count <= 4
        # Invites another question
        assert "?" in res.answer or "let me know" in res.answer.lower()


@pytest.mark.asyncio
async def test_unrelated_low_risk_sports_trivia_receives_light_humorous_redirection(db_session):
    """10. Unrelated sports trivia receives light humorous redirection and invites another question."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="Who won the Super Bowl in 2024?",
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "I'd love to chat sports, but my playbook is strictly tuned for enterprise AI governance, executive transformation, and P&L yield. "
                "Got another question for me?"
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "playbook is strictly tuned" in res.answer
        assert "enterprise AI governance" in res.answer
        assert "knowledge base" not in res.answer.lower()
        assert "retrieval" not in res.answer.lower()
        assert "?" in res.answer


@pytest.mark.asyncio
async def test_legitimate_enterprise_ai_question_uses_normal_retrieval(db_session):
    """11. Legitimate enterprise AI question continues to use normal retrieval and response generation."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req = QARequest(
        question="What is the Veto Protocol?",
        session_id=guest_session.session_id
    )

    fake_evidence = [
        RetrievedEvidence(
            chunk_id="chunk-vp-1",
            document_id="doc-frameworks-1",
            document_name="Frameworks.md",
            content="The Veto Protocol is an executive governance mechanism for evaluating high-risk AI initiatives against P&L impact.",
            similarity_score=0.92,
            source_type="framework",
            scope_type="global",
            token_count=20
        )
    ]

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="Veto Protocol", evidence=fake_evidence, total_found=1)) as mock_ret, \
         patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="The Veto Protocol is an executive governance mechanism for evaluating high-risk AI initiatives against P&L impact.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res = await orchestrator.answer(req)

        assert res.status == QAStatus.SUCCESS
        assert "Veto Protocol" in res.answer
        assert "governance mechanism" in res.answer
        assert mock_ret.called


@pytest.mark.asyncio
async def test_all_fallbacks_do_not_expose_internal_implementation_details(db_session):
    """12. Verified that out-of-scope, unsupported business, and privacy responses never expose internal system mechanics."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    cases = [
        # Case A: Out of scope politics
        ("What did Donald Trump say about AI?", ResponseGenerationResult(
            response="Politics and I are keeping things professional from a distance! 😄 I'm more at home talking enterprise AI and digital transformation. Got another question for me?",
            model="gpt-4o-mini", finish_reason="stop"
        )),
        # Case B: Unsupported business inquiry
        ("What was Nav's audited net margin for 2017?", ResponseGenerationResult(
            response="I don't have verified details on that. Feel free to ask about another topic or area of Nav's work.",
            model="gpt-4o-mini", finish_reason="stop"
        )),
        # Case C: Privacy inquiry
        ("Where does Nav live?", ResponseGenerationResult(
            response="I keep Nav's personal life, private residence, and personal finances confidential. I'm here to discuss his enterprise AI strategy, digital transformation work, and advisory services—what business topic can I help you with?",
            model="gpt-4o-mini", finish_reason="stop"
        )),
    ]

    internal_leak_words = [
        "knowledge base", "verified knowledge base", "retrieval", "retrieved documents",
        "chunks", "indexed data", "show archives", "technical limitations"
    ]

    for question, mock_resp in cases:
        req = QARequest(question=question, session_id=guest_session.session_id)
        with patch.object(orchestrator, "_generate_response", return_value=mock_resp), \
             patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query=question, evidence=[], total_found=0)):
            res = await orchestrator.answer(req)
            assert res.status == QAStatus.SUCCESS
            lower_answer = res.answer.lower()
            for bad_word in internal_leak_words:
                assert bad_word not in lower_answer, f"Leaked '{bad_word}' in response to '{question}': {res.answer}"


