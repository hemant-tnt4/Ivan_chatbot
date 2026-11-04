"""Multi-turn conversation tests for follow-up question policy, loop prevention, and context retention."""

import uuid
from unittest.mock import AsyncMock, patch
import pytest

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.db.models import ConversationModel, GuestSessionModel
from app.intelligence.schemas import IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from app.retrieval.schemas import RetrievalResult, RetrievedEvidence


@pytest.fixture
def mock_retrieval_evidence_factory():
    def _factory(content="The Strategic Maturity Assessment Framework (SMAF) evaluates organizations.", doc_name="SMAF Overview"):
        return [
            RetrievedEvidence(
                chunk_id=str(uuid.uuid4()),
                document_id=str(uuid.uuid4()),
                document_name=doc_name,
                content=content,
                source_type="FACTUAL",
                scope_type="shared",
                token_count=40,
                similarity_score=0.92
            )
        ]
    return _factory


@pytest.mark.asyncio
async def test_scenario_1_simple_factual_question_no_followup(db_session, mock_retrieval_evidence_factory):
    """Scenario 1: Simple factual question is answered directly without appending a follow-up question."""
    orchestrator = ConversationQAOrchestrator(db_session)
    evidence = mock_retrieval_evidence_factory(
        content="Nav Thethi is an enterprise advisor and the founder of TNT4 Inc."
    )
    request = QARequest(question="Who is Nav Thethi?")

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="Nav Thethi", evidence=evidence, total_found=1)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="Nav Thethi is an enterprise AI advisor and the founder of TNT4 Inc.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert "Nav Thethi" in response.answer
        assert "?" not in response.answer
        assert not any(phrase in response.answer for phrase in ["Would you like", "What would you like", "Can you tell me"])


@pytest.mark.asyncio
async def test_scenario_2_conceptual_question_explains_and_stops(db_session, mock_retrieval_evidence_factory):
    """Scenario 2: Conceptual question explains the requested concept and stops."""
    orchestrator = ConversationQAOrchestrator(db_session)
    evidence = mock_retrieval_evidence_factory(
        content="ROI measures financial return relative to cost to evaluate investment value."
    )
    request = QARequest(question="What is ROI?")

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="ROI", evidence=evidence, total_found=1)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="ROI (Return on Investment) measures the financial return of an investment relative to its cost.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert "Return on Investment" in response.answer
        assert "?" not in response.answer


@pytest.mark.asyncio
async def test_scenario_3_followup_request_expands_without_restarting(db_session, mock_retrieval_evidence_factory):
    """Scenario 3: User asks for more detail on previous topic, expanding without restarting previous explanation."""
    orchestrator = ConversationQAOrchestrator(db_session)
    evidence = mock_retrieval_evidence_factory(
        content="ROI is calculated by evaluating net returns relative to capital expenditure across defined time horizons."
    )
    
    guest_session = await orchestrator.guest_session_service.resolve(None)
    context = await orchestrator.conversation_service.create_conversation(
        session_id=guest_session.session_id,
        owner_session_hash=guest_session.token_hash
    )
    await orchestrator.conversation_service.append_message(context.conversation_id, MessageRole.USER, "What is ROI?")
    await orchestrator.conversation_service.append_message(
        context.conversation_id,
        MessageRole.ASSISTANT,
        "ROI measures the financial return of an investment relative to its cost."
    )

    request = QARequest(
        question="How is it calculated?",
        conversation_id=context.conversation_id,
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="ROI calculation", evidence=evidence, total_found=1)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="It is evaluated by comparing net gains from an initiative against the total implementation cost over time.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert "net gains" in response.answer
        # Did not repeat initial definition "ROI measures the financial return..." verbatim
        assert not response.answer.startswith("ROI (Return on Investment) measures the financial return")


@pytest.mark.asyncio
async def test_scenario_4_clarification_required_asks_one_focused_question(db_session):
    """Scenario 4: When a request is genuinely ambiguous, Ivan asks one focused question."""
    orchestrator = ConversationQAOrchestrator(db_session)
    request = QARequest(question="Can you help me with this?")

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="I can help. What specific challenge or initiative are you looking to evaluate?",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        # Exactly one focused question asked, not a questionnaire
        assert response.answer.count("?") == 1
        assert "What specific challenge" in response.answer


@pytest.mark.asyncio
async def test_scenario_5_already_provided_information_not_reasked(db_session):
    """Scenario 5: User already provided company or name; Ivan does not ask for it again."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    
    # User memory stores company
    await orchestrator.user_memory_service.remember_facts(
        guest_session.token_hash,
        {"company": "Acme Global", "name": "Alice"}
    )

    request = QARequest(
        question="What company do I work for?",
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="You work for Acme Global.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert "Acme Global" in response.answer
        assert "What is your company" not in response.answer


@pytest.mark.asyncio
async def test_scenario_6_repeated_clarification_does_not_repeat_question(db_session):
    """Scenario 6: Ivan does not repeat the same question after the user has answered it."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Ivan asked for clarification
    context = await orchestrator.conversation_service.create_conversation(
        session_id=guest_session.session_id,
        owner_session_hash=guest_session.token_hash
    )
    await orchestrator.conversation_service.append_message(context.conversation_id, MessageRole.USER, "We need help.")
    await orchestrator.conversation_service.append_message(
        context.conversation_id,
        MessageRole.ASSISTANT,
        "What specific operational bottleneck are you looking to address?"
    )

    # Turn 2: User provides the answer
    request = QARequest(
        question="We want to reduce our customer support escalation cycle times.",
        conversation_id=context.conversation_id,
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="Understood. To reduce support escalation cycles, start by establishing clear authority boundaries for automated triage.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        # Does not re-ask "What specific operational bottleneck are you looking to address?"
        assert "What specific operational bottleneck" not in response.answer


@pytest.mark.asyncio
async def test_scenario_7_topic_change_follows_cleanly_without_dragging(db_session, mock_retrieval_evidence_factory):
    """Scenario 7: When user changes topic from ROI to SMAF, Ivan answers SMAF without dragging ROI forward."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    context = await orchestrator.conversation_service.create_conversation(
        session_id=guest_session.session_id,
        owner_session_hash=guest_session.token_hash
    )
    # Previous turn was ROI
    await orchestrator.conversation_service.append_message(context.conversation_id, MessageRole.USER, "What is ROI?")
    await orchestrator.conversation_service.append_message(
        context.conversation_id,
        MessageRole.ASSISTANT,
        "ROI measures financial returns relative to costs."
    )

    # User changes topic to SMAF
    evidence = mock_retrieval_evidence_factory(
        content="SMAF is a diagnostic framework evaluating enterprise maturity across digital transformation and AI."
    )
    request = QARequest(
        question="What is SMAF?",
        conversation_id=context.conversation_id,
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="SMAF", evidence=evidence, total_found=1)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="SMAF is a diagnostic framework that evaluates maturity across digital transformation and AI to identify bottlenecks.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert "SMAF" in response.answer
        # No ROI dragging or closing questions
        assert "ROI" not in response.answer
        assert not any(phrase in response.answer for phrase in ["Would you like to know more", "What would you like to explore"])


@pytest.mark.asyncio
async def test_scenario_8_appointment_booking_collects_in_order(db_session, mock_brevo_delivery):
    """Scenario 8: Appointment booking collects required information in established order: Reason, Name, Email, Company, Phone."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    # Turn 1: Start booking with consent (Case E) - explains purpose and asks for Reason/Issue first
    req1 = QARequest(
        question="Yes, please book me an appointment with Nav.",
        session_id=guest_session.session_id
    )
    res1 = await orchestrator.answer(req1)

    assert res1.status == QAStatus.SUCCESS
    assert "To arrange a meeting with Nav, I'll need a few details first" in res1.answer
    assert "What would you like to discuss with Nav?" in res1.answer

    # Turn 2: Provide Reason/Issue -> Progresses to Name
    req2 = QARequest(
        question="We want to discuss our enterprise AI governance.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    )
    res2 = await orchestrator.answer(req2)

    assert res2.status == QAStatus.SUCCESS
    assert "May I have your full name?" in res2.answer

    # Turn 3: Provide Name -> Progresses to Email
    req3 = QARequest(
        question="My name is Alice Smith.",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    )
    res3 = await orchestrator.answer(req3)

    assert res3.status == QAStatus.SUCCESS
    assert "What email address should I use" in res3.answer

    # Turn 4: Provide Email -> Progresses to Company
    req4 = QARequest(
        question="alice@example.com",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    )
    res4 = await orchestrator.answer(req4)

    assert res4.status == QAStatus.SUCCESS
    assert "What is your company or organization called?" in res4.answer

    # Turn 5: Provide Company -> Progresses to Phone
    req5 = QARequest(
        question="Acme Corp",
        conversation_id=res1.conversation_id,
        session_id=guest_session.session_id
    )
    res5 = await orchestrator.answer(req5)

    assert res5.status == QAStatus.SUCCESS
    assert "What phone number can Nav use to reach you?" in res5.answer


@pytest.mark.asyncio
async def test_scenario_9_completed_workflow_does_not_continue_booking_questions(db_session):
    """Scenario 9: Once booking is confirmed, subsequent non-booking questions are answered without booking prompts."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    context = await orchestrator.conversation_service.create_conversation(
        session_id=guest_session.session_id,
        owner_session_hash=guest_session.token_hash
    )

    # Non-booking query
    request = QARequest(
        question="What is the Veto Protocol?",
        conversation_id=context.conversation_id,
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="Veto Protocol", evidence=[], total_found=0)), \
         patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="The Veto Protocol is a TNT4 governance standard ensuring human oversight on critical AI decisions.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert "Veto Protocol" in response.answer
        # No booking questions asked
        assert "appointment" not in response.answer.lower()
        assert "full name" not in response.answer.lower()


def test_scenario_10_conversation_context_available_to_prompt_builder():
    """Scenario 10: Verify previous messages are properly supplied to ResponsePromptBuilder up to message limit."""
    canonical_prompt = PromptLoader().load()
    builder = ResponsePromptBuilder(ivan_prompt=canonical_prompt)

    messages = [
        Message(id=f"m{i}", conversation_id="c1", role=MessageRole.USER if i % 2 == 1 else MessageRole.ASSISTANT,
                content=f"Turn message {i}", created_at="2024-01-01T00:00:00")
        for i in range(1, 9)
    ]
    context = ConversationContext(
        conversation_id="c1",
        session_id="s1",
        recent_messages=messages
    )
    request = ResponseGenerationRequest(
        current_user_message="Next question",
        conversation_context=context
    )
    llm_messages = builder.build(request)

    assert len(llm_messages) == 10
    all_contents = [m.content for m in llm_messages]
    assert "Next question" in llm_messages[-1].content
    # All recent messages are present in the native message roles
    for i in range(1, 9):
        assert any(f"Turn message {i}" in c for c in all_contents)


@pytest.mark.asyncio
async def test_scenario_11_definition_streak_triggers_consultative_leading(db_session, mock_retrieval_evidence_factory):
    """Scenario 11: After multiple definition questions, Ivan leads the conversation by asking what problem they are solving."""
    orchestrator = ConversationQAOrchestrator(db_session)
    evidence = mock_retrieval_evidence_factory(
        content="CAC (Customer Acquisition Cost) measures total sales and marketing cost divided by customers acquired."
    )

    guest_session = await orchestrator.guest_session_service.resolve(None)
    context = await orchestrator.conversation_service.create_conversation(
        session_id=guest_session.session_id,
        owner_session_hash=guest_session.token_hash
    )
    # Turn 1: Definition
    await orchestrator.conversation_service.append_message(context.conversation_id, MessageRole.USER, "What is ROI?")
    await orchestrator.conversation_service.append_message(
        context.conversation_id,
        MessageRole.ASSISTANT,
        "ROI measures the financial return of an investment relative to its cost."
    )

    # Turn 2: Second definition inquiry
    request = QARequest(
        question="What is CAC?",
        conversation_id=context.conversation_id,
        session_id=guest_session.session_id
    )

    captured_prompt_messages = []

    async def fake_generate(gen_req):
        nonlocal captured_prompt_messages
        builder = ResponsePromptBuilder(PromptLoader().load())
        captured_prompt_messages = builder.build(gen_req)
        return ResponseGenerationResult(
            response=(
                "CAC (Customer Acquisition Cost) is the total sales and marketing spend required to acquire a new customer. "
                "I can explain Nav's frameworks and practices much better if you share with me the problem that you're trying to solve, "
                "so can I ask, what problem are you solving today?"
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="CAC", evidence=evidence, total_found=1)), \
         patch.object(orchestrator.response_generator, "generate", side_effect=fake_generate), \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        assert "what problem are you solving today" in response.answer.lower()

        # Verify that prompt builder was passed the streak and consultative leading directive
        user_prompt_text = captured_prompt_messages[-1].content
        assert "Consultative Leading Directive (Informational Streak Detected)" in user_prompt_text
        assert "what problem" in user_prompt_text.lower()
        assert "solve" in user_prompt_text.lower()


@pytest.mark.asyncio
async def test_scenario_12_repeated_definition_after_pivot_asks_again(db_session, mock_retrieval_evidence_factory):
    """Scenario 12: If user continues asking definitions after pivot was asked, Ivan asks 'so can I ask again'."""
    orchestrator = ConversationQAOrchestrator(db_session)
    evidence = mock_retrieval_evidence_factory(
        content="RAG (Retrieval-Augmented Generation) optimizes LLM output using referenced authoritative knowledge."
    )

    guest_session = await orchestrator.guest_session_service.resolve(None)
    context = await orchestrator.conversation_service.create_conversation(
        session_id=guest_session.session_id,
        owner_session_hash=guest_session.token_hash
    )
    # Turn 1
    await orchestrator.conversation_service.append_message(context.conversation_id, MessageRole.USER, "What is ROI?")
    await orchestrator.conversation_service.append_message(context.conversation_id, MessageRole.ASSISTANT, "ROI measures return on investment.")
    # Turn 2
    await orchestrator.conversation_service.append_message(context.conversation_id, MessageRole.USER, "What is CAC?")
    await orchestrator.conversation_service.append_message(
        context.conversation_id,
        MessageRole.ASSISTANT,
        "CAC is customer acquisition cost. What problem are you solving today?"
    )

    # Set metadata indicating pivot was already asked
    context.metadata["consecutive_definition_count"] = 2
    context.metadata["has_asked_problem_pivot"] = True
    await orchestrator.conversation_service.update_conversation_metadata(context.conversation_id, context.metadata)

    # Turn 3: 3rd definition question
    request = QARequest(
        question="What is RAG?",
        conversation_id=context.conversation_id,
        session_id=guest_session.session_id
    )

    captured_prompt_messages = []

    async def fake_generate(gen_req):
        nonlocal captured_prompt_messages
        builder = ResponsePromptBuilder(PromptLoader().load())
        captured_prompt_messages = builder.build(gen_req)
        return ResponseGenerationResult(
            response=(
                "RAG retrieves verified data before generation. "
                "I can explain Nav's frameworks and practices better if you share with me your problem that you're trying to solve, "
                "so can I ask again, what problem are you solving today?"
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )

    with patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="RAG", evidence=evidence, total_found=1)), \
         patch.object(orchestrator.response_generator, "generate", side_effect=fake_generate), \
         patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        response = await orchestrator.answer(request)

        assert response.status == QAStatus.SUCCESS
        user_prompt_text = captured_prompt_messages[-1].content
        assert "Consultative Leading Directive (Ongoing Informational / Lookup Inquiries)" in user_prompt_text
        assert "what problem" in user_prompt_text.lower()


@pytest.mark.asyncio
async def test_scenario_13_problem_disclosure_resets_definition_streak(db_session):
    """Scenario 13: When user introduces an organizational problem, streak resets."""
    orchestrator = ConversationQAOrchestrator(db_session)
    conv_metadata = {
        "consecutive_definition_count": 3,
        "has_asked_problem_pivot": True
    }
    streak = orchestrator._evaluate_definition_streak(
        question="Our teams are working in silos and we are not seeing business outcomes.",
        conversation_context=None,
        conv_metadata=conv_metadata,
        is_org_business_problem=True,
        has_active_booking=False
    )
    assert streak == 0
    assert conv_metadata["consecutive_definition_count"] == 0
    assert conv_metadata["has_asked_problem_pivot"] is False


@pytest.mark.asyncio
async def test_scenario_14_user_transcript_multiturn_streak_and_context(db_session):
    """Scenario 14: Verifies the exact sequence of 7 user messages from live chat maintains streak and prompts consultative leading in context."""
    orchestrator = ConversationQAOrchestrator(db_session)
    user_queries = [
        "what is Smaf",
        "okay what Fomo",
        "okay what is the process of filling assessmnet",
        "is nav also do a podacst",
        "okay what is his recent podcast",
        "okay what about the maturity code",
        "i am asking about the maturity code podacst"
    ]
    conv_metadata = {}
    streak = 0
    for q in user_queries:
        streak = orchestrator._evaluate_definition_streak(
            question=q,
            conversation_context=None,
            conv_metadata=conv_metadata,
            is_org_business_problem=False,
            has_active_booking=False
        )
    assert streak == 7
    assert conv_metadata["consecutive_definition_count"] == 7

    # When fed to ResponsePromptBuilder, verify it triggers contextual consultative leading
    builder = ResponsePromptBuilder(PromptLoader().load())
    req = ResponseGenerationRequest(
        current_user_message="i am asking about the maturity code podacst",
        conversation_context=ConversationContext(
            conversation_id="conv-7",
            session_id="sess-7",
            metadata=conv_metadata
        )
    )
    llm_messages = builder.build(req)
    user_prompt_content = llm_messages[-1].content
    assert "Consultative Leading Directive (Informational Streak Detected)" in user_prompt_content
    assert "what problem" in user_prompt_content.lower()
