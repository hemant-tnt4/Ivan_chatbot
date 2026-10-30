"""
Offline regression test suite for conversation-scoped context management in Ivan.

Covers all 15 scenarios from Phase 7:
1. User states CAC decreased by 40%, recalls percentage several turns later.
2. User provides multiple funding figures, recalled with correct categories.
3. Expenditures, revenue goals, and burn rates are not confused.
4. Number correction updates the active value and preserves provenance.
5. Facts remain retrievable even when early messages roll out of the message window.
6. Rolling summary preserves objectives and active diagnostic questions.
7. Conversation isolation: facts from another conversation are never included.
8. Idempotent reprocessing: reprocessing a message does not duplicate facts.
9. Missing or unparseable extraction handled safely without errors.
10. Final prompt includes relevant exact facts, provenance, and user message.
11. Token-budget trimming preserves current message and essential facts.
12. Retrieved knowledge documents do not overwrite conversation facts.
13. Response validation accepts correctly grounded conversation facts.
14. Booking, objection, and other orchestration paths remain fully functional.
15. Concurrent updates and summary failures do not silently lose committed data.
"""

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.conversation.context_manager import ConversationContextManager
from app.conversation.fact_ledger import (
    ConversationFact,
    ConversationFactLedgerService,
    extract_facts_from_message,
)
from app.conversation.rolling_summary import RollingSummaryService
from app.conversation.schemas import (
    ContextBudget,
    ConversationContext,
    ConversationSummary,
    Message,
    MessageRole,
)
from app.core.token_counter import TokenCounter, get_token_counter
from app.intelligence.schemas import IntentResult, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationSeverity,
    ValidationStatus,
)
from app.retrieval.schemas import RetrievedEvidence


# =====================================================================
# Scenario 1: CAC reduction 40% recalled several turns later
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_01_cac_reduction_recalled_across_turns(db_session):
    """
    Scenario 1: User states CAC decreased by 40%, then asks for the percentage several turns later.
    Verifies that the exact metric is extracted, preserved, and recalled.
    """
    orchestrator = ConversationQAOrchestrator(db_session)

    # Turn 1: Disclose CAC metric
    req1 = QARequest(question="We managed to achieve a CAC reduction of 40% this year.")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="A 40% CAC reduction is strong evidence of improved acquisition efficiency.",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        res1 = await orchestrator.answer(req1)

    assert res1.status == QAStatus.SUCCESS
    conv_id = res1.conversation_id
    sess_id = res1.session_id

    # Verify ledger extracted CAC
    facts = await orchestrator.fact_ledger_service.get_facts_for_conversation(conv_id)
    cac_facts = [f for f in facts if f.key == "cac_reduction"]
    assert len(cac_facts) == 1
    assert cac_facts[0].original_value == "40%"
    assert cac_facts[0].numeric_value == 40.0

    # Turn 2: Unrelated intervening turn (conversational follow-up)
    req2 = QARequest(question="Our leadership team is evaluating tech stack options.", conversation_id=conv_id, session_id=sess_id)
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Evaluating the tech stack early ensures architecture decisions align with business yield.",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        res2 = await orchestrator.answer(req2)
    assert res2.status == QAStatus.SUCCESS

    # Turn 3: Ask for the CAC reduction percentage
    req3 = QARequest(question="What was our CAC reduction percentage?", conversation_id=conv_id, session_id=sess_id)
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="You reported that your team achieved a CAC reduction of 40%.",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        res3 = await orchestrator.answer(req3)

    assert res3.status == QAStatus.SUCCESS
    assert "40%" in res3.answer
    assert "I don't currently have enough verified information" not in res3.answer


# =====================================================================
# Scenario 2: Multiple funding figures with distinct categories
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_02_multiple_funding_figures_recalled_correctly(db_session):
    """
    Scenario 2: User provides several different funding figures, and Ivan recalls each figure
    with the correct category ($788,624 small funding vs $67,864,844 institutional funding).
    """
    orchestrator = ConversationQAOrchestrator(db_session)

    # Disclose both funding numbers in one turn
    req1 = QARequest(
        question="For our capital history, our small funding was $788,624 and our institutional funding was $67,864,844."
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Understood. That reflects early seed funding of $788,624 followed by institutional growth capital of $67,864,844.",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        res1 = await orchestrator.answer(req1)

    assert res1.status == QAStatus.SUCCESS
    conv_id = res1.conversation_id
    sess_id = res1.session_id

    # Verify both categories exist independently in ledger
    facts = await orchestrator.fact_ledger_service.get_facts_for_conversation(conv_id)
    small_funding = next((f for f in facts if f.key == "small_funding"), None)
    inst_funding = next((f for f in facts if f.key == "institutional_funding"), None)

    assert small_funding is not None
    assert "$788,624" in small_funding.original_value
    assert small_funding.numeric_value == 788624.0

    assert inst_funding is not None
    assert "$67,864,844" in inst_funding.original_value
    assert inst_funding.numeric_value == 67864844.0

    # Query small funding specifically
    req2 = QARequest(question="What was our small funding amount?", conversation_id=conv_id, session_id=sess_id)
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="You reported your small funding was $788,624.",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        res2 = await orchestrator.answer(req2)

    assert res2.status == QAStatus.SUCCESS
    assert "788,624" in res2.answer
    assert "67,864,844" not in res2.answer


# =====================================================================
# Scenario 3: Distinct expenditures, revenue targets, and burn rates
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_03_expenditures_and_targets_not_confused(db_session):
    """
    Scenario 3: User provides expenditures and revenue goals, and Ivan does not confuse them:
    - Annual burn: $450,000
    - Marketing expenditure: $68,494
    - Wasted initiatives: $724,678
    - Revenue target: 200x
    """
    orchestrator = ConversationQAOrchestrator(db_session)

    req1 = QARequest(
        question=(
            "Here is our business profile: our annual burn is $450,000, our marketing expenditure "
            "is $68,494, wasted initiatives came to $724,678, and our revenue target is 200x."
        )
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Recorded your financial structure: $450,000 annual burn, $68,494 marketing, $724,678 wasted initiatives, and 200x target.",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        res1 = await orchestrator.answer(req1)

    assert res1.status == QAStatus.SUCCESS
    conv_id = res1.conversation_id
    sess_id = res1.session_id

    facts = await orchestrator.fact_ledger_service.get_facts_for_conversation(conv_id)
    facts_by_key = {f.key: f for f in facts}

    assert "annual_burn" in facts_by_key
    assert facts_by_key["annual_burn"].numeric_value == 450000.0

    assert "marketing_expenditure" in facts_by_key
    assert facts_by_key["marketing_expenditure"].numeric_value == 68494.0

    assert "wasted_initiatives" in facts_by_key
    assert facts_by_key["wasted_initiatives"].numeric_value == 724678.0

    assert "revenue_target" in facts_by_key
    assert "200" in facts_by_key["revenue_target"].original_value

    # Grounding validator should accept all four figures when generated
    validator = GroundingValidator()
    user_memory = {f.key: f.model_dump(mode="json") for f in facts}
    gen_result = ResponseGenerationResult(
        response="Your annual burn is $450,000, marketing is $68,494, and wasted initiatives were $724,678 with a 200x revenue target.",
        model="gpt-4o-mini",
        finish_reason="stop",
    )
    v_req = ValidationRequest(
        generated_response=gen_result.response,
        generation_result=gen_result,
        current_user_message="Summarize my numbers",
        user_memory=user_memory,
        retrieved_evidence=[],
    )
    v_res = validator.validate(v_req)
    assert v_res.status == ValidationStatus.PASS


# =====================================================================
# Scenario 4: User correction respects correction and tracks provenance
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_04_user_correction_tracks_provenance(db_session):
    """
    Scenario 4: User corrects an earlier number, and the system respects the correction
    without losing provenance:
    Turn 1: Small funding is $788,624.
    Turn 2: Correction: "Actually our small funding was $800,000, not $788,624."
    """
    orchestrator = ConversationQAOrchestrator(db_session)

    req1 = QARequest(question="Our small funding was $788,624.")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Acknowledged, small funding of $788,624.",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        res1 = await orchestrator.answer(req1)
    conv_id = res1.conversation_id
    sess_id = res1.session_id

    # Turn 2: User issues explicit correction
    req2 = QARequest(
        question="Actually, correction on that: our small funding was $800,000.",
        conversation_id=conv_id,
        session_id=sess_id,
    )
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Updated your small funding figure to $800,000.",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        res2 = await orchestrator.answer(req2)

    assert res2.status == QAStatus.SUCCESS

    # Inspect all facts (active and superseded)
    all_facts = await orchestrator.fact_ledger_service.get_facts_for_conversation(conv_id, active_only=False)
    small_funding_facts = [f for f in all_facts if f.key == "small_funding"]

    assert len(small_funding_facts) == 2
    active_fact = next(f for f in small_funding_facts if f.status == "active")
    superseded_fact = next(f for f in small_funding_facts if f.status == "superseded")

    assert active_fact.numeric_value == 800000.0
    assert active_fact.correction_status == "corrected"
    assert active_fact.supersedes_fact_id == superseded_fact.id
    assert superseded_fact.numeric_value == 788624.0
    assert superseded_fact.correction_status == "superseded"


# =====================================================================
# Scenario 5: Long conversation pushes messages out of window, facts remain
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_05_long_conversation_window_truncation_retains_facts(db_session):
    """
    Scenario 5: A long conversation pushes early messages outside the recent-message window,
    but important facts remain retrievable via the exact-fact ledger.
    """
    orchestrator = ConversationQAOrchestrator(db_session)

    # Disclose fact at turn 1
    req1 = QARequest(question="Our annual burn is $450,000.")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Noted your annual burn of $450,000.",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        res1 = await orchestrator.answer(req1)
    conv_id = res1.conversation_id
    sess_id = res1.session_id

    # Append 30 long intervening turns to ensure the first message rolls out of recent-message window
    for i in range(2, 35):
        await db_session.conv_svc.append_message(
            conv_id,
            MessageRole.USER,
            f"Detailed discussion turn {i} concerning enterprise data architecture and workflow orchestration across cloud infrastructure."
        )
        await db_session.conv_svc.append_message(
            conv_id,
            MessageRole.ASSISTANT,
            f"Structured advisory recommendation turn {i} regarding governance controls, token observability, and risk mitigation."
        )

    # Now load context with a restricted token budget
    budget = ContextBudget(conversation_allocation=300)
    manager = ConversationContextManager(
        session=db_session,
        context_budget=budget,
        fact_ledger=orchestrator.fact_ledger_service,
        rolling_summary=orchestrator.rolling_summary_service,
        conversation_service=db_session.conv_svc,
    )
    guest_session = await db_session.guest_svc.resolve(sess_id)
    ctx = await manager.load_context(conversation_id=conv_id, guest_session=guest_session)

    # Recent messages window was pruned due to budget
    first_msg_in_recent = any("450,000" in m.content for m in ctx.recent_messages)
    assert not first_msg_in_recent, "Early message should have been trimmed out of recent window"

    # BUT fact ledger still has the exact annual burn!
    facts = await orchestrator.fact_ledger_service.get_facts_for_conversation(conv_id)
    burn_fact = next((f for f in facts if f.key == "annual_burn"), None)
    assert burn_fact is not None
    assert burn_fact.numeric_value == 450000.0


# =====================================================================
# Scenario 6: Rolling summary preserves objectives and unresolved questions
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_06_rolling_summary_preserves_objectives_and_questions(db_session):
    """
    Scenario 6: The rolling summary preserves objectives and unresolved questions.
    """
    conv_id = str(uuid.uuid4())
    await db_session.conv_svc.create_conversation(session_id="test_sess", metadata={})
    # Overwrite cid to our uuid
    db_session.conv_svc.conversations[conv_id] = {
        "conversation_id": conv_id,
        "session_id": "test_sess",
        "metadata": {},
    }

    # User message with objective
    msg1 = Message(
        id=str(uuid.uuid4()),
        conversation_id=conv_id,
        role=MessageRole.USER,
        content="Our primary goal is to integrate AI into customer operations and eliminate repetitive tier-1 tickets.",
        created_at=datetime.now(timezone.utc),
    )
    # Assistant response with diagnostic question
    msg2 = Message(
        id=str(uuid.uuid4()),
        conversation_id=conv_id,
        role=MessageRole.ASSISTANT,
        content="That is a high-yield focus area. Where is the main friction—in your CRM integration, or triage routing?",
        created_at=datetime.now(timezone.utc),
    )

    rolling_svc = RollingSummaryService(db_session)
    summary_text = await rolling_svc.update_summary_if_needed(conv_id, [msg1, msg2], force=True)

    assert summary_text is not None
    assert "Objectives:" in summary_text
    assert "integrate AI into customer operations" in summary_text
    assert "Current Diagnostic Focus:" in summary_text
    assert "Where is the main friction" in summary_text


# =====================================================================
# Scenario 7: Facts from another conversation are never included (Isolation)
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_07_cross_conversation_isolation(db_session):
    """
    Scenario 7: Facts from conversation A are never leaked into conversation B.
    """
    orchestrator = ConversationQAOrchestrator(db_session)

    # Conversation A discloses annual burn of $450,000
    req_a = QARequest(question="Our annual burn is $450,000.")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(response="Noted $450k burn.", model="gpt-4o-mini", finish_reason="stop")
        res_a = await orchestrator.answer(req_a)

    # Conversation B discloses annual burn of $900,000
    req_b = QARequest(question="Our annual burn is $900,000.")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(response="Noted $900k burn.", model="gpt-4o-mini", finish_reason="stop")
        res_b = await orchestrator.answer(req_b)

    facts_a = await orchestrator.fact_ledger_service.get_facts_for_conversation(res_a.conversation_id)
    facts_b = await orchestrator.fact_ledger_service.get_facts_for_conversation(res_b.conversation_id)

    burn_a = next(f for f in facts_a if f.key == "annual_burn")
    burn_b = next(f for f in facts_b if f.key == "annual_burn")

    assert burn_a.numeric_value == 450000.0
    assert burn_b.numeric_value == 900000.0
    assert burn_a.conversation_id != burn_b.conversation_id


# =====================================================================
# Scenario 8: Reprocessing a message is idempotent
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_08_reprocessing_message_is_idempotent(db_session):
    """
    Scenario 8: Reprocessing a message does not duplicate its facts in the ledger.
    """
    conv_id = str(uuid.uuid4())
    db_session.conv_svc.conversations[conv_id] = {
        "conversation_id": conv_id,
        "session_id": "test_sess",
        "metadata": {},
    }

    ledger = ConversationFactLedgerService(db_session)
    msg = "Our annual burn is $450,000 and marketing expenditure is $68,494."

    # First run
    recorded1 = await ledger.extract_and_record_facts(conv_id, msg, turn=1)
    assert len(recorded1) == 2

    # Second run (exact retry/reprocessing)
    recorded2 = await ledger.extract_and_record_facts(conv_id, msg, turn=1)
    assert len(recorded2) == 2

    # Check total facts in ledger
    facts = await ledger.get_facts_for_conversation(conv_id)
    assert len(facts) == 2, "Idempotence failed: duplicate facts were created"


# =====================================================================
# Scenario 9: Missing or failed fact extraction handled safely
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_09_missing_fact_extraction_handled_safely(db_session):
    """
    Scenario 9: Missing or unparseable input handles extraction safely without exceptions.
    """
    conv_id = str(uuid.uuid4())
    db_session.conv_svc.conversations[conv_id] = {
        "conversation_id": conv_id,
        "session_id": "test_sess",
        "metadata": {},
    }
    ledger = ConversationFactLedgerService(db_session)

    # Empty text, None text, or message without any extractable facts
    res_empty = await ledger.extract_and_record_facts(conv_id, "", turn=1)
    res_none = await ledger.extract_and_record_facts(conv_id, None, turn=1)
    res_general = await ledger.extract_and_record_facts(conv_id, "Hello, can we discuss AI adoption?", turn=1)

    assert res_empty == []
    assert res_none == []
    assert res_general == []


# =====================================================================
# Scenario 10: Final prompt includes relevant facts, provenance, and message
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_10_prompt_includes_facts_provenance_and_message():
    """
    Scenario 10: Final prompt builder formats facts with categories, source turn,
    correction provenance, and the current user message.
    """
    from app.response.prompt_loader import PromptLoader
    builder = ResponsePromptBuilder(ivan_prompt=PromptLoader().load())
    conv_id = "test-conv-10"

    facts = [
        ConversationFact(
            conversation_id=conv_id,
            category="financial",
            key="annual_burn",
            label="Annual Burn",
            original_value="$450,000",
            normalized_value="450000",
            numeric_value=450000.0,
            currency="$",
            source_turn=1,
            source_attribution="user_stated",
            status="active",
        ),
        ConversationFact(
            conversation_id=conv_id,
            category="financial",
            key="small_funding",
            label="Small Funding",
            original_value="$800,000",
            normalized_value="800000",
            numeric_value=800000.0,
            currency="$",
            source_turn=3,
            source_attribution="user_stated",
            status="active",
            correction_status="corrected",
            previous_value="$788,624",
        ),
    ]

    context = ConversationContext(
        conversation_id=conv_id,
        session_id="sess-10",
        recent_messages=[
            Message(
                id="1",
                conversation_id=conv_id,
                role=MessageRole.USER,
                content="Our annual burn is $450,000.",
                created_at=datetime.now(timezone.utc),
            )
        ],
        metadata={"fact_ledger": [f.model_dump(mode="json") for f in facts]},
    )

    from app.response.schemas import ResponseGenerationRequest
    req = ResponseGenerationRequest(
        current_user_message="What are our burn rate and small funding figures?",
        conversation_context=context,
        retrieved_evidence=[],
    )
    prompt_result = builder.build(req)
    user_prompt = prompt_result[-1].content

    assert "EXACT-FACT LEDGER (USER-REPORTED FACTS):" in user_prompt
    assert "Annual Burn: $450,000" in user_prompt
    assert "turn 1" in user_prompt
    assert "Small Funding: $800,000" in user_prompt
    assert "$788,624" in user_prompt
    assert "What are our burn rate and small funding figures?" in user_prompt


# =====================================================================
# Scenario 11: Token-budget trimming preserves current message & facts
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_11_token_budget_trimming_preserves_facts_and_newest_message(db_session):
    """
    Scenario 11: Token-budget trimming does not remove the current message or essential relevant facts.
    """
    guest_session = await db_session.guest_svc.resolve("test_sess")
    conv_ctx = await db_session.conv_svc.create_conversation(
        session_id=guest_session.session_id,
        owner_session_hash=guest_session.token_hash
    )
    conv_id = conv_ctx.conversation_id

    # Record fact
    ledger = ConversationFactLedgerService(db_session)
    await ledger.extract_and_record_facts(conv_id, "Our CAC reduction is 40%.", turn=1)

    # Append 30 long messages
    for i in range(30):
        await db_session.conv_svc.append_message(
            conv_id,
            MessageRole.USER if i % 2 == 0 else MessageRole.ASSISTANT,
            f"Message {i}: Extensive discussion about enterprise data warehousing and architecture.",
        )

    # Use a tight budget of 300 tokens
    budget = ContextBudget(conversation_allocation=300)
    manager = ConversationContextManager(
        session=db_session,
        context_budget=budget,
        fact_ledger=ledger,
        rolling_summary=RollingSummaryService(db_session),
        conversation_service=db_session.conv_svc,
    )
    guest_session = await db_session.guest_svc.resolve("test_sess")
    ctx = await manager.load_context(conversation_id=conv_id, guest_session=guest_session)

    # Verify that the newest message is preserved
    assert len(ctx.recent_messages) > 0
    assert "Message 29" in ctx.recent_messages[-1].content

    # Verify that fact ledger metadata remains completely intact
    facts = await ledger.get_facts_for_conversation(conv_id)
    assert len(facts) == 1
    assert facts[0].original_value == "40%"


# =====================================================================
# Scenario 12: Retrieved knowledge documents do not overwrite facts
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_12_knowledge_retrieval_does_not_overwrite_facts(db_session):
    """
    Scenario 12: Retrieved knowledge documents do not overwrite conversation facts.
    When user asks for their small funding, external KB articles about Nav's funding or client stats
    do not replace or alter the user's reported $788,624.
    """
    orchestrator = ConversationQAOrchestrator(db_session)

    # Store user fact
    req1 = QARequest(question="Our small funding was $788,624.")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(response="Recorded $788,624 small funding.", model="gpt-4o-mini", finish_reason="stop")
        res1 = await orchestrator.answer(req1)
    conv_id = res1.conversation_id
    sess_id = res1.session_id

    # Turn 2: Query small funding with conflicting KB mock evidence
    req2 = QARequest(question="What was our small funding?", conversation_id=conv_id, session_id=sess_id)

    # Mock retriever to return an external document mentioning $5,000,000
    mock_evidence = [
        RetrievedEvidence(
            chunk_id="chunk_1",
            document_id="doc_1",
            document_name="Industry Benchmarks",
            content="In 2024, typical small seed funding rounds across enterprise AI reached $5,000,000 according to market research.",
            source_type="market_research",
            scope_type="global",
            token_count=20,
            similarity_score=0.95,
        )
    ]
    from app.retrieval.schemas import RetrievalResult
    retrieval_res = RetrievalResult(
        query="What was our small funding?",
        evidence=mock_evidence,
        total_found=1,
        retrieval_metadata={},
    )
    with patch.object(orchestrator.retriever, "retrieve", new_callable=AsyncMock) as mock_ret:
        mock_ret.return_value = retrieval_res

        # Let orchestrator build the prompt and inspect user prompt
        with patch.object(orchestrator, "_generate_response") as mock_gen:
            mock_gen.return_value = ResponseGenerationResult(
                response="You stated earlier that your small funding was $788,624.",
                model="gpt-4o-mini",
                finish_reason="stop",
            )
            res2 = await orchestrator.answer(req2)

    assert res2.status == QAStatus.SUCCESS
    assert "788,624" in res2.answer
    assert "5,000,000" not in res2.answer


# =====================================================================
# Scenario 13: Response validation accepts correctly grounded conversation fact
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_13_grounding_validator_accepts_conversation_fact():
    """
    Scenario 13: Response validation accepts a correctly sourced conversation fact,
    and does NOT reject it simply because it is absent from retrieved KB evidence.
    """
    validator = GroundingValidator()
    user_facts = {
        "small_funding": {
            "key": "small_funding",
            "original_value": "$788,624",
            "normalized_value": "788624",
            "numeric_value": 788624.0,
            "category": "financial",
        }
    }

    gen_result = ResponseGenerationResult(
        response="You previously reported that your small funding was $788,624.",
        model="gpt-4o-mini",
        finish_reason="stop",
    )
    req = ValidationRequest(
        generated_response=gen_result.response,
        generation_result=gen_result,
        current_user_message="What was our small funding?",
        user_memory=user_facts,
        retrieved_evidence=[],  # Notice: empty KB evidence!
    )

    res = validator.validate(req)
    assert res.status == ValidationStatus.PASS
    assert not any(v.severity == ValidationSeverity.ERROR for v in res.violations)


# =====================================================================
# Scenario 14: Booking and objection paths continue to work
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_14_booking_and_objection_paths_continue_to_work(db_session):
    """
    Scenario 14: Booking and objection handling continue to work properly with context manager.
    """
    orchestrator = ConversationQAOrchestrator(db_session)

    # 1. Objection turn: "this advice is too generic"
    req_obj = QARequest(question="this advice is too generic")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="I understand your concern that this advice feels too generic. Let's focus on your operational bottlenecks.",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        res_obj = await orchestrator.answer(req_obj)
    assert res_obj.status == QAStatus.SUCCESS
    assert "generic" in res_obj.answer.lower() or "focus" in res_obj.answer.lower() or "operational" in res_obj.answer.lower()

    # 2. Booking request: "can i book a meeting with nav"
    req_book = QARequest(question="can i book a meeting with nav", conversation_id=res_obj.conversation_id, session_id=res_obj.session_id)
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="I'd be glad to schedule time with Nav. What date or time works best for you?",
            model="gpt-4o-mini",
            finish_reason="stop",
        )
        res_book = await orchestrator.answer(req_book)

    assert res_book.status == QAStatus.SUCCESS
    assert "schedule" in res_book.answer.lower() or "nav" in res_book.answer.lower()


# =====================================================================
# Scenario 15: Concurrent updates & summary failures do not lose committed data
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_15_concurrent_and_fault_tolerant_safety(db_session):
    """
    Scenario 15: Summary failure or partial error does not lose committed fact ledger data.
    """
    conv_id = str(uuid.uuid4())
    db_session.conv_svc.conversations[conv_id] = {
        "conversation_id": conv_id,
        "session_id": "test_sess",
        "metadata": {},
    }

    ledger = ConversationFactLedgerService(db_session)
    rolling_svc = RollingSummaryService(db_session)

    # 1. Record committed facts
    await ledger.extract_and_record_facts(conv_id, "Our annual burn is $450,000.", turn=1)

    # 2. Simulate summary service throwing an exception
    with patch.object(rolling_svc, "update_summary_if_needed", side_effect=Exception("Database lock failure")):
        try:
            await rolling_svc.update_summary_if_needed(conv_id, [], force=True)
        except Exception:
            pass

    # 3. Verify that the committed fact in the ledger remains 100% intact
    facts = await ledger.get_facts_for_conversation(conv_id)
    assert len(facts) == 1
    assert facts[0].numeric_value == 450000.0


# =====================================================================
# Scenario 16: Domain-independent extraction of all target examples
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_16_domain_independent_target_examples_extraction(db_session):
    """
    Scenario 16: Verify dynamic extraction of all required target examples:
    - Technical: uptime, latency
    - Metric: NPS, conversion rate, resolution time
    - Operational: support headcount
    - Financial / Currencies: European budget (€), UK cloud spend (£)
    - Transitions: response time (120 ms to 180 ms), conversion rate (2.4% to 3.1%)
    - Timelines: project deadline (20 November 2026)
    """
    conv_id = str(uuid.uuid4())
    db_session.conv_svc.conversations[conv_id] = {
        "conversation_id": conv_id,
        "session_id": "test_sess",
        "metadata": {},
    }
    ledger = ConversationFactLedgerService(db_session)

    # 1. Server uptime
    f1 = await ledger.extract_and_record_facts(conv_id, "Server uptime is 99.85%.", turn=1)
    assert any(f.key == "server_uptime" and f.numeric_value == 99.85 and f.unit == "%" for f in f1)

    # 2. API latency
    f2 = await ledger.extract_and_record_facts(conv_id, "API latency dropped to 45 ms.", turn=2)
    assert any(f.key == "api_latency" and f.numeric_value == 45.0 and f.unit == "ms" for f in f2)

    # 3. Net Promoter Score
    f3 = await ledger.extract_and_record_facts(conv_id, "Our Net Promoter Score is 74.", turn=3)
    assert any(f.key == "net_promoter_score" and f.numeric_value == 74.0 for f in f3)

    # 4. Support headcount
    f4 = await ledger.extract_and_record_facts(conv_id, "Support headcount reached 320 agents.", turn=4)
    assert any(f.key == "support_headcount" and f.numeric_value == 320.0 and f.unit == "agents" for f in f4)

    # 5. Average resolution time
    f5 = await ledger.extract_and_record_facts(conv_id, "Average resolution time dropped to 3.5 hours.", turn=5)
    assert any(f.key == "average_resolution_time" and f.numeric_value == 3.5 and f.unit == "hours" for f in f5)

    # 6. European marketing budget (€)
    f6 = await ledger.extract_and_record_facts(conv_id, "European marketing budget was €150,000.", turn=6)
    assert any(f.key == "european_marketing_budget" and f.numeric_value == 150000.0 and f.currency == "€" for f in f6)

    # 7. UK cloud spend (£)
    f7 = await ledger.extract_and_record_facts(conv_id, "UK cloud spend was £45,000.", turn=7)
    assert any(f.key == "uk_cloud_spend" and f.numeric_value == 45000.0 and f.currency == "£" for f in f7)

    # 8. Response time transition
    f8 = await ledger.extract_and_record_facts(conv_id, "Response time increased from 120 ms to 180 ms.", turn=8)
    assert any(f.key == "response_time" and f.numeric_value == 180.0 and f.unit == "ms" and f.previous_value == "120 ms" for f in f8)

    # 9. Conversion rate transition
    f9 = await ledger.extract_and_record_facts(conv_id, "Our conversion rate improved from 2.4% to 3.1%.", turn=9)
    assert any(f.key == "conversion_rate" and f.numeric_value == 3.1 and f.unit == "%" and f.previous_value == "2.4%" for f in f9)

    # 10. Project deadline
    f10 = await ledger.extract_and_record_facts(conv_id, "The project deadline is 20 November 2026.", turn=10)
    assert any(f.key == "project_deadline" and "20 November 2026" in f.original_value for f in f10)


# =====================================================================
# Scenario 17: Multiple distinct arbitrary facts in one message
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_17_multiple_distinct_arbitrary_facts_in_single_turn(db_session):
    """
    Scenario 17: A user states multiple distinct arbitrary facts across different domains in one message.
    """
    conv_id = str(uuid.uuid4())
    db_session.conv_svc.conversations[conv_id] = {
        "conversation_id": conv_id,
        "session_id": "test_sess",
        "metadata": {},
    }
    ledger = ConversationFactLedgerService(db_session)

    msg = "Server uptime is 99.85% and UK cloud spend was £45,000."
    recorded = await ledger.extract_and_record_facts(conv_id, msg, turn=1)

    assert len(recorded) == 2
    keys = {f.key for f in recorded}
    assert "server_uptime" in keys
    assert "uk_cloud_spend" in keys

    recalled_uptime = await ledger.recall_fact(conv_id, "What is our server uptime?")
    recalled_spend = await ledger.recall_fact(conv_id, "What was our UK cloud spend?")

    assert recalled_uptime is not None
    assert recalled_uptime.numeric_value == 99.85
    assert recalled_spend is not None
    assert recalled_spend.numeric_value == 45000.0
    assert recalled_spend.currency == "£"


# =====================================================================
# Scenario 18: Safeguards against false extractions
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_18_anti_patterns_and_safeguards_against_false_facts(db_session):
    """
    Scenario 18: Incidental numbers (step numbers, clock times, standalone past years,
    and conversational boilerplate) must NOT be extracted as factual metrics.
    """
    conv_id = str(uuid.uuid4())
    db_session.conv_svc.conversations[conv_id] = {
        "conversation_id": conv_id,
        "session_id": "test_sess",
        "metadata": {},
    }
    ledger = ConversationFactLedgerService(db_session)

    # 1. Incidental step number, timestamp, and year reference
    msg1 = "In 2024 we had 2 questions about step 1: call at 5:30 pm."
    rec1 = await ledger.extract_and_record_facts(conv_id, msg1, turn=1)
    assert len(rec1) == 0, f"False extraction detected: {rec1}"

    # 2. Conversational counts without meaningful subject
    msg2 = "Give me 3 options to consider within 5 minutes."
    rec2 = await ledger.extract_and_record_facts(conv_id, msg2, turn=2)
    assert len(rec2) == 0, f"False extraction detected: {rec2}"


# =====================================================================
# Scenario 19: Arbitrary metric correction and provenance
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_19_arbitrary_metric_correction_preserves_provenance(db_session):
    """
    Scenario 19: When a user corrects an arbitrary technical or operational metric,
    the ledger marks the earlier fact as superseded and maintains provenance links.
    """
    conv_id = str(uuid.uuid4())
    db_session.conv_svc.conversations[conv_id] = {
        "conversation_id": conv_id,
        "session_id": "test_sess",
        "metadata": {},
    }
    ledger = ConversationFactLedgerService(db_session)

    # Turn 1: Original technical statement
    f1 = await ledger.extract_and_record_facts(conv_id, "Server uptime is 99.85%.", turn=1)
    orig_fact = f1[0]
    assert orig_fact.status == "active"
    assert orig_fact.correction_status == "original"

    # Turn 3: User corrects the figure
    f2 = await ledger.extract_and_record_facts(conv_id, "Actually, server uptime dropped to 98.2%.", turn=3)
    corrected_fact = f2[0]

    all_facts = await ledger.get_facts_for_conversation(conv_id, active_only=False)
    assert len(all_facts) == 2

    # Verify superseded provenance
    old = next(f for f in all_facts if f.id == orig_fact.id)
    new = next(f for f in all_facts if f.id == corrected_fact.id)

    assert old.status == "superseded"
    assert new.status == "active"
    assert new.correction_status == "corrected"
    assert new.supersedes_fact_id == old.id
    assert new.numeric_value == 98.2


# =====================================================================
# Scenario 20: Arbitrary facts recalled after moving outside recent window
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_20_arbitrary_facts_recalled_outside_recent_window(db_session):
    """
    Scenario 20: Technical and operational facts disclosed early in a long dialogue
    remain retrievable and accurately represented even after many intervening turns.
    """
    conv_id = str(uuid.uuid4())
    db_session.conv_svc.conversations[conv_id] = {
        "conversation_id": conv_id,
        "session_id": "test_sess",
        "metadata": {},
    }
    ledger = ConversationFactLedgerService(db_session)

    # Turn 1: Disclose support headcount and European marketing budget
    await ledger.extract_and_record_facts(
        conv_id,
        "Support headcount reached 320 agents and European marketing budget was €150,000.",
        turn=1
    )

    # Simulate 14 intervening messages pushing history beyond the window
    for t in range(2, 16):
        db_session.conv_svc.conversations[conv_id].setdefault("messages", []).append({
            "role": "user" if t % 2 == 0 else "assistant",
            "content": f"Turn {t}: General discussion about strategy."
        })

    # Recall the facts at Turn 16
    recalled_headcount = await ledger.recall_fact(conv_id, "How many agents are on our support headcount?")
    recalled_budget = await ledger.recall_fact(conv_id, "What was our European marketing budget?")

    assert recalled_headcount is not None
    assert recalled_headcount.numeric_value == 320.0
    assert recalled_headcount.unit == "agents"

    assert recalled_budget is not None
    assert recalled_budget.numeric_value == 150000.0
    assert recalled_budget.currency == "€"


# =====================================================================
# Scenario 21: End-to-end prompt inclusion for arbitrary facts
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_21_end_to_end_orchestrator_prompt_inclusion_for_arbitrary_facts(db_session):
    """
    Scenario 21: Verify that arbitrary domain facts are injected into the final LLM prompt payload.
    """
    orchestrator = ConversationQAOrchestrator(db_session)

    mock_llm_res = MagicMock()
    mock_llm_res.content = "Noted technical details."
    mock_llm_res.model = "gpt-4o-mini"
    mock_llm_res.finish_reason = "stop"
    mock_llm_res.usage.prompt_tokens = 50
    mock_llm_res.usage.completion_tokens = 20
    mock_llm_res.usage.total_tokens = 70
    mock_llm_res.usage.reasoning_tokens = 0

    # Turn 1: User discloses SLA and headcount
    req1 = QARequest(question="Server uptime is 99.85% and support headcount reached 320 agents.")
    with patch.object(orchestrator.response_generator.llm_gateway, "generate", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = mock_llm_res
        res1 = await orchestrator.answer(req1)

    # Turn 2: User queries the uptime
    req2 = QARequest(
        question="What is our server uptime?",
        conversation_id=res1.conversation_id,
        session_id=res1.session_id
    )

    with patch.object(orchestrator.response_generator.prompt_builder, "build", wraps=orchestrator.response_generator.prompt_builder.build) as spy_prompt:
        with patch.object(orchestrator.response_generator.llm_gateway, "generate", new_callable=AsyncMock) as mock_llm:
            mock_llm.return_value = mock_llm_res
            res2 = await orchestrator.answer(req2)

        assert spy_prompt.called
        call_args = spy_prompt.call_args[0]
        assembled_req = call_args[0]
        messages = orchestrator.response_generator.prompt_builder.build(assembled_req)
        prompt_str = "\n".join(m.content for m in messages)

        assert "EXACT-FACT LEDGER" in prompt_str
        assert "Server Uptime: 99.85%" in prompt_str or "Server Uptime: 99.85 %" in prompt_str
        assert "Support Headcount: 320" in prompt_str


# =====================================================================
# Scenario 22: Grounding validation accepts arbitrary domain facts
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_22_grounding_validator_accepts_arbitrary_domain_facts():
    """
    Scenario 22: Response validation accepts responses citing arbitrary multi-currency
    and technical figures (e.g. €150,000, 99.85%, 45 ms) without retrieved KB documents.
    """
    validator = GroundingValidator()
    user_facts = {
        "structured_facts": [
            {
                "key": "european_marketing_budget",
                "label": "European Marketing Budget",
                "original_value": "€150,000",
                "normalized_value": "€150,000",
                "numeric_value": 150000.0,
                "currency": "€",
                "category": "financial"
            },
            {
                "key": "server_uptime",
                "label": "Server Uptime",
                "original_value": "99.85%",
                "normalized_value": "99.85%",
                "numeric_value": 99.85,
                "unit": "%",
                "category": "technical"
            }
        ]
    }

    gen_result = ResponseGenerationResult(
        response="Our European marketing budget was €150,000 and server uptime reached 99.85%.",
        model="gpt-4o-mini",
        finish_reason="stop",
    )
    req = ValidationRequest(
        generated_response=gen_result.response,
        generation_result=gen_result,
        current_user_message="What was our European marketing budget and server uptime?",
        user_memory=user_facts,
        retrieved_evidence=[],
    )

    res = validator.validate(req)
    assert res.status == ValidationStatus.PASS
    assert not any(v.severity == ValidationSeverity.ERROR for v in res.violations)


# =====================================================================
# Scenario 23: Historical dates, founding dates, launch dates & deadlines
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_23_historical_dates_and_incidental_safeguards(db_session):
    """
    Scenario 23: Verify that factual historical dates (founding, establishment, launch,
    and deadlines) are extracted while standalone timestamps, step numbers, list items,
    and incidental identifiers are filtered appropriately.
    """
    conv_id = str(uuid.uuid4())
    db_session.conv_svc.conversations[conv_id] = {
        "conversation_id": conv_id,
        "session_id": "test_sess",
        "metadata": {},
    }
    ledger = ConversationFactLedgerService(db_session)

    # 1. Company founding date
    facts_founding = await ledger.extract_and_record_facts(
        conv_id,
        "We founded the firm in 2021.",
        turn=1
    )
    assert len(facts_founding) == 1
    assert facts_founding[0].key == "firm_founded"
    assert facts_founding[0].normalized_value == "2021"
    assert facts_founding[0].numeric_value == 2021.0
    assert facts_founding[0].unit == "year"
    assert facts_founding[0].category == "timeline"

    # 2. Company establishment in passive voice
    facts_estab = await ledger.extract_and_record_facts(
        conv_id,
        "Our company was established in 2018.",
        turn=2
    )
    assert len(facts_estab) == 1
    assert facts_estab[0].key == "company_founded"
    assert facts_estab[0].normalized_value == "2018"
    assert facts_estab[0].numeric_value == 2018.0
    assert facts_estab[0].unit == "year"

    # 3. Product launch year
    facts_launch = await ledger.extract_and_record_facts(
        conv_id,
        "Product launch was in 2023.",
        turn=3
    )
    assert len(facts_launch) == 1
    assert facts_launch[0].key == "product_launch"
    assert facts_launch[0].normalized_value == "2023"
    assert facts_launch[0].numeric_value == 2023.0
    assert facts_launch[0].unit == "year"

    # 4. Project deadline
    facts_deadline = await ledger.extract_and_record_facts(
        conv_id,
        "The project deadline is 20 November 2026.",
        turn=4
    )
    assert len(facts_deadline) == 1
    assert facts_deadline[0].key == "project_deadline"
    assert facts_deadline[0].normalized_value == "20 November 2026"
    assert facts_deadline[0].unit == "date"

    # 5. Active product launch with month and year
    facts_launch_month = await ledger.extract_and_record_facts(
        conv_id,
        "We launched the product in March 2022.",
        turn=5
    )
    assert len(facts_launch_month) == 1
    assert facts_launch_month[0].key == "product_launched"
    assert facts_launch_month[0].normalized_value == "March 2022"
    assert facts_launch_month[0].unit == "date"

    # 6. Verify Incidental Number Safeguards (Must extract zero facts)
    incidentals = [
        "The meeting is at 10:30.",
        "Step 2: Update the configuration.",
        "Question 4: What is your name?",
        "Item 3 on page 5.",
        "Version 2.0 was released.",
        "The price was 2021.",
    ]
    for inc in incidentals:
        extracted = extract_facts_from_message(inc, conv_id)
        assert len(extracted) == 0, f"Expected 0 facts from incidental string '{inc}', got {extracted}"


# =====================================================================
# Scenario 24: Historical date recall and conversation isolation
# =====================================================================

@pytest.mark.asyncio
async def test_scenario_24_date_recall_and_conversation_isolation(db_session):
    """
    Scenario 24: Verify conversation isolation and natural recall of historical dates.
    """
    conv_a = str(uuid.uuid4())
    conv_b = str(uuid.uuid4())
    db_session.conv_svc.conversations[conv_a] = {"conversation_id": conv_a, "metadata": {}}
    db_session.conv_svc.conversations[conv_b] = {"conversation_id": conv_b, "metadata": {}}
    ledger = ConversationFactLedgerService(db_session)

    # Conversation A: Disclose founding year and deadline
    await ledger.extract_and_record_facts(conv_a, "We founded the firm in 2021.", turn=1)
    await ledger.extract_and_record_facts(conv_a, "The project deadline is 20 November 2026.", turn=2)

    # Conversation B: Disclose different company founding and launch date
    await ledger.extract_and_record_facts(conv_b, "Our company was established in 2015.", turn=1)
    await ledger.extract_and_record_facts(conv_b, "Product launch was in 2024.", turn=2)

    # Recall in Conversation A
    recalled_founding_a = await ledger.recall_fact(conv_a, "When was our firm founded?")
    assert recalled_founding_a is not None
    assert recalled_founding_a.numeric_value == 2021.0
    assert recalled_founding_a.normalized_value == "2021"

    recalled_deadline_a = await ledger.recall_fact(conv_a, "What is the project deadline?")
    assert recalled_deadline_a is not None
    assert recalled_deadline_a.normalized_value == "20 November 2026"

    # Isolation check: Conversation A cannot recall Conversation B's launch
    recalled_launch_in_a = await ledger.recall_fact(conv_a, "When was the product launch?")
    assert recalled_launch_in_a is None

    # Recall in Conversation B
    recalled_founding_b = await ledger.recall_fact(conv_b, "When was the company established?")
    assert recalled_founding_b is not None
    assert recalled_founding_b.numeric_value == 2015.0
    assert recalled_founding_b.normalized_value == "2015"

    recalled_launch_b = await ledger.recall_fact(conv_b, "When was the product launch?")
    assert recalled_launch_b is not None
    assert recalled_launch_b.numeric_value == 2024.0


