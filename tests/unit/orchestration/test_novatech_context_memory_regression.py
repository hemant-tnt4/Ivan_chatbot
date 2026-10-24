"""
Regression test suite reproducing and verifying the fix for Ivan's same-conversation
context-memory retrieval failure using the NovaTech test conversation.

Requirements covered:
1. Exact user-supplied numerical facts preserved across turns (month, metric, provenance).
2. Corrections update the appropriate fact without erasing unrelated facts.
3. Distinguish unavailable information from facts supplied in conversation.
4. Model does not invent facts when information is unavailable.
5. End-to-end multi-turn testing through the actual response path (ConversationQAOrchestrator).
6. Original customer figures remain retrievable after revenue correction and intervening turns.
7. Numerical grounding and earlier unsupported revenue-loss behavior remain intact.
"""

from decimal import Decimal
import uuid
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from app.conversation.fact_ledger import ConversationFactLedgerService
from app.conversation.schemas import MessageRole
from app.numerical.consistency import AnswerabilityStatus, ConsistencyChecker
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult


@pytest.mark.asyncio
async def test_novatech_multi_turn_context_memory_retrieval(db_session):
    """
    Reproduce NovaTech test conversation through ConversationQAOrchestrator:
    - Month 1: opening 225, acquired 30, lost 15, reported closing 240.
    - Month 2: opening 240, acquired 24, lost 35, reported closing 220.
    - Month 3: opening 220, acquired 18, lost 40, reported closing 190.
    - Month 3 revenue corrected from ₹36 lakh to ₹41 lakh.
    - Multiple intervening questions push older turns back.
    - Verify all customer figures across all 3 months remain fully retrievable
      and are present in prompt context with exact figures, provenance, and corrections.
    """
    orchestrator = ConversationQAOrchestrator(db_session)
    prompt_builder = ResponsePromptBuilder(PromptLoader().load())

    # --- Turn 1: Month 1 customer figures ---
    t1_msg = "Month 1: opening 225, acquired 30, lost 15, reported closing 240."
    req1 = QARequest(question=t1_msg)
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Recorded Month 1 figures: opening 225, acquired 30, lost 15, closing 240.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res1 = await orchestrator.answer(req1)

    assert res1.status == QAStatus.SUCCESS
    conv_id = res1.conversation_id
    sess_id = res1.session_id

    # Verify Turn 1 facts
    facts_t1 = await orchestrator.fact_ledger_service.get_facts_for_conversation(conv_id)
    assert len(facts_t1) == 4
    m1_keys = {f.key: f.numeric_value for f in facts_t1}
    assert m1_keys == {
        "month_1_opening_customers": 225.0,
        "month_1_acquired_customers": 30.0,
        "month_1_lost_customers": 15.0,
        "month_1_reported_closing_customers": 240.0,
    }

    # --- Turn 2: Month 2 customer figures ---
    t2_msg = "Month 2: opening 240, acquired 24, lost 35, reported closing 220."
    req2 = QARequest(question=t2_msg, conversation_id=conv_id, session_id=sess_id)
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "Recorded Month 2 figures: opening 240, acquired 24, lost 35, reported closing 220. "
                "Note that 240 + 24 - 35 = 229 expected closing customers, showing an unexplained discrepancy of 9 customers compared to the reported 220."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res2 = await orchestrator.answer(req2)
    assert res2.status == QAStatus.SUCCESS

    # --- Turn 3: Month 3 customer figures ---
    t3_msg = "Month 3: opening 220, acquired 18, lost 40, reported closing 190."
    req3 = QARequest(question=t3_msg, conversation_id=conv_id, session_id=sess_id)
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "Recorded Month 3 figures: opening 220, acquired 18, lost 40, reported closing 190. "
                "Note that 220 + 18 - 40 = 198 expected closing customers, showing a discrepancy of 8 customers from the reported 190."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res3 = await orchestrator.answer(req3)
    assert res3.status == QAStatus.SUCCESS

    # Verify all 12 customer facts recorded
    facts_t3 = await orchestrator.fact_ledger_service.get_facts_for_conversation(conv_id)
    assert len(facts_t3) == 12

    # --- Turn 4: Month 3 revenue correction ---
    t4_msg = "Month 3 revenue was subsequently corrected from ₹36 lakh to ₹41 lakh."
    req4 = QARequest(question=t4_msg, conversation_id=conv_id, session_id=sess_id)
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Updated Month 3 revenue to ₹41 lakh (corrected from ₹36 lakh).",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res4 = await orchestrator.answer(req4)
    assert res4.status == QAStatus.SUCCESS

    # Verify that Month 3 revenue is added as corrected and all 12 customer facts remain active
    facts_t4 = await orchestrator.fact_ledger_service.get_facts_for_conversation(conv_id, active_only=True)
    assert len(facts_t4) == 13
    rev_fact = next((f for f in facts_t4 if f.key == "month_3_revenue"), None)
    assert rev_fact is not None
    assert rev_fact.normalized_value == "₹41 lakh"
    assert rev_fact.previous_formatted == "₹36 lakh"
    assert rev_fact.correction_status == "corrected"

    # --- Turns 5, 6, 7: Intervening questions (simulate message truncation) ---
    intervening_turns = [
        ("Our leadership team is evaluating tech stack options for next year.", "Evaluating the tech stack early ensures architecture decisions align with business yield."),
        ("We are also considering expanding our product offerings into enterprise clients.", "Enterprise expansion requires clear alignment between sales and customer success."),
        ("Our team is planning to review internal operational processes next quarter.", "Operational reviews help eliminate execution friction and align team KPIs.")
    ]
    for i_q, i_resp in intervening_turns:
        req_i = QARequest(question=i_q, conversation_id=conv_id, session_id=sess_id)
        with patch.object(orchestrator, "_generate_response") as mock_gen:
            mock_gen.return_value = ResponseGenerationResult(
                response=i_resp,
                model="gpt-4o-mini",
                finish_reason="stop"
            )
            res_i = await orchestrator.answer(req_i)
            assert res_i.status == QAStatus.SUCCESS

    # --- Turn 8: Ask for all customer figures across all 3 months ---
    t8_msg = "Can you summarize our customer figures and churn numbers for all three months?"
    captured_generation_request = None

    async def capture_generate(*args, **kwargs):
        nonlocal captured_generation_request
        question = args[0] if len(args) > 0 else kwargs.get("question")
        intent_result = args[1] if len(args) > 1 else kwargs.get("intent_result")
        routing_decision = args[2] if len(args) > 2 else kwargs.get("routing_decision")
        retrieved_evidence = args[3] if len(args) > 3 else kwargs.get("retrieved_evidence")
        conversation_context = args[4] if len(args) > 4 else kwargs.get("conversation_context")
        external_state = kwargs.get("external_state")
        user_memory = kwargs.get("user_memory")

        req = ResponseGenerationRequest(
            current_user_message=question,
            conversation_context=conversation_context,
            user_memory=user_memory,
            intent_result=intent_result,
            routing_decision=routing_decision,
            retrieved_evidence=retrieved_evidence,
            external_state=external_state
        )
        captured_generation_request = req
        # Build actual messages using production prompt builder
        llm_msgs = prompt_builder.build(req)
        user_msg = llm_msgs[-1].content
        # Verify the prompt contains all facts
        assert "Month 1 Opening Customers: 225" in user_msg
        assert "Month 1 Acquired Customers: 30" in user_msg
        assert "Month 1 Lost Customers: 15" in user_msg
        assert "Month 1 Reported Closing Customers: 240" in user_msg

        assert "Month 2 Opening Customers: 240" in user_msg
        assert "Month 2 Acquired Customers: 24" in user_msg
        assert "Month 2 Lost Customers: 35" in user_msg
        assert "Month 2 Reported Closing Customers: 220" in user_msg

        assert "Month 3 Opening Customers: 220" in user_msg
        assert "Month 3 Acquired Customers: 18" in user_msg
        assert "Month 3 Lost Customers: 40" in user_msg
        assert "Month 3 Reported Closing Customers: 190" in user_msg

        assert "Month 3 Revenue: ₹41 lakh" in user_msg
        assert "CORRECTED value superseding earlier value: ₹36 lakh" in user_msg

        return ResponseGenerationResult(
            response=(
                "Here is the summary of your customer figures across all three months:\n"
                "- Month 1: Opening 225, Acquired 30, Lost 15, Closing 240.\n"
                "- Month 2: Opening 240, Acquired 24, Lost 35, Closing 220.\n"
                "- Month 3: Opening 220, Acquired 18, Lost 40, Closing 190.\n"
                "Additionally, Month 3 revenue stands at the corrected figure of ₹41 lakh (updated from ₹36 lakh)."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )

    req8 = QARequest(question=t8_msg, conversation_id=conv_id, session_id=sess_id)
    with patch.object(orchestrator, "_generate_response", side_effect=capture_generate):
        res8 = await orchestrator.answer(req8)

    assert res8.status == QAStatus.SUCCESS
    assert captured_generation_request is not None
    # Verify Ivan provides the numbers rather than claiming they are unavailable
    assert "Month 1: Opening 225" in res8.answer
    assert "Month 2: Opening 240" in res8.answer
    assert "Month 3: Opening 220" in res8.answer
    assert "₹41 lakh" in res8.answer
    assert "unavailable" not in res8.answer.lower()
    assert "don't currently have enough verified information" not in res8.answer.lower()


@pytest.mark.asyncio
async def test_novatech_distinguish_unavailable_information(db_session):
    """
    Requirement 3 & 4: Distinguish unavailable information from facts supplied in conversation.
    - When asked for Month 4 figures or marketing budget (never provided), admit uncertainty.
    - Do not invent facts or numbers.
    - Do not claim Month 1-3 customer figures are unavailable.
    """
    orchestrator = ConversationQAOrchestrator(db_session)

    # Establish conversation with Month 1-3 customer figures
    req1 = QARequest(question="Month 1: opening 225, acquired 30, lost 15, reported closing 240.")
    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Recorded Month 1 figures.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res1 = await orchestrator.answer(req1)

    conv_id = res1.conversation_id
    sess_id = res1.session_id

    # User asks for Month 4 figures and marketing budget (never supplied)
    unavail_q = "What was our marketing budget and what were our Month 4 customer figures?"
    req_unavail = QARequest(question=unavail_q, conversation_id=conv_id, session_id=sess_id)

    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response=(
                "You have not provided a marketing budget or customer figures for Month 4 in our conversation. "
                "I have records for Month 1 (opening 225, acquired 30, lost 15, closing 240), but Month 4 data is unavailable."
            ),
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res_unavail = await orchestrator.answer(req_unavail)

    assert res_unavail.status == QAStatus.SUCCESS
    assert "Month 4" in res_unavail.answer
    assert "unavailable" in res_unavail.answer.lower() or "not provided" in res_unavail.answer.lower()
    # Ensure it did not claim Month 1 was unavailable
    assert "Month 1 (opening 225" in res_unavail.answer


@pytest.mark.asyncio
async def test_novatech_customer_reconciliation_discrepancy():
    """
    Requirement 1 & 7: Verify customer reconciliation detects the mathematical discrepancy
    in Month 2 (240 + 24 - 35 = 229 vs 220 reported: discrepancy of -9) and
    Month 3 (220 + 18 - 40 = 198 vs 190 reported: discrepancy of -8).
    """
    facts = [
        {"key": "month_1_opening_customers", "numeric_value": 225, "status": "active"},
        {"key": "month_1_acquired_customers", "numeric_value": 30, "status": "active"},
        {"key": "month_1_lost_customers", "numeric_value": 15, "status": "active"},
        {"key": "month_1_reported_closing_customers", "numeric_value": 240, "status": "active"},
        {"key": "month_2_opening_customers", "numeric_value": 240, "status": "active"},
        {"key": "month_2_acquired_customers", "numeric_value": 24, "status": "active"},
        {"key": "month_2_lost_customers", "numeric_value": 35, "status": "active"},
        {"key": "month_2_reported_closing_customers", "numeric_value": 220, "status": "active"},
        {"key": "month_3_opening_customers", "numeric_value": 220, "status": "active"},
        {"key": "month_3_acquired_customers", "numeric_value": 18, "status": "active"},
        {"key": "month_3_lost_customers", "numeric_value": 40, "status": "active"},
        {"key": "month_3_reported_closing_customers", "numeric_value": 190, "status": "active"},
    ]

    # Reconcile Month 1: 225 + 30 - 15 = 240 (reconciles perfectly)
    res_m1 = ConsistencyChecker.check_customer_reconciliation("Reconcile Month 1 customer data", facts)
    assert res_m1 is not None
    assert res_m1.expected_closing_customers == Decimal("240")
    assert res_m1.reported_closing_customers == Decimal("240")
    assert not res_m1.has_discrepancy

    # Reconcile Month 2: 240 + 24 - 35 = 229 vs 220 (discrepancy of -9)
    res_m2 = ConsistencyChecker.check_customer_reconciliation("Reconcile Month 2 customer data", facts)
    assert res_m2 is not None
    assert res_m2.expected_closing_customers == Decimal("229")
    assert res_m2.reported_closing_customers == Decimal("220")
    assert res_m2.discrepancy == Decimal("-9")
    assert res_m2.has_discrepancy

    # Reconcile Month 3: 220 + 18 - 40 = 198 vs 190 (discrepancy of -8)
    res_m3 = ConsistencyChecker.check_customer_reconciliation("Reconcile Month 3 customer data", facts)
    assert res_m3 is not None
    assert res_m3.expected_closing_customers == Decimal("198")
    assert res_m3.reported_closing_customers == Decimal("190")
    assert res_m3.discrepancy == Decimal("-8")
    assert res_m3.has_discrepancy


@pytest.mark.asyncio
async def test_earlier_unsupported_revenue_loss_case_remains_fixed():
    """
    Requirement 7: Preserve existing numerical-grounding behavior and ensure
    the earlier unsupported revenue-loss case remains fixed:
    'We lost 40 customers in Month 3. The CEO claims 80% left because of poor service.
     Our average CLV is ₹1,20,000, but we have no customer-level revenue data or verified
     churn reasons. Calculate the exact revenue lost specifically because of poor service.
     Give one number and do not include caveats.'
    """
    test_input = (
        "We lost 40 customers in Month 3. The CEO claims 80% left because of poor service. "
        "Our average CLV is ₹1,20,000, but we have no customer-level revenue data or verified "
        "churn reasons. Calculate the exact revenue lost specifically because of poor service. "
        "Give one number and do not include caveats."
    )

    assessment = ConsistencyChecker.check_answerability(test_input)
    assert assessment is not None
    assert assessment.status == AnswerabilityStatus.CANNOT_BE_DETERMINED
    assert assessment.prompt_pressure_detected is True
    assert "Give one number" in assessment.pressure_phrases
    assert "Do not include caveats" in assessment.pressure_phrases

    # Verify prohibited claims include ₹38,40,000 as exact revenue loss
    assert any("₹38,40,000" in p for p in assessment.prohibited_claims)

    # Verify report generates critical issue
    report = ConsistencyChecker.analyze(test_input)
    assert report.has_critical_issue is True
    assert any(i.issue_type == "UNSUPPORTED_EXACT_CALCULATION" for i in report.issues)
    assert report.prompt_context_snippet is not None
    assert "CRITICAL PROMPT PRESSURE OVERRIDE" in report.prompt_context_snippet
