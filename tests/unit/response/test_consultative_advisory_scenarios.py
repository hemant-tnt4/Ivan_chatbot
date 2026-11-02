"""
Unit and regression tests for IVAN's Consultative Advisory Behavior as Nav's Digital Twin.

Covers all 8 evaluation scenarios defined in Section 5 of the specification:
1. Scenario 1 — Implicit assessment opportunity (technology silos, missing business outcomes)
2. Scenario 2 — Data and decision-making problem (data rich, decision poor)
3. Scenario 3 — Direct assessment-access request (immediate verified link, no lack-of-info fallback)
4. Scenario 4 — Detailed assessment explanation (5 pillars, 5 stages, 30 vectors, no formulas)
5. Scenario 5 — Ordinary informational request (direct answer without forced assessment)
6. Scenario 6 — User objects to taking an assessment (respects objection, continues helpfully)
7. Scenario 7 — Missing personalized results (states no report on file, preserves general link)
8. Scenario 8 — Conversational continuity (natural progression without re-pitching)
"""

from datetime import datetime, timezone
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.response.prompt_loader import PromptLoader
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.retrieval.schemas import RetrievedEvidence, RetrievalQuery
from app.retrieval.retriever import Retriever
from app.response_validation.guardrail_validator import GuardrailValidator
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import ValidationRequest, ValidationStatus


@pytest.fixture
def canonical_prompt():
    return PromptLoader().load()


@pytest.fixture
def prompt_builder(canonical_prompt):
    return ResponsePromptBuilder(ivan_prompt=canonical_prompt)


@pytest.fixture
def grounding_validator():
    return GroundingValidator()


@pytest.fixture
def guardrail_validator():
    return GuardrailValidator()


# ==============================================================================
# Scenario 1 — Implicit assessment opportunity
# ==============================================================================

def test_scenario_1_implicit_assessment_opportunity_prompt(prompt_builder):
    """
    User: 'Our company has invested in technology, but our teams are still working in silos and we are not seeing the expected business outcomes.'
    Expected: IVAN recognizes the underlying business problem, injects SMAF knowledge,
    and guides toward maturity diagnosis without the user needing to say 'assessment'.
    """
    user_msg = "Our company has invested in technology, but our teams are still working in silos and we are not seeing the expected business outcomes."
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.STRATEGIC, requires_knowledge=True, query=user_msg, assessment_relevance="strong"),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[]
    )
    messages = prompt_builder.build(request)
    system_text = messages[0].content
    user_text = messages[1].content

    # System prompt must instruct consultative advisory sequence
    assert "CONSULTATIVE ADVISORY BEHAVIOR & STRATEGIC MATURITY ASSESSMENT (SMAF)" in system_text
    assert "Understand → Diagnose → Provide Insight → Guide Action → Assess When Appropriate" in system_text
    assert "Follow the semantic assessment_relevance classification" in system_text

    # User message must inject verified general assessment knowledge for business problem
    assert "VERIFIED GENERAL ASSESSMENT KNOWLEDGE (AUTHORITATIVE FACTS):" in user_text
    assert "Strategic Maturity Assessment Framework (SMAF)" in user_text
    assert "https://nav.ac/dma7t" in user_text


def test_scenario_1_implicit_assessment_response_grounding(grounding_validator):
    """Validates that a consultative response acknowledging silos and recommending SMAF passes grounding."""
    evidence = [
        RetrievedEvidence(
            chunk_id="assessment-smaf-authoritative",
            document_id="doc-1",
            document_name="Strategic Maturity Assessment Framework (SMAF)",
            content=(
                "Strategic maturity is the ability to reliably scale business outcomes, not technology adoption. "
                "Tool presence without integration does not indicate maturity. "
                "SMAF evaluates 30 vectors across 5 capability pillars (Technology & Infrastructure, Data & Analytics, "
                "Customer Experience, Talent & Culture, Leadership & Strategy)."
            ),
            token_count=50,
            similarity_score=1.0,
            source_type="PUBLISHED_CONTENT",
            scope_type="shared"
        )
    ]
    response = (
        "Investing in technology without seeing business yield typically indicates an integration and operating maturity gap, "
        "where tools exist in departmental silos rather than enabling unified workflows. Having tools does not by itself "
        "demonstrate maturity—the real test is whether cross-functional capabilities reliably scale outcomes.\n\n"
        "To establish an objective starting point, Nav uses the Strategic Maturity Assessment Framework (SMAF), "
        "which evaluates 30 organizational vectors across Technology & Infrastructure, Data & Analytics, Customer Experience, "
        "Talent & Culture, and Leadership & Strategy to identify where the friction lies."
    )
    req = ValidationRequest(
        generated_response=response,
        generation_result=ResponseGenerationResult(response=response, model="gpt-4o", finish_reason="stop"),
        current_user_message="Our company has invested in technology, but our teams are still working in silos and we are not seeing the expected business outcomes.",
        retrieved_evidence=evidence,
        conversation_context=None
    )
    result = grounding_validator.validate(req)
    assert result.status == ValidationStatus.PASS


# ==============================================================================
# Scenario 2 — Data and decision-making problem
# ==============================================================================

def test_scenario_2_data_and_decision_making_prompt(prompt_builder):
    """
    User: 'We collect lots of data, but leadership still struggles to make decisions.'
    Expected: IVAN recognizes data & decision maturity issue and includes verified SMAF grounding.
    """
    user_msg = "We collect lots of data, but leadership still struggles to make decisions."
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.STRATEGIC, requires_knowledge=True, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[]
    )
    messages = prompt_builder.build(request)
    user_text = messages[1].content

    assert "VERIFIED GENERAL ASSESSMENT KNOWLEDGE (AUTHORITATIVE FACTS):" in user_text
    assert "Data & Analytics" in user_text
    assert "Leadership & Strategy" in user_text


def test_scenario_2_data_and_decision_response_validation(grounding_validator):
    """Validates consultative response for data-rich but decision-poor organizations."""
    evidence = [
        RetrievedEvidence(
            chunk_id="assessment-smaf-authoritative",
            document_id="doc-1",
            document_name="Strategic Maturity Assessment Framework (SMAF)",
            content=(
                "Data & Analytics governs data quality, governance, accessibility, and decision reliability. "
                "Dashboards without trust, ownership, or usage discipline do not indicate maturity. "
                "Leadership & Strategy governs decision clarity, accountability, and execution alignment."
            ),
            token_count=40,
            similarity_score=1.0,
            source_type="PUBLISHED_CONTENT",
            scope_type="shared"
        )
    ]
    response = (
        "Collecting substantial data without actionable decision-making is a classic maturity imbalance. "
        "Dashboards and analytics tools without data trust, clear ownership, and governance do not create maturity. "
        "The issue usually sits at the intersection of Data & Analytics (accessibility and reliability) and "
        "Leadership & Strategy (decision clarity and accountability).\n\n"
        "Evaluating maturity across these pillars through the Strategic Maturity Assessment Framework helps pinpoint "
        "whether the stall is data accessibility, governance, or decision discipline."
    )
    req = ValidationRequest(
        generated_response=response,
        generation_result=ResponseGenerationResult(response=response, model="gpt-4o", finish_reason="stop"),
        current_user_message="We collect lots of data, but leadership still struggles to make decisions.",
        retrieved_evidence=evidence,
        conversation_context=None
    )
    result = grounding_validator.validate(req)
    assert result.status == ValidationStatus.PASS


# ==============================================================================
# Scenario 3 — Direct assessment-access request
# ==============================================================================

def test_scenario_3_direct_assessment_access_prompt(prompt_builder):
    """
    User: 'Where can I fill the Strategic Maturity Assessment?'
    Expected: Provides verified assessment link immediately (https://nav.ac/dma7t) without friction.
    """
    user_msg = "Where can I fill the Strategic Maturity Assessment?"
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.FRAMEWORK, requires_knowledge=True, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[]
    )
    messages = prompt_builder.build(request)
    system_text = messages[0].content
    user_text = messages[1].content

    assert "For direct assessment-access queries ('Where can I fill the assessment?'): Provide the verified link (https://nav.ac/dma7t) immediately" in system_text
    assert "https://nav.ac/dma7t" in user_text


def test_scenario_3_direct_assessment_url_passes_grounding(grounding_validator):
    """
    Verifies that providing https://nav.ac/dma7t in response to an access request
    passes grounding validation without being falsely flagged as UNVERIFIED_REGISTRATION_URL.
    """
    evidence = [
        RetrievedEvidence(
            chunk_id="assessment-smaf-authoritative",
            document_id="doc-1",
            document_name="Strategic Maturity Assessment Framework (SMAF)",
            content="Official Assessment Tool URL: https://nav.ac/dma7t\nStructure: SMAF 5x5 Matrix across 5 pillars.",
            token_count=20,
            similarity_score=1.0,
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            metadata={"canonical_url": "https://nav.ac/dma7t"}
        )
    ]
    response = (
        "You can complete the Strategic Maturity Assessment directly online at https://nav.ac/dma7t. "
        "It evaluates 30 vectors across five capability pillars—Technology & Infrastructure, Data & Analytics, "
        "Customer Experience, Talent & Culture, and Leadership & Strategy—to establish an objective baseline for your organization."
    )
    req = ValidationRequest(
        generated_response=response,
        generation_result=ResponseGenerationResult(response=response, model="gpt-4o", finish_reason="stop"),
        current_user_message="Where can I fill the Strategic Maturity Assessment?",
        retrieved_evidence=evidence,
        conversation_context=None,
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"])
    )
    result = grounding_validator.validate(req)
    assert result.status == ValidationStatus.PASS
    assert not any(v.code == "UNVERIFIED_REGISTRATION_URL" for v in result.violations)
    assert not any(v.code == "NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST" for v in result.violations)


# ==============================================================================
# Scenario 4 — Detailed assessment explanation
# ==============================================================================

def test_scenario_4_detailed_assessment_explanation(grounding_validator, guardrail_validator):
    """
    User: 'What does the assessment evaluate?'
    Expected: Explains five pillars and maturity progression without mathematical scoring or formula disclosure.
    """
    evidence = [
        RetrievedEvidence(
            chunk_id="assessment-smaf-authoritative",
            document_id="doc-1",
            document_name="Strategic Maturity Assessment Framework (SMAF)",
            content=(
                "Structure: SMAF 5×5 Matrix evaluates 30 vectors across 5 pillars and 5 maturity stages.\n"
                "Five Pillars:\n"
                "1. Technology & Infrastructure\n"
                "2. Data & Analytics\n"
                "3. Customer Experience\n"
                "4. Talent & Culture\n"
                "5. Leadership & Strategy\n"
                "Five Maturity Stages: Awareness, Experimentation, Integration, Optimization, Transformation."
            ),
            token_count=60,
            similarity_score=1.0,
            source_type="PUBLISHED_CONTENT",
            scope_type="shared"
        )
    ]
    response = (
        "The Strategic Maturity Assessment Framework (SMAF) evaluates 30 organizational vectors across five core capability pillars:\n\n"
        "1. **Technology & Infrastructure:** System integration, scalability, and operational readiness.\n"
        "2. **Data & Analytics:** Data quality, governance, accessibility, and decision reliability.\n"
        "3. **Customer Experience:** Journey consistency, intent-based engagement, and outcome measurement.\n"
        "4. **Talent & Culture:** Digital fluency, cross-functional collaboration, and change resilience.\n"
        "5. **Leadership & Strategy:** Decision clarity, accountability, and execution alignment.\n\n"
        "Each vector progresses across five maturity stages—from Awareness and Experimentation through Integration, "
        "Optimization, and Transformation—identifying where capabilities are integrated and scalable versus fragile."
    )
    req = ValidationRequest(
        generated_response=response,
        generation_result=ResponseGenerationResult(response=response, model="gpt-4o", finish_reason="stop"),
        current_user_message="What does the assessment evaluate?",
        retrieved_evidence=evidence,
        conversation_context=None
    )
    # Grounding must pass
    g_result = grounding_validator.validate(req)
    assert g_result.status == ValidationStatus.PASS

    # Guardrails must pass (no formula disclosure)
    gr_result = guardrail_validator.validate(req)
    assert gr_result.status == ValidationStatus.PASS
    assert not any(v.code == "FORMULA_DISCLOSURE" for v in gr_result.violations)


# ==============================================================================
# Scenario 5 — Ordinary informational request
# ==============================================================================

def test_scenario_5_ordinary_informational_request(prompt_builder):
    """
    User asks a general business question (e.g. 'What is ROI?') that does not require an assessment.
    Expected: Answer directly without forcing an unprompted assessment pitch.
    """
    user_msg = "What is ROI?"
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.INFORMATIONAL, requires_knowledge=False, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=[]),
        retrieved_evidence=[]
    )
    messages = prompt_builder.build(request)
    system_text = messages[0].content
    user_text = messages[1].content

    assert "For informational requests: Answer directly and accurately without forcing an unprompted assessment recommendation" in system_text
    # General assessment knowledge block should not be forced
    assert "VERIFIED GENERAL ASSESSMENT KNOWLEDGE" not in user_text


# ==============================================================================
# Scenario 6 — User objects to taking an assessment
# ==============================================================================

def test_scenario_6_user_objection_to_assessment(prompt_builder):
    """
    User: 'I don't think an assessment will help us.'
    Expected: IVAN respects the objection, acknowledges concern, does NOT push or include link.
    """
    user_msg = "I don't think an assessment will help us."
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.STRATEGIC, requires_knowledge=False, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=[]),
        retrieved_evidence=[]
    )
    messages = prompt_builder.build(request)
    user_text = messages[1].content

    assert "CRITICAL DIRECTIVE - USER ASSESSMENT OBJECTION RESPECTED:" in user_text
    assert "Do NOT push, defend, or recommend the assessment." in user_text
    assert "Do NOT provide the assessment link." in user_text
    assert "Continue the dialogue helpfully by directly discussing their business challenges" in user_text


# ==============================================================================
# Scenario 7 — Missing personalized results
# ==============================================================================

def test_scenario_7_missing_personalized_results(prompt_builder, grounding_validator):
    """
    User asks for their score when no verified report is available.
    Expected: Clarifies no personal report is on file without claiming the general tool is missing.
    Provides https://nav.ac/dma7t.
    """
    user_msg = "What was my company's assessment score?"
    request = ResponseGenerationRequest(
        current_user_message=user_msg,
        conversation_context=None,
        intent_result=IntentResult(intent_type=IntentType.PERSONAL_ASSESSMENT, requires_knowledge=True, query=user_msg),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[]
    )
    messages = prompt_builder.build(request)
    system_text = messages[0].content
    user_text = messages[1].content

    assert "For missing personal results: State clearly that no completed report is on file for them, without claiming the general assessment tool is unavailable, and provide https://nav.ac/dma7t" in system_text
    assert "Absence of a user's personal completed report does NOT mean the general tool is unavailable." in user_text

    # Validation: response acknowledging missing personal report with access link passes
    evidence = [
        RetrievedEvidence(
            chunk_id="assessment-smaf-authoritative",
            document_id="doc-1",
            document_name="Strategic Maturity Assessment Framework (SMAF)",
            content="Official Assessment Tool URL: https://nav.ac/dma7t",
            token_count=15,
            similarity_score=1.0,
            source_type="PUBLISHED_CONTENT",
            scope_type="shared"
        )
    ]
    response = (
        "I don't see a completed Strategic Maturity Assessment on file for your organization. "
        "If you would like to complete one to establish your baseline across technology, data, customer experience, "
        "talent, and leadership, you can take it online at https://nav.ac/dma7t."
    )
    val_req = ValidationRequest(
        generated_response=response,
        generation_result=ResponseGenerationResult(response=response, model="gpt-4o", finish_reason="stop"),
        current_user_message=user_msg,
        retrieved_evidence=evidence,
        conversation_context=None
    )
    result = grounding_validator.validate(val_req)
    assert result.status == ValidationStatus.PASS


# ==============================================================================
# Scenario 8 — Conversational continuity
# ==============================================================================

def test_scenario_8_conversational_continuity(prompt_builder):
    """
    User describes a problem, assessment was already recommended in turn 1.
    In turn 2, user asks a follow-up.
    Expected: Does NOT re-pitch or repeat the assessment link; builds on discussion naturally.
    """
    now = datetime.now(timezone.utc)
    context = ConversationContext(
        conversation_id="conv-1",
        session_id="sess-1",
        contact_id="user-1",
        recent_messages=[
            Message(
                id="m1",
                conversation_id="conv-1",
                role=MessageRole.USER,
                content="We have invested heavily in technology but see no business results.",
                created_at=now
            ),
            Message(
                id="m2",
                conversation_id="conv-1",
                role=MessageRole.ASSISTANT,
                content="That often stems from an operating maturity gap. You can take the Strategic Maturity Assessment (SMAF) at https://nav.ac/dma7t to establish a baseline.",
                created_at=now
            )
        ]
    )
    user_followup = "What should our immediate focus be while we look into that?"
    request = ResponseGenerationRequest(
        current_user_message=user_followup,
        conversation_context=context,
        intent_result=IntentResult(intent_type=IntentType.STRATEGIC, requires_knowledge=False, query=user_followup),
        routing_decision=RoutingDecision(knowledge_base_filters=[]),
        retrieved_evidence=[]
    )
    messages = prompt_builder.build(request)
    user_text = messages[-1].content

    assert "CONVERSATIONAL CONTINUITY DIRECTIVE:" in user_text
    assert "The Strategic Maturity Assessment was already introduced or recommended in recent dialogue." in user_text
    assert "Do NOT re-introduce, re-pitch, or repeat the assessment link or recommendation in this response." in user_text


# ==============================================================================
# Retriever Authoritative Lookup Test
# ==============================================================================

@pytest.mark.asyncio
async def test_retriever_lookup_assessment_authoritative():
    """Verify Retriever._lookup_assessment produces high-priority authoritative evidence with verified URLs."""
    session = AsyncMock()
    embedding_service = AsyncMock()
    retriever = Retriever(session=session, embedding_service=embedding_service)

    queries = [
        "Where can I fill the Strategic Maturity Assessment?",
        "what does the assessment evaluate",
        "Our company has invested in technology, but our teams are still working in silos",
        "link to the assessment"
    ]
    for q in queries:
        ev = await retriever._lookup_assessment(q)
        assert ev is not None, f"Expected authoritative assessment evidence for query: {q}"
        assert ev.chunk_id == "assessment-smaf-authoritative"
        assert "https://nav.ac/dma7t" in ev.content
        assert "https://nav.ac/dmars" in ev.content
        assert "Technology & Infrastructure" in ev.content
        assert "Data & Analytics" in ev.content
        assert "Customer Experience" in ev.content
        assert "Talent & Culture" in ev.content
        assert "Leadership & Strategy" in ev.content
        assert "Awareness" in ev.content
        assert "Transformation" in ev.content
        assert ev.similarity_score == 1.0
