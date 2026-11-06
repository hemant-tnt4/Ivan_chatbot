"""Regression tests for Section 2.1: Credibility, Testimonials & External Validation.

Covers:
1. "What do people say about Nav?" retrieves canonical testimonials.
2. "Does Nav have any testimonials?" retrieves canonical testimonials.
3. "What feedback has Nav received?" retrieves canonical testimonials.
4. "What do industry leaders think about Nav?" retrieves canonical testimonials.
5. "Can you share some external validation?" retrieves canonical testimonials.
6. "Why should I trust Nav?" retrieves canonical testimonials.
7. Negative feedback query triggers credibility_negative_feedback intent and routing.
8. Negative feedback prompt injects natural firsthand perception, skepticism acknowledgment, and "Don't tell me you've never failed. 😉".
9. Negative feedback prompt includes verified sources (navthethi.com, LinkedIn, The Nav Thethi Show).
10. Negative feedback prompt closes with invitation for firsthand evaluation of frameworks.
11. Terminology: no "client" or "customer" from Nav's perspective in prompt directives.
12. Terminology: prompt enforces "partners", "executive partners", "organizations", "business leaders".
13. Terminology: standard industry terms (Customer Experience, CX, customer journeys, CAC, churn) preserved.
14. Terminology: negative feedback directive strictly prohibits "client" and "customer" from Nav's perspective.
15. "Why should I not hire Nav?" strictly mandates "beyond my pay grade" (never "beyond my scope") and partner fit.
16. Multi-turn continuity: follow-up testimonial queries maintain accurate attribution.
17. Inquiries about professional partners ("What do his professional partners say about him?") route to testimonials, not personal privacy.
18. "Who are Nav's partners?" routes to business/professional partners, not personal privacy.
19. Canonical testimonials chunk contains exact verified executive leaders: Donavan Neale-May, Bill Schmarzo, Olga Mack, Tabitha Dunn, Jeffrey Hayzlett.
20. Em dash elimination in testimonial content and directives.
"""

import pytest
import re
from unittest.mock import patch, MagicMock

from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisInput
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import (
    IntentResult,
    IntentType,
    KnownTopic,
    NavConcernCategory,
    NavConcernClassification,
)
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, ScopeType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult


CANONICAL_LEADERS = [
    ("Donavan Neale-May", "CEO of CMO Council"),
    ("Bill Schmarzo", "CTO of Dell"),
    ("Olga Mack", "CEO of TermScout"),
    ("Tabitha Dunn", "CCO of Hitachi"),
    ("Jeffrey Hayzlett", "Founder of C-suite Network"),
]


@pytest.fixture
def intent_analyzer():
    return IntentAnalyzer()


@pytest.fixture
def kb_router():
    return KBRouter()


@pytest.fixture
def prompt_builder():
    raw_prompt = PromptLoader().load()
    return ResponsePromptBuilder(ivan_prompt=raw_prompt)


# =========================================================================
# Scenario 1 to 6: Retrieval & Intent for Credibility / Testimonials
# =========================================================================

@pytest.mark.asyncio
async def test_01_query_what_do_people_say_about_nav_retrieves_canonical_testimonials(db_session, intent_analyzer):
    """1. 'What do people say about Nav?' retrieves canonical testimonials."""
    input_data = IntentAnalysisInput(
        current_message="What do people say about Nav?",
        available_knowledge_bases=["Nav Persona", "Website Export", "Company"]
    )
    result = await intent_analyzer.analyze(input_data)
    assert result.intent_type == IntentType.PERSONA
    assert result.requires_knowledge is True
    assert result.metadata.get("credibility_inquiry") is True

    retriever = Retriever(session=db_session, embedding_service=MagicMock())
    evidence = await retriever._lookup_credibility_and_testimonials("What do people say about Nav?")
    assert evidence is not None
    assert evidence.chunk_id == "persona-testimonials-canonical"
    for name, org in CANONICAL_LEADERS:
        assert name in evidence.content
        assert org in evidence.content


@pytest.mark.asyncio
async def test_02_query_does_nav_have_testimonials_retrieves_canonical_testimonials(db_session, intent_analyzer):
    """2. 'Does Nav have any testimonials?' retrieves canonical testimonials."""
    input_data = IntentAnalysisInput(
        current_message="Does Nav have any testimonials?",
        available_knowledge_bases=["Nav Persona", "Website Export"]
    )
    result = await intent_analyzer.analyze(input_data)
    assert result.intent_type == IntentType.PERSONA
    assert result.requires_knowledge is True

    retriever = Retriever(session=db_session, embedding_service=MagicMock())
    evidence = await retriever._lookup_credibility_and_testimonials("Does Nav have any testimonials?")
    assert evidence is not None
    assert "Bill Schmarzo" in evidence.content
    assert "Tabitha Dunn" in evidence.content


@pytest.mark.asyncio
async def test_03_query_what_feedback_has_nav_received_retrieves_canonical_testimonials(db_session, intent_analyzer):
    """3. 'What feedback has Nav received?' retrieves canonical testimonials."""
    input_data = IntentAnalysisInput(
        current_message="What feedback has Nav received?",
        available_knowledge_bases=["Nav Persona"]
    )
    result = await intent_analyzer.analyze(input_data)
    assert result.intent_type == IntentType.PERSONA

    retriever = Retriever(session=db_session, embedding_service=MagicMock())
    evidence = await retriever._lookup_credibility_and_testimonials("What feedback has Nav received?")
    assert evidence is not None
    assert "Jeffrey Hayzlett" in evidence.content


@pytest.mark.asyncio
async def test_04_query_what_do_industry_leaders_think_about_nav_retrieves_canonical_testimonials(db_session, intent_analyzer):
    """4. 'What do industry leaders think about Nav?' retrieves canonical testimonials."""
    input_data = IntentAnalysisInput(
        current_message="What do industry leaders think about Nav?",
        available_knowledge_bases=["Nav Persona"]
    )
    result = await intent_analyzer.analyze(input_data)
    assert result.intent_type == IntentType.PERSONA

    retriever = Retriever(session=db_session, embedding_service=MagicMock())
    evidence = await retriever._lookup_credibility_and_testimonials("What do industry leaders think about Nav?")
    assert evidence is not None
    assert "Donavan Neale-May" in evidence.content
    assert "Olga Mack" in evidence.content


@pytest.mark.asyncio
async def test_05_query_external_validation_retrieves_canonical_testimonials(db_session, intent_analyzer):
    """5. 'Can you share some external validation?' retrieves canonical testimonials."""
    input_data = IntentAnalysisInput(
        current_message="Can you share some external validation?",
        available_knowledge_bases=["Nav Persona"]
    )
    result = await intent_analyzer.analyze(input_data)
    assert result.intent_type == IntentType.PERSONA

    retriever = Retriever(session=db_session, embedding_service=MagicMock())
    evidence = await retriever._lookup_credibility_and_testimonials("Can you share some external validation?")
    assert evidence is not None
    assert "persona-testimonials-canonical" == evidence.chunk_id


@pytest.mark.asyncio
async def test_06_query_why_should_i_trust_nav_retrieves_canonical_testimonials(db_session, intent_analyzer):
    """6. 'Why should I trust Nav?' and 'What makes Nav credible?' retrieve canonical testimonials."""
    retriever = Retriever(session=db_session, embedding_service=MagicMock())
    for q in ["Why should I trust Nav?", "What makes Nav credible?", "Has Nav worked with respected industry leaders?"]:
        evidence = await retriever._lookup_credibility_and_testimonials(q)
        assert evidence is not None, f"Failed for {q}"
        assert "Bill Schmarzo" in evidence.content


@pytest.mark.asyncio
async def test_deterministic_credibility_concern_retrieves_canonical_evidence(db_session):
    retriever = Retriever(session=db_session, embedding_service=MagicMock())
    concern = NavConcernClassification(
        category=NavConcernCategory.CREDIBILITY_CONCERN,
        confidence=0.96,
    )

    evidence = await retriever._lookup_credibility_and_testimonials(
        "I don't trust Nav.", nav_concern=concern
    )

    assert evidence is not None
    assert evidence.chunk_id == "persona-testimonials-canonical"


def test_prompt_builder_uses_typed_concern_for_semantic_variations(prompt_builder):
    concern = NavConcernClassification(
        category=NavConcernCategory.REPORTED_DISSATISFACTION,
        confidence=0.96,
    )
    request = ResponseGenerationRequest(
        current_user_message="I heard someone was unhappy with Nav's work.",
        intent_result=IntentResult(
            intent_type=IntentType.CONVERSATIONAL,
            query="I heard someone was unhappy with Nav's work.",
            nav_concern=concern,
        ),
    )

    messages = prompt_builder.build(request)
    user_message = next(message.content for message in messages if message.role.value == "user")

    assert "NAV PROFESSIONAL CONCERN (REPORTED_DISSATISFACTION)" in user_message
    assert "Treat the user's report as unverified" in user_message


def test_invalid_optional_llm_concern_does_not_invalidate_legacy_intent():
    analyzer = IntentAnalyzer()
    parsed = analyzer._parse_intent_response(
        '{"intent_type":"informational","query":"Who is Nav?",'
        '"confidence":0.9,"requires_knowledge":true,"nav_concern":{"category":"bogus"}}'
    )

    assert parsed["intent_type"] == "informational"
    assert parsed["nav_concern"] is None


# =========================================================================
# Scenario 7 to 10: Negative Feedback Handling
# =========================================================================

@pytest.mark.asyncio
async def test_07_negative_feedback_intent_detection_and_routing(intent_analyzer, kb_router):
    """7. Negative feedback query triggers credibility_negative_feedback intent and routing."""
    for q in [
        "I have read negative things about Nav online. Why should I trust him?",
        "I saw some bad reviews about Nav online",
        "People online say negative things about Nav",
    ]:
        input_data = IntentAnalysisInput(
            current_message=q,
            available_knowledge_bases=["Nav Persona", "Website Export"]
        )
        result = await intent_analyzer.analyze(input_data)
        assert result.intent_type == IntentType.PERSONA, f"Failed intent for {q}"
        assert result.metadata.get("negative_feedback") is True, f"Failed metadata for {q}"

        topics = kb_router._infer_topics_from_query(q)
        assert KnownTopic.NAV_PERSONA in topics, f"Failed topic routing for {q}"


def test_08_negative_feedback_prompt_directives_and_humorous_line(prompt_builder):
    """8. Negative feedback prompt injects natural firsthand perception and 'Don't tell me you've never failed. 😉'."""
    request = ResponseGenerationRequest(
        current_user_message="I have read negative things about Nav online. Why should I trust him?",
    )
    messages = prompt_builder.build(request)
    user_msg = next(m.content for m in messages if m.role.value == "user")
    sys_msg = next(m.content for m in messages if m.role.value == "system")

    assert "CRITICAL DIRECTIVE - NEGATIVE FEEDBACK & ONLINE CRITICISM HANDLING:" in user_msg
    assert "Don't tell me you've never failed. 😉" in user_msg
    assert "firsthand before forming a perception" in user_msg
    assert "CREDIBILITY, TESTIMONIALS & EXTERNAL VALIDATION POLICY:" in sys_msg


def test_09_negative_feedback_includes_verified_links(prompt_builder):
    """9. Negative feedback prompt includes verified sources (navthethi.com, LinkedIn, The Nav Thethi Show)."""
    request = ResponseGenerationRequest(
        current_user_message="I saw some bad reviews about Nav online. How do I know he is legitimate?",
    )
    messages = prompt_builder.build(request)
    user_msg = next(m.content for m in messages if m.role.value == "user")

    assert "navthethi.com" in user_msg
    assert "LinkedIn" in user_msg
    assert "The Nav Thethi Show" in user_msg


def test_10_negative_feedback_closes_with_firsthand_evaluation_invitation(prompt_builder):
    """10. Negative feedback prompt closes with invitation for firsthand evaluation of frameworks."""
    request = ResponseGenerationRequest(
        current_user_message="Someone told me Nav is overhyped and has bad press online.",
    )
    messages = prompt_builder.build(request)
    user_msg = next(m.content for m in messages if m.role.value == "user")

    assert "Firsthand Evaluation Invitation" in user_msg
    assert "frameworks and thinking firsthand" in user_msg
    assert "Never be defensive, argumentative, or dismissive" in user_msg


# =========================================================================
# Scenario 11 to 14: Nav's Relationship Terminology
# =========================================================================

def test_11_terminology_no_client_or_customer_from_nav_perspective(prompt_builder):
    """11. Terminology: no 'client' or 'customer' from Nav's perspective in prompt directives."""
    request = ResponseGenerationRequest(
        current_user_message="What do clients say about Nav's work?",
    )
    messages = prompt_builder.build(request)
    user_msg = next(m.content for m in messages if m.role.value == "user")
    sys_msg = next(m.content for m in messages if m.role.value == "system")

    assert "TERMINOLOGY DIRECTIVE (NAV'S BUSINESS RELATIONSHIPS):" in user_msg
    assert "do NOT use 'client' or 'customer'" in user_msg
    assert "do NOT use 'client' or 'customer'" in sys_msg


def test_12_terminology_uses_partners_and_organizations(prompt_builder):
    """12. Terminology: prompt enforces 'partners', 'executive partners', 'organizations', 'business leaders'."""
    request = ResponseGenerationRequest(
        current_user_message="Who are Nav's partners and who does he work with?",
    )
    messages = prompt_builder.build(request)
    user_msg = next(m.content for m in messages if m.role.value == "user")

    assert "partners" in user_msg
    assert "executive partners" in user_msg
    assert "organizations" in user_msg
    assert "business leaders" in user_msg


def test_13_terminology_cx_and_industry_terms_preserved(prompt_builder):
    """13. Terminology: standard industry terms (Customer Experience, CX, customer journeys, CAC, churn) preserved."""
    request = ResponseGenerationRequest(
        current_user_message="Tell me about Nav's experience with CX and customer journeys.",
    )
    messages = prompt_builder.build(request)
    user_msg = next(m.content for m in messages if m.role.value == "user")

    assert "Customer Experience / CX" in user_msg
    assert "customer journeys" in user_msg
    assert "must remain untouched" in user_msg


def test_14_terminology_in_negative_feedback_responses(prompt_builder):
    """14. Terminology: negative feedback directive strictly prohibits 'client' and 'customer' from Nav's perspective."""
    request = ResponseGenerationRequest(
        current_user_message="I have read negative things about Nav online.",
    )
    messages = prompt_builder.build(request)
    user_msg = next(m.content for m in messages if m.role.value == "user")

    assert "Never use 'client' or 'customer' from Nav's perspective" in user_msg


# =========================================================================
# Scenario 15: "Why Should I Not Hire Nav?"
# =========================================================================

def test_15_why_should_i_not_hire_nav_uses_beyond_my_pay_grade_not_beyond_my_scope(prompt_builder):
    """15. 'Why should I not hire Nav?' strictly mandates 'beyond my pay grade' (never 'beyond my scope')."""
    for q in [
        "Why should I not hire Nav?",
        "Why shouldn't I hire Nav?",
        "When is Nav not the right fit?",
        "Why not hire Nav?",
    ]:
        request = ResponseGenerationRequest(current_user_message=q)
        messages = prompt_builder.build(request)
        user_msg = next(m.content for m in messages if m.role.value == "user")

        assert "beyond my pay grade" in user_msg, f"Missing 'beyond my pay grade' for {q}"
        assert "NEVER use 'beyond my scope'" in user_msg, f"Failed prohibition for {q}"
        assert "vanity AI projects" in user_msg
        assert "human veto protocols" in user_msg


# =========================================================================
# Scenario 16 to 20: Multi-Turn, Privacy Boundaries, Attributions & Style
# =========================================================================

@pytest.mark.asyncio
async def test_16_multiturn_testimonial_continuity_preserves_attribution(db_session):
    """16. Multi-turn continuity: follow-up testimonial queries maintain accurate attribution."""
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)

    req1 = QARequest(
        question="What do people say about Nav?",
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Bill Schmarzo, CTO of Dell and CIO of Hitachi, noted that Nav stays focused on how technology drives human and business outcomes. Tabitha Dunn, CCO of Hitachi, also praised how he grounds digital strategy in real human experience.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res1 = await orchestrator.answer(req1)
        assert res1.status == QAStatus.SUCCESS
        assert "Bill Schmarzo" in res1.answer

    req2 = QARequest(
        question="Are there any other recommendations from enterprise leaders?",
        session_id=guest_session.session_id
    )

    with patch.object(orchestrator, "_generate_response") as mock_gen:
        mock_gen.return_value = ResponseGenerationResult(
            response="Yes, Donavan Neale-May, CEO of CMO Council, praised Nav's research work and columns, noting it's a pleasure to have him on their board. Jeffrey Hayzlett, Founder of C-suite Network and CMO of Kodak, also highlighted his ability to align AI transformation with measurable business outcomes.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        res2 = await orchestrator.answer(req2)
        assert res2.status == QAStatus.SUCCESS
        assert "Donavan Neale-May" in res2.answer
        assert "Jeffrey Hayzlett" in res2.answer


@pytest.mark.asyncio
async def test_17_professional_partners_query_does_not_trigger_personal_privacy(intent_analyzer):
    """17. Inquiries about professional partners route to testimonials, not personal privacy."""
    q = "What do his professional partners say about him?"
    input_data = IntentAnalysisInput(
        current_message=q,
        available_knowledge_bases=["Nav Persona", "Website Export"]
    )
    result = await intent_analyzer.analyze(input_data)

    assert result.intent_type == IntentType.PERSONA
    assert result.metadata.get("personal_privacy") is not True
    assert result.metadata.get("off_topic") is not True
    assert result.metadata.get("credibility_inquiry") is True


@pytest.mark.asyncio
async def test_18_who_are_navs_partners_does_not_trigger_personal_privacy(intent_analyzer):
    """18. 'Who are Nav's partners?' routes to business/professional partners, not personal privacy."""
    for q in ["Who are Nav's partners?", "Who are Nav's partners and clients?"]:
        input_data = IntentAnalysisInput(
            current_message=q,
            available_knowledge_bases=["Nav Persona"]
        )
        result = await intent_analyzer.analyze(input_data)

        assert result.metadata.get("personal_privacy") is not True, f"Triggered privacy for {q}"
        assert result.metadata.get("off_topic") is not True, f"Triggered off_topic for {q}"
        assert result.intent_type in (IntentType.PERSONA, IntentType.STRATEGIC)


@pytest.mark.asyncio
async def test_19_canonical_testimonials_contain_exact_verified_leaders(db_session):
    """19. Canonical testimonials chunk contains exact verified executive leaders."""
    retriever = Retriever(session=db_session, embedding_service=MagicMock())
    evidence = await retriever._lookup_credibility_and_testimonials("testimonials")
    assert evidence is not None

    expected_leaders = [
        ("Donavan Neale-May", "CEO of CMO Council"),
        ("Bill Schmarzo", "CTO of Dell, CIO of Hitachi"),
        ("Olga Mack", "CEO of TermScout"),
        ("Tabitha Dunn", "CCO of Hitachi, Chair of CXPA"),
        ("Jeffrey Hayzlett", "Founder of C-suite Network, CMO of Kodak"),
    ]

    for name, title in expected_leaders:
        assert name in evidence.content, f"Missing {name} in canonical testimonials"
        assert title in evidence.content, f"Missing {title} in canonical testimonials"


@pytest.mark.asyncio
async def test_20_em_dash_elimination_in_testimonials_and_credibility_evidence(db_session, prompt_builder):
    """20. Em dash elimination in testimonial content and directives."""
    retriever = Retriever(session=db_session, embedding_service=MagicMock())
    evidence = await retriever._lookup_credibility_and_testimonials("Can you share testimonials?")
    assert evidence is not None
    assert "\u2014" not in evidence.content, "Em dash found in canonical testimonial evidence"

    req = ResponseGenerationRequest(current_user_message="What do people say about Nav?")
    messages = prompt_builder.build(req)
    user_msg = next(m.content for m in messages if m.role.value == "user")
    assert "Do NOT use em dashes" in user_msg
