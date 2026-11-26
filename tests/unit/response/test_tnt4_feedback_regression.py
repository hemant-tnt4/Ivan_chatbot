"""Regression coverage for TNT4 operating-model and digital-twin advisory guidance."""

import pytest

from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.retrieval.retriever import Retriever
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import ValidationRequest, ValidationStatus


def _canonical_prompt():
    return PromptLoader().load()


def test_canonical_prompt_covers_tnt4_structure_without_inventing_details():
    prompt = _canonical_prompt()

    assert "TNT4 ORGANIZATION & DIGITAL-TWIN ADVISORY" in prompt
    assert "AI agents and workflows" in prompt
    assert "human orchestration" in prompt
    assert "Do not invent headcount, employee identities, or office addresses." in prompt
    assert "virtual corporate tour" in prompt
    assert "do not repeat the offer on every follow-up" in prompt


def test_canonical_prompt_connects_assessment_to_advisory_and_preserves_score_safeguards():
    prompt = _canonical_prompt()

    assert "suitable AI delegation, human oversight, accountability and ownership" in prompt
    assert "the assessment does not itself build or deploy a digital twin" in prompt
    assert "distinct from the Strategic Maturity Score" in prompt
    assert "unless its report contains the active veto_protocol field" in prompt
    assert "Do not invent or disclose formulas, weights, or arithmetic." in prompt


@pytest.mark.parametrize(
    "query",
    [
        "Explain TNT4 team structure?",
        "What is TNT4's team structure?",
        "How does TNT4 operate?",
        "How many people work at TNT4?",
        "Is TNT4 an AI-first company?",
        "Can I take a virtual tour of TNT4?",
    ],
)
def test_company_response_context_includes_ai_first_facts(query):
    builder = ResponsePromptBuilder(ivan_prompt=_canonical_prompt())
    messages = builder.build(
        ResponseGenerationRequest(
            current_user_message=query,
            intent_result=IntentResult(
                intent_type=IntentType.COMPANY,
                query=query,
                confidence=0.9,
            ),
        )
    )

    prompt_content = "\n".join(message.content for message in messages)
    assert "AI agents and workflows perform a substantial share of day-to-day work" in prompt_content
    assert "Ivan is one of TNT4's AI agents" in prompt_content
    assert "Nav lives in the San Francisco Bay Area and is happy to meet" in prompt_content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "Explain TNT4 team structure?",
        "What is TNT4's team structure?",
        "How does TNT4 operate?",
        "How many people work at TNT4?",
        "Is TNT4 an AI-first company?",
        "Can I take a virtual tour of TNT4?",
        "How is TNT4's AI-first team structured?",
        "How many employees does TNT4 have?",
        "How many employees does your company have?",
        "Can I get a virtual corporate tour?",
        "Can I meet Nav in the Bay Area?",
        "Is your team remote or colocated?",
    ],
)
async def test_authoritative_company_lookup_covers_team_tour_and_meeting_questions(query):
    retriever = Retriever(session=None, embedding_service=None, youtube_service=object())

    evidence = await retriever._lookup_tnt4_company(query)

    assert evidence is not None
    assert "AI agents and workflows" in evidence.content
    assert "Ivan is one of TNT4's AI agents" in evidence.content
    assert "Nav lives in the San Francisco Bay Area" in evidence.content
    assert "virtual corporate tour" in evidence.content


@pytest.mark.asyncio
async def test_authoritative_company_lookup_does_not_claim_facts_about_users_remote_team():
    retriever = Retriever(session=None, embedding_service=None, youtube_service=object())

    evidence = await retriever._lookup_tnt4_company("Is our team remote or colocated?")

    assert evidence is None


def test_digital_twin_followup_retains_context_and_booking_consent_boundary():
    context = ConversationContext(
        conversation_id="feedback-23-24",
        session_id="feedback-23-24",
        recent_messages=[
            Message(
                id="m1",
                conversation_id="feedback-23-24",
                role=MessageRole.USER,
                content="How does TNT4 use AI in its operations?",
                created_at="2026-01-01T00:00:00",
            ),
            Message(
                id="m2",
                conversation_id="feedback-23-24",
                role=MessageRole.ASSISTANT,
                content="TNT4 uses an AI-first operating approach with human orchestration.",
                created_at="2026-01-01T00:00:01",
            ),
        ],
    )
    builder = ResponsePromptBuilder(ivan_prompt=_canonical_prompt())
    messages = builder.build(
        ResponseGenerationRequest(
            current_user_message="How does the assessment inform digital-twin advisory?",
            conversation_context=context,
            intent_result=IntentResult(
                intent_type=IntentType.STRATEGIC,
                query="How does the assessment inform digital-twin advisory?",
                topics=["smaf", "ai_governance"],
                confidence=0.9,
            ),
        )
    )

    assert any("AI-first operating approach" in message.content for message in messages)
    assert "How does the assessment inform digital-twin advisory?" in messages[-1].content
    assert "Commercial interest is NOT booking consent." in messages[0].content
    assert "Questions about meeting availability are not booking authorization" in messages[0].content
    assert "explicit appointment requests must continue through the existing booking workflow" in messages[0].content


def test_unsupported_headcount_claim_fails_when_kb_evidence_is_missing():
    response = "TNT4 has 42 employees."
    request = ValidationRequest(
        generated_response=response,
        generation_result=ResponseGenerationResult(
            response=response,
            model="test",
            finish_reason="stop",
        ),
        current_user_message="How many employees does TNT4 have?",
        retrieved_evidence=[],
    )

    result = GroundingValidator().validate(request)

    assert result.status == ValidationStatus.FAIL
    assert any(
        violation.code == "NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST"
        for violation in result.violations
    )
