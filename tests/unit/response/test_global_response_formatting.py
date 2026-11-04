"""Tests for global response formatting, headlines, bullets, selective emphasis, and markdown integrity."""

import re
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.booking.service import AppointmentBookingService, BookingResponseCategory
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.llm.gateway import LLMGateway
from app.llm.schemas import LLMResponse, LLMUsage
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.response.generator import ResponseGenerator
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ExternalState, ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.guardrail_validator import GuardrailValidator
from app.response_validation.role_policy_validator import RolePolicyValidator
from app.response_validation.schemas import ValidationRequest, ValidationStatus
from app.response_validation.structural_validator import StructuralValidator
from app.retrieval.schemas import RetrievedEvidence


@pytest.fixture
def canonical_prompt():
    """Load canonical Ivan prompt."""
    return PromptLoader().load()


@pytest.fixture
def prompt_builder(canonical_prompt):
    """Provide ResponsePromptBuilder initialized with canonical prompt."""
    return ResponsePromptBuilder(ivan_prompt=canonical_prompt)


@pytest.fixture
def structural_validator():
    """Provide StructuralValidator instance."""
    return StructuralValidator()


@pytest.fixture
def guardrail_validator():
    """Provide GuardrailValidator instance."""
    return GuardrailValidator()


@pytest.fixture
def role_policy_validator():
    """Provide RolePolicyValidator instance."""
    return RolePolicyValidator()


@pytest.fixture
def grounding_validator():
    """Provide GroundingValidator instance."""
    return GroundingValidator()


def create_validation_request(
    response_text: str,
    user_message: str = "Hello",
    retrieved_evidence: list = None,
    conversation_context: ConversationContext = None,
    intent_result: IntentResult = None,
    routing_decision: RoutingDecision = None,
    external_state: ExternalState = None
) -> ValidationRequest:
    """Helper to construct a fully populated ValidationRequest."""
    gen_result = ResponseGenerationResult(
        response=response_text,
        model="gpt-4o-mini",
        finish_reason="stop"
    )
    return ValidationRequest(
        generated_response=response_text,
        generation_result=gen_result,
        current_user_message=user_message,
        retrieved_evidence=retrieved_evidence or [],
        conversation_context=conversation_context,
        intent_result=intent_result,
        routing_decision=routing_decision,
        external_state=external_state
    )


# ---------------------------------------------------------------------------
# Test 1 — Structured explanation
# ---------------------------------------------------------------------------

def test_test_1_structured_explanation(prompt_builder, structural_validator, guardrail_validator):
    """
    Test 1: Structured explanation
    Input: 'What are the benefits of AI in customer experience?'
    Expected:
    - Clear, bold heading where appropriate.
    - Multiple benefits presented as readable bullet points.
    - Important phrases emphasized selectively.
    """
    request = ResponseGenerationRequest(
        current_user_message="What are the benefits of AI in customer experience?"
    )
    messages = prompt_builder.build(request)
    system_content = messages[0].content

    # 1. Verify prompt directives enforce bold headlines, bullets, and selective bolding
    assert "GLOBAL RESPONSE FORMATTING RULES" in system_content
    assert "Bold headlines and short section headings" in system_content
    assert "Use bullet points ('- ') when presenting multiple recommendations, options, benefits, risks" in system_content
    assert "Bold important phrases, key recommendations, relevant conclusions, and labels selectively" in system_content

    # 2. Sample response exhibiting the required structured explanation format
    sample_response = (
        "**Key Benefits of AI in Customer Experience**\n\n"
        "Integrating AI into customer experience workflows delivers measurable operational impact:\n"
        "- **Faster response times**: Automated triage routes and resolves routine inquiries immediately without queue delays.\n"
        "- **Context-aware personalization**: Unified data hubs equip human agents with customer history and recommended next actions.\n"
        "- **Operational cost reduction**: Deflecting high-frequency repetitive questions lowers the average cost per resolved ticket.\n"
        "- **Continuous sentiment monitoring**: Real-time signal detection flags at-risk accounts before churn occurs."
    )

    # 3. Check bold heading
    first_line = sample_response.strip().split("\n")[0]
    assert re.match(r"^\*\*[^*]+\*\*$", first_line) is not None
    assert "Benefits of AI in Customer Experience" in first_line

    # 4. Check multiple benefits formatted as readable bullets
    bullet_lines = [line.strip() for line in sample_response.split("\n") if line.strip().startswith("- ")]
    assert len(bullet_lines) >= 3

    # 5. Check selective bolding within bullets (important phrase highlighted, not whole line)
    for bullet in bullet_lines:
        match = re.match(r"^-\s+\*\*([^*]+)\*\*:\s+(.+)$", bullet)
        assert match is not None, f"Bullet not formatted with selective bolding: {bullet}"
        highlighted_phrase = match.group(1)
        rest_of_bullet = match.group(2)
        assert len(highlighted_phrase.split()) <= 6, "Highlighted phrase should be a concise label or key phrase"
        assert len(rest_of_bullet) > 10, "Bullet content should contain explanatory text"

    # 6. Verify valid Markdown: bold markers paired, no malformed syntax
    bold_markers_count = sample_response.count("**")
    assert bold_markers_count % 2 == 0, "Bold markers must be properly paired"

    # 7. Structural and guardrail validation
    val_req = create_validation_request(
        response_text=sample_response,
        user_message=request.current_user_message
    )
    struct_res = structural_validator.validate(val_req)
    assert struct_res.status in (ValidationStatus.PASS, ValidationStatus.WARNING)

    gr_res = guardrail_validator.validate(val_req)
    assert gr_res.status == ValidationStatus.PASS


# ---------------------------------------------------------------------------
# Test 2 — Multiple recommendations
# ---------------------------------------------------------------------------

def test_test_2_multiple_recommendations(prompt_builder, structural_validator, guardrail_validator, role_policy_validator):
    """
    Test 2: Multiple recommendations
    Input: 'How should we start implementing AI in our CX department?'
    Expected:
    - Recommendations separated into readable bullets or numbered steps.
    - Key recommendations are highlighted.
    - Response remains consultative and consistent with Ivan's persona.
    """
    request = ResponseGenerationRequest(
        current_user_message="How should we start implementing AI in our CX department?"
    )
    messages = prompt_builder.build(request)
    system_content = messages[0].content

    # Verify prompt instructs numbered lists for sequences and processes
    assert "Use numbered lists ('1. ', '2. ') when explaining a sequence of steps, an ordered process" in system_content

    # Sample response exhibiting the required consultative recommendation format
    sample_response = (
        "**Recommended CX AI Implementation Roadmap**\n\n"
        "To implement AI effectively in your CX department without creating disconnected tooling, focus on operational readiness and governance:\n\n"
        "1. **Audit existing customer touchpoints**: Identify which inquiry channels (email, phone, live chat) suffer from the highest volume of repetitive manual sorting.\n"
        "2. **Establish human veto controls**: Define explicit thresholds where AI suggestions must be reviewed and approved by human agents before dispatch.\n"
        "3. **Pilot on high-frequency, low-variance queries**: Start by automating routine status requests or FAQ lookups to validate accuracy before expanding to account management.\n"
        "4. **Measure resolution yield on the P&L**: Track cost-per-contact reduction and first-contact resolution rather than raw volume of AI interactions.\n\n"
        "Where is your team currently seeing the biggest operational bottleneck in customer support?"
    )

    # 1. Numbered steps check
    step_lines = [line.strip() for line in sample_response.split("\n") if re.match(r"^\d+\.\s+", line.strip())]
    assert len(step_lines) >= 3

    # 2. Key recommendations highlighted
    for step in step_lines:
        match = re.match(r"^\d+\.\s+\*\*([^*]+)\*\*:\s+(.+)$", step)
        assert match is not None, f"Numbered step not formatted with highlighted recommendation: {step}"
        label = match.group(1)
        assert len(label.split()) <= 7, "Recommendation label should be concise"

    # 3. Consultative persona preserved (advisory question, no finished deliverable)
    assert "Where is your team currently seeing the biggest operational bottleneck" in sample_response
    assert not any(forbidden in sample_response.lower() for forbidden in ["subject:", "dear ", "sincerely,", "def ", "class "])

    # 4. Validations
    val_req = create_validation_request(
        response_text=sample_response,
        user_message=request.current_user_message
    )
    assert structural_validator.validate(val_req).status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert guardrail_validator.validate(val_req).status == ValidationStatus.PASS
    assert role_policy_validator.validate(val_req).status == ValidationStatus.PASS


# ---------------------------------------------------------------------------
# Test 3 — Simple conversational reply
# ---------------------------------------------------------------------------

def test_test_3_simple_conversational_reply(prompt_builder, structural_validator, guardrail_validator):
    """
    Test 3: Simple conversational reply
    Input: 'Thanks, that helps.'
    Expected:
    - Short, natural acknowledgement.
    - No forced heading or unnecessary bullet list.
    """
    request = ResponseGenerationRequest(
        current_user_message="Thanks, that helps."
    )
    messages = prompt_builder.build(request)
    system_content = messages[0].content

    # Verify prompt instruction for conversational responses
    assert "Simple greetings, acknowledgements, short follow-up questions, and natural conversational replies must remain natural, direct, and concise" in system_content
    assert "Do not force headings, bullets, or bold text into every response" in system_content

    # Sample acknowledgement response
    sample_response = "You're very welcome! If there's another challenge or operational area you'd like to explore, feel free to ask."

    # 1. Short, natural response
    words = sample_response.split()
    assert len(words) <= 30

    # 2. No forced headings
    assert not sample_response.startswith("**")
    assert not sample_response.startswith("#")

    # 3. No unnecessary bullet lists
    assert "- " not in sample_response
    assert "1. " not in sample_response

    # 4. Validations
    val_req = create_validation_request(
        response_text=sample_response,
        user_message=request.current_user_message
    )
    assert structural_validator.validate(val_req).status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert guardrail_validator.validate(val_req).status == ValidationStatus.PASS


# ---------------------------------------------------------------------------
# Test 4 — Follow-up with existing context
# ---------------------------------------------------------------------------

def test_test_4_followup_with_existing_context(prompt_builder, structural_validator, guardrail_validator):
    """
    Test 4: Follow-up with existing context
    Input: 'Can you explain the first option in more detail?'
    Expected:
    - Ivan preserves the relevant conversation context.
    - Explanation is formatted clearly without losing continuity.
    """
    context = ConversationContext(
        conversation_id="conv-fmt-ctx-1",
        session_id="sess-fmt-ctx-1",
        recent_messages=[
            Message(
                id="m1",
                conversation_id="conv-fmt-ctx-1",
                role=MessageRole.USER,
                content="What options do we have to upgrade our customer support workflows?",
                created_at="2026-10-29T00:00:00"
            ),
            Message(
                id="m2",
                conversation_id="conv-fmt-ctx-1",
                role=MessageRole.ASSISTANT,
                content=(
                    "**Support Workflow Upgrade Options**\n\n"
                    "Consider these two paths:\n"
                    "- **Automated intent-based triage**: Classify incoming tickets and route them to queues automatically.\n"
                    "- **Agent co-pilot assistance**: Provide human agents with real-time suggested responses from approved documentation."
                ),
                created_at="2026-10-29T00:00:01"
            )
        ]
    )

    request = ResponseGenerationRequest(
        current_user_message="Can you explain the first option in more detail?",
        conversation_context=context
    )
    messages = prompt_builder.build(request)

    # 1. Context preserved in native history turns
    assert len(messages) >= 3
    assert messages[1].role == MessageRole.USER
    assert messages[2].role == MessageRole.ASSISTANT
    assert "Automated intent-based triage" in messages[2].content
    assert messages[-1].role == MessageRole.USER
    assert "Can you explain the first option in more detail?" in messages[-1].content

    # 2. Sample response explaining the first option clearly
    sample_response = (
        "**Automated Intent-Based Triage in Detail**\n\n"
        "Automated intent-based triage analyzes the content of incoming tickets before a human agent opens them, categorizing requests by issue type, customer segment, and urgency.\n\n"
        "Key operational elements:\n"
        "- **Immediate classification**: Incoming messages are evaluated against semantic categories (such as billing disputes, product inquiries, or cancellations) within seconds.\n"
        "- **Intelligent skill routing**: Tickets route directly to specialists based on topic complexity, bypassing general triage queues.\n"
        "- **First-touch resolution**: Straightforward requests like order status checks trigger verified automated responses without human intervention."
    )

    # 3. Verify clear heading, selective bolding, bullet points
    first_line = sample_response.strip().split("\n")[0]
    assert first_line.startswith("**") and first_line.endswith("**")
    bullet_lines = [l.strip() for l in sample_response.split("\n") if l.strip().startswith("- ")]
    assert len(bullet_lines) == 3

    # 4. Validations
    val_req = create_validation_request(
        response_text=sample_response,
        user_message=request.current_user_message,
        conversation_context=context
    )
    assert structural_validator.validate(val_req).status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert guardrail_validator.validate(val_req).status == ValidationStatus.PASS


# ---------------------------------------------------------------------------
# Test 5 — Links and Markdown integrity
# ---------------------------------------------------------------------------

def test_test_5_links_and_markdown_integrity(grounding_validator, structural_validator, guardrail_validator):
    """
    Test 5: Links and Markdown integrity
    Input: Response containing SMAF assessment link.
    Expected:
    - Link remains valid and clickable.
    - Bold formatting does not break the URL or surrounding text.
    """
    sample_response = (
        "**Strategic Maturity Assessment**\n\n"
        "To establish an objective baseline across your organization, evaluate your capabilities using the "
        "Strategic Maturity Assessment Framework: [Take the SMAF Assessment](https://nav.ac/dma7t).\n\n"
        "Key pillars evaluated:\n"
        "- **Technology & Infrastructure**: Enterprise architecture and interoperability.\n"
        "- **Customer Experience**: Journey continuity and personalization readiness."
    )

    # 1. Verify link extraction
    link_pattern = r"\[([^\]]+)\]\((https?://[^\s\)]+)\)"
    matches = re.findall(link_pattern, sample_response)
    assert len(matches) == 1
    anchor, url = matches[0]
    assert anchor == "Take the SMAF Assessment"
    assert url == "https://nav.ac/dma7t"

    # 2. Bold formatting syntax integrity: properly paired asterisks
    assert sample_response.count("**") % 2 == 0
    # Bold markers must not corrupt URL brackets
    assert "**[" not in sample_response or "[**" in sample_response or sample_response.count("**") % 2 == 0

    # 3. Grounding validator check with assessment evidence
    evidence = [
        RetrievedEvidence(
            chunk_id="smaf-assessment-link-001",
            document_id="doc-smaf-1",
            document_name="Strategic Maturity Assessment Framework",
            content="Strategic Maturity Assessment Framework (SMAF) link: https://nav.ac/dma7t",
            token_count=30,
            similarity_score=1.0,
            source_type="PUBLISHED_CONTENT",
            scope_type="shared",
            metadata={"canonical_url": "https://nav.ac/dma7t", "source_url": "https://nav.ac/dma7t"}
        )
    ]
    val_req = create_validation_request(
        response_text=sample_response,
        user_message="Where can I take the assessment?",
        retrieved_evidence=evidence
    )
    assert structural_validator.validate(val_req).status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert guardrail_validator.validate(val_req).status == ValidationStatus.PASS
    assert grounding_validator.validate(val_req).status in (ValidationStatus.PASS, ValidationStatus.WARNING)


# ---------------------------------------------------------------------------
# Test 6 — Booking and privacy responses
# ---------------------------------------------------------------------------

def test_test_6_booking_and_privacy_responses():
    """
    Test 6: Booking and privacy responses
    Verify that formatting changes do not alter:
    - Booking intent classification, collected details, or meeting reason text.
    - Privacy-refusal responses for residence, financial, and personal queries.
    """
    # 1. Privacy query responses
    residence_q = "Where does Nav live?"
    financial_q = "What is Nav's net worth and bank balance?"
    personal_q = "Tell me about Nav's wife and family"

    assert ConversationQAOrchestrator._is_personal_privacy_query(residence_q) is True
    assert ConversationQAOrchestrator._is_personal_privacy_query(financial_q) is True
    assert ConversationQAOrchestrator._is_personal_privacy_query(personal_q) is True

    residence_resp = ConversationQAOrchestrator._get_privacy_response("residence")
    financial_resp = ConversationQAOrchestrator._get_privacy_response("financial")
    personal_resp = ConversationQAOrchestrator._get_privacy_response("personal")

    assert residence_resp == (
        "I can help you find Nav's public professional information or contact details, "
        "but I can't share his private home address."
    )
    assert financial_resp == (
        "I can help with Nav's public professional background and business information, "
        "but I can't provide his private financial details."
    )
    assert personal_resp == (
        "I keep Nav's personal life, private residence, and personal finances confidential. "
        "I'm here to discuss his enterprise AI strategy, digital transformation work, and advisory services. What business topic can I help you with?"
    )

    # 2. Privacy responses remain natural without forced headings or bolding
    for resp in (residence_resp, financial_resp, personal_resp):
        assert not resp.startswith("**")
        assert not resp.startswith("#")
        assert "- " not in resp

    # 3. Booking flow detail collection order and classification
    assert AppointmentBookingService.REQUIRED_FIELDS == ("issue", "name", "email", "company_name", "phone")

    # Reason normalization
    norm_reason = AppointmentBookingService.normalize_meeting_reason("We want to discuss enterprise AI strategy and CX automation")
    assert "enterprise AI strategy" in norm_reason

    # Booking privacy refusal classification
    cat = AppointmentBookingService.classify_booking_response(
        "I will not share my phone number or email address",
        current_field="phone"
    )
    assert cat == BookingResponseCategory.PRIVACY_REFUSAL


# ---------------------------------------------------------------------------
# Test 7 — Streaming and non-streaming consistency
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_test_7_streaming_and_non_streaming_consistency(prompt_builder, structural_validator, guardrail_validator):
    """
    Test 7: Streaming and non-streaming consistency
    Where both response paths exist, verify that:
    - Both use the same prompt builder and formatting directives.
    - Streaming token reassembly produces valid Markdown without duplicated markers or broken lists.
    - Both non-streaming and streamed outputs pass structural and guardrail validation.
    """
    request = ResponseGenerationRequest(
        current_user_message="What are the key priorities for AI governance?"
    )

    # 1. Both paths build the exact same prompt sequence
    messages = prompt_builder.build(request)
    assert len(messages) >= 2
    system_prompt = messages[0].content
    assert "GLOBAL RESPONSE FORMATTING RULES" in system_prompt
    assert "Bold headlines and short section headings" in system_prompt

    # 2. Simulate streaming tokens from LLMGateway
    streamed_chunks = [
        "**Key Priorities ", "for AI Governance**\n\n",
        "Effective AI governance ", "requires clear structural boundaries:\n\n",
        "- **Human veto protocols**: ", "High-stakes autonomous decisions must require explicit human confirmation.\n",
        "- **Data lineage tracking**: ", "Verify all model training and retrieval inputs against authoritative records.\n",
        "- **P&L yield attribution**: ", "Connect AI tool expenditure directly to measurable operational savings."
    ]

    # Reassemble stream
    assembled_stream_response = "".join(streamed_chunks)

    # Expected full response
    full_response = (
        "**Key Priorities for AI Governance**\n\n"
        "Effective AI governance requires clear structural boundaries:\n\n"
        "- **Human veto protocols**: High-stakes autonomous decisions must require explicit human confirmation.\n"
        "- **Data lineage tracking**: Verify all model training and retrieval inputs against authoritative records.\n"
        "- **P&L yield attribution**: Connect AI tool expenditure directly to measurable operational savings."
    )
    assert assembled_stream_response == full_response

    # 3. Verify no duplicated markers, broken lists, or formatting corruption
    assert "****" not in assembled_stream_response
    assert assembled_stream_response.count("**") % 2 == 0
    bullet_lines = [l.strip() for l in assembled_stream_response.split("\n") if l.strip().startswith("- ")]
    assert len(bullet_lines) == 3

    # 4. Verify both pass structural and guardrail validation
    val_req = create_validation_request(
        response_text=assembled_stream_response,
        user_message=request.current_user_message
    )
    assert structural_validator.validate(val_req).status in (ValidationStatus.PASS, ValidationStatus.WARNING)
    assert guardrail_validator.validate(val_req).status == ValidationStatus.PASS

    # 5. Verify ResponseGenerator passes the prompt correctly in both generate and stream
    mock_gateway = MagicMock(spec=LLMGateway)
    mock_gateway.generate = AsyncMock(
        return_value=LLMResponse(
            content=full_response,
            model="mock-model",
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=100, completion_tokens=80, total_tokens=180)
        )
    )

    async def mock_stream_gen(messages, max_tokens=None, request_id=None):
        for chunk in streamed_chunks:
            yield chunk

    mock_gateway.stream = mock_stream_gen

    generator = ResponseGenerator(llm_gateway=mock_gateway)

    # Non-streaming call
    gen_result = await generator.generate(request)
    assert gen_result.response == full_response

    # Streaming call
    streamed_collected = []
    async for token in generator.stream(request):
        streamed_collected.append(token)
    assert "".join(streamed_collected) == full_response


def test_terminology_normalization_live_audit_to_webinar_session():
    """Verify that 'live audit session(s)' is deterministically replaced with 'webinar session(s)'."""
    sample_text = (
        'CTMC refers to "Cracking the MATURITY Code," a podcast series hosted on YouTube. '
        'This series features deep-dive conversations and executive live audit sessions exploring organizational maturity and AI transformation.\n'
        'You can find "Cracking the MATURITY Code" on YouTube here: [Maturity Code on YouTube](https://www.youtube.com/@MaturityCode/).'
    )
    sanitized = ConversationQAOrchestrator._sanitize_response_text(sample_text)
    assert "live audit session" not in sanitized.lower()
    assert "executive webinar sessions" in sanitized
    assert (
        sanitized == (
            'CTMC refers to "Cracking the MATURITY Code," a podcast series hosted on YouTube. '
            'This series features deep-dive conversations and executive webinar sessions exploring organizational maturity and AI transformation.\n'
            'You can find "Cracking the MATURITY Code" on YouTube here: [Maturity Code on YouTube](https://www.youtube.com/@MaturityCode/).'
        )
    )

    # Singular form
    single_text = "Nav convened the inaugural live audit session on June 22, 2026."
    sanitized_single = ConversationQAOrchestrator._sanitize_response_text(single_text)
    assert "inaugural webinar session" in sanitized_single

    # Title case
    title_text = "The State of Strategic Maturity was the first Live Audit Session."
    sanitized_title = ConversationQAOrchestrator._sanitize_response_text(title_text)
    assert "Webinar Session" in sanitized_title


def test_prompt_contains_no_live_audit_session_and_has_terminology_rule(canonical_prompt):
    """Verify that prompt instructions strictly enforce webinar session terminology and avoid live audit session outside prohibition."""
    # The only occurrence should be in the strict negative rule prohibiting the phrase
    assert 'NEVER use the phrase "live audit session"' in canonical_prompt
    assert "webinar session" in canonical_prompt.lower()
    # Ensure descriptions of channels and webinars use webinar session
    assert "dedicated channel for executive webinar sessions" in canonical_prompt
    assert "Inaugural webinar session" in canonical_prompt


def test_prompt_builder_includes_terminology_rule(prompt_builder):
    """Verify that prompt builder injects the terminology prohibition into runtime LLM prompts."""
    req = ResponseGenerationRequest(
        current_user_message="what about CTMC?",
        intent_result=IntentResult(query="what about CTMC?", intent_type=IntentType.COMPANY, confidence=1.0)
    )
    messages = prompt_builder.build(req)
    combined_content = " ".join(m.content for m in messages)
    assert "TERMINOLOGY RULE: NEVER use the phrase 'live audit session'" in combined_content

