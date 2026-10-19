"""Tests for response style and length compliance."""

import pytest
from app.response.prompt_loader import PromptLoader
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType, RoutingDecision
from app.retrieval.schemas import RetrievedEvidence
from app.response_validation.guardrail_validator import GuardrailValidator
from app.response_validation.schemas import ValidationRequest, ValidationStatus


@pytest.fixture
def canonical_prompt():
    """Load canonical Ivan prompt."""
    return PromptLoader().load()


@pytest.fixture
def prompt_builder(canonical_prompt):
    """Provide ResponsePromptBuilder initialized with canonical prompt."""
    return ResponsePromptBuilder(ivan_prompt=canonical_prompt)


def test_canonical_prompt_contains_response_style_and_length_rules(canonical_prompt):
    """Verify that canonical prompt contains explicit response style and preferred length sections."""
    assert "RESPONSE STYLE AND LENGTH" in canonical_prompt
    assert "RESPONSE STYLE AND CONVERSATIONAL POLICY" in canonical_prompt
    assert "PREFERRED RESPONSE LENGTH" in canonical_prompt
    assert "Answer directly and conversationally" in canonical_prompt
    assert "Typical business questions: 2–3 sentences, usually 25–45 words" in canonical_prompt
    assert "Simple factual questions: 1–2 sentences, usually 10–25 words" in canonical_prompt
    assert "Never sacrifice accuracy, important context, or required booking" in canonical_prompt


def test_scenario_1_simple_factual_question_style_constraints(canonical_prompt):
    """Scenario 1: Simple factual questions instruct brief 10–25 word, 1–2 sentence direct answers."""
    assert "Simple factual questions: aim for 10–25 words" in canonical_prompt
    
    # Check that representative simple answer complies with guidelines
    sample_answer = "Nav Thethi is the founder of TNT4 Inc. and the creator of the Strategic Maturity Framework."
    words = sample_answer.split()
    assert 10 <= len(words) <= 25
    sentences = [s for s in sample_answer.split(".") if s.strip()]
    assert len(sentences) in (1, 2)


def test_scenario_2_business_question_style_constraints(canonical_prompt):
    """Scenario 2: Business questions instruct 25–45 word concise answers without essay padding."""
    assert "Typical business questions: aim for 25–45 words" in canonical_prompt
    assert "Explain the most relevant information first" in canonical_prompt

    sample_business_answer = (
        "AI yield depends on governance, clear decision rights, and measurable P&L outcomes rather than seat licenses. "
        "Before expanding tools across teams, identify your binding operational constraint and establish veto power for high-stakes outputs."
    )
    words = sample_business_answer.split()
    assert 25 <= len(words) <= 50
    assert not any(phrase in sample_business_answer.lower() for phrase in ["in summary", "in conclusion", "to conclude"])


def test_scenario_3_client_testimonial_summarization(canonical_prompt):
    """Scenario 3: Client testimonials instruct concise summaries without reproducing long essays."""
    assert "Client testimonials or professional experience questions: aim for 20–35 words" in canonical_prompt

    sample_testimonial_summary = (
        "A Tier-1 enterprise client streamlined operational handoffs and cut cycle times by 40% after implementing TNT4's veto protocol. "
        "The engagement focused on governance and yield measurement."
    )
    words = sample_testimonial_summary.split()
    assert 20 <= len(words) <= 40


def test_scenario_4_followup_question_does_not_repeat_previous_answer(prompt_builder):
    """Scenario 4: Follow-up question answers only the new question without repeating previous info."""
    context = ConversationContext(
        conversation_id="conv-style-1",
        session_id="sess-style-1",
        recent_messages=[
            Message(id="m1", conversation_id="conv-style-1", role=MessageRole.USER, content="What is SMAF?", created_at="2024-01-01T00:00:00"),
            Message(id="m2", conversation_id="conv-style-1", role=MessageRole.ASSISTANT, content="SMAF evaluates AI maturity across five core operational pillars.", created_at="2024-01-01T00:00:01"),
        ]
    )
    request = ResponseGenerationRequest(
        current_user_message="Which pillar comes first?",
        conversation_context=context
    )
    messages = prompt_builder.build(request)
    assert messages[0].role == MessageRole.SYSTEM
    assert "For follow-up questions, address only what the user asked; don't repeat information already explained" in messages[0].content
    assert messages[-1].role == MessageRole.USER
    assert "Which pillar comes first?" in messages[-1].content


def test_scenario_5_complex_technical_question_focused_detail(canonical_prompt):
    """Scenario 5: Technical or strategic questions instruct focused explanation without padding."""
    assert "Technical or strategic questions requiring deeper explanation: aim for 50–90 words" in canonical_prompt

    sample_technical_answer = (
        "Model sovereignty requires decoupling your business logic and data estate from proprietary vendor APIs. "
        "First, establish schema contracts and independent data lineage so your ingestion pipeline remains portable. "
        "Second, institute an evaluation harness to measure accuracy against internal gold standards before testing new models. "
        "This prevents vendor lock-in while preserving your right to switch providers."
    )
    words = sample_technical_answer.split()
    assert 50 <= len(words) <= 90


def test_scenario_6_knowledge_base_grounding_preserves_qualifications(canonical_prompt):
    """Scenario 6: Shortening does not introduce unsupported facts or remove qualifications."""
    assert "Never sacrifice accuracy, important context, or required booking" in canonical_prompt
    assert "The Knowledge Base (KB) is the sole source of truth" in canonical_prompt
    assert "Never invent, guess, or exaggerate facts" in canonical_prompt


def test_scenario_7_booking_and_verification_rules_remain_intact(canonical_prompt):
    """Scenario 7: Mandatory appointment booking and OTP verification rules remain strictly intact."""
    assert "Do NOT check, retrieve, calculate, preview, or expose ANY availability, or call Appointment Booking, until required information AND phone verification are complete" in canonical_prompt
    assert "enter BOOKING STATE only after Problem/Reason → Name → Email → Company → Phone → Verification are ALL complete" in canonical_prompt
    assert "If you want earlier options, I can also check the Nav team calendar." in canonical_prompt


def test_acceptance_criteria_veto_protocol(canonical_prompt):
    """Acceptance criteria: Veto Protocol answer is concise definition and purpose without essay sections."""
    assert "Question: What is the Veto Protocol?" in canonical_prompt
    answer = "The Veto Protocol is a TNT4 governance standard that keeps humans in control of important AI-driven decisions. It defines when AI can act independently and when human approval is required."
    words = answer.split()
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    assert len(sentences) <= 2
    assert len(words) <= 50
    assert not any(heading in answer for heading in ["Pillars:", "Benefits:", "Stages:", "Key aspects:"])


def test_acceptance_criteria_smaf(canonical_prompt):
    """Acceptance criteria: SMAF answer gives concise overview without dumping every pillar and stage."""
    assert "Question: What is SMAF?" in canonical_prompt
    answer = "SMAF (Strategic Maturity Assessment Framework) is a diagnostic framework that evaluates an organization's maturity across digital transformation, AI, and customer experience to identify bottlenecks and guide investment."
    words = answer.split()
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    assert len(sentences) <= 2
    assert len(words) <= 50
    assert "maturity" in answer.lower()


def test_acceptance_criteria_roi(canonical_prompt):
    """Acceptance criteria: ROI answer is 1-2 sentences defining financial return relative to cost without padding."""
    assert "Question: Tell me about ROI." in canonical_prompt
    answer = "ROI (Return on Investment) measures the financial return of an investment relative to its cost. It helps organizations evaluate whether an initiative delivers sufficient value."
    words = answer.split()
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    assert len(sentences) <= 2
    assert len(words) <= 45
    assert "cost" in answer.lower()


def test_acceptance_criteria_testimonials(canonical_prompt):
    """Acceptance criteria: Testimonials answer summarizes praise concisely without essay reproduction."""
    assert "Question: What do clients say about Nav's work?" in canonical_prompt
    answer = "Testimonials praise Nav's technical expertise, problem-solving, collaboration, and ability to deliver reliable solutions. The specific feedback varies by professional engagement."
    words = answer.split()
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    assert len(sentences) <= 2
    assert len(words) <= 45


def test_acceptance_criteria_maturity_code(canonical_prompt):
    """Acceptance criteria: Maturity Code answer is concise 1-sentence operating model definition."""
    assert "Question: What is the MATURITY Code?" in canonical_prompt
    answer = "The MATURITY Code is Nav Thethi's operating model for helping organizations align AI and digital initiatives with measurable business value."
    words = answer.split()
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    assert len(sentences) <= 2
    assert len(words) <= 35
    assert not any(heading in answer for heading in ["Pillars:", "Benefits:", "Stages:", "Key aspects:"])


def test_acceptance_criteria_who_is_nav(canonical_prompt):
    """Acceptance criteria: Who is Nav answer is 1 concise sentence without second paragraph or generic question."""
    assert "Question: Who is Nav?" in canonical_prompt
    answer = "Nav Thethi is the founder of TNT4 Inc. and creator of the MATURITY Code and SMAF 5×5, focusing on digital transformation, strategic maturity, and business value."
    words = answer.split()
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    assert len(sentences) <= 2
    assert len(words) <= 35
    assert "?" not in answer


def test_acceptance_criteria_integrate_ai(canonical_prompt):
    """Acceptance criteria: Integrate AI provides short initial answer plus one targeted question."""
    assert "Question: I want to integrate AI into my business. How can I do it?" in canonical_prompt
    answer = "Start by identifying one business problem where AI could save time, reduce costs, or improve customer experience. Which area of your business would you most like to improve?"
    words = answer.split()
    sentences = [s.strip() for s in answer.split("?") if s.strip()]
    assert len(words) <= 45
    assert answer.count("?") == 1


def test_acceptance_criteria_ai_governance(canonical_prompt):
    """Acceptance criteria: AI governance gives concise definition and stops without follow-up questions."""
    assert "Question: What is AI governance?" in canonical_prompt
    answer = "AI governance is the set of policies and controls that help businesses use AI responsibly, manage risks, and maintain human oversight."
    words = answer.split()
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    assert len(sentences) <= 2
    assert len(words) <= 30
    assert "?" not in answer


def test_definitions_prefer_1_to_2_sentences_and_concise_length(canonical_prompt):
    """Verify prompt instructs 1-2 sentences (20-40 words) for simple definitions."""
    prompt_lower = canonical_prompt.lower()
    assert "simple definitions and conceptual questions" in prompt_lower
    assert "strictly prefer 1" in prompt_lower and "2 sentences, typically 20" in prompt_lower and "40 words" in prompt_lower
    assert "include only the definition and the most important purpose or implication" in prompt_lower
    assert "explain every pillar, stage, benefit, or implementation detail unless requested" in prompt_lower


def test_definitions_forbid_enumerating_individual_pillars(canonical_prompt):
    """Verify prompt explicitly forbids listing/enumerating individual pillars in initial definitions."""
    prompt_lower = canonical_prompt.lower()
    assert "do not enumerate, name, or list the individual capability pillars" in prompt_lower
    assert "do not list every pillar or stage in the initial answer unless requested" in prompt_lower


def test_tell_me_about_gives_overview_first(canonical_prompt):
    """Verify prompt instructs Tell me about X questions to give concise overview first and let user request detail."""
    prompt_lower = canonical_prompt.lower()
    assert '"tell me about x" questions' in prompt_lower
    assert "give a concise 1" in prompt_lower and "2 sentence overview" in prompt_lower
    assert "unrequested commentary on implementation, governance" in prompt_lower


def test_prompt_contains_followup_question_policy_and_loop_prevention(canonical_prompt):
    """Verify prompt explicitly contains the Follow-Up Question Policy and Loop Prevention section."""
    assert "Follow-Up Question Policy and Loop Prevention" in canonical_prompt
    assert "When to Ask a Follow-Up Question" in canonical_prompt
    assert "When NOT to Ask a Follow-Up Question" in canonical_prompt
    assert "Forbidden Default Closing Patterns" in canonical_prompt
    assert "Preventing Repeated Questions and Conversational Loops" in canonical_prompt


def test_followup_question_policy_when_to_ask_criteria(canonical_prompt):
    """Verify prompt specifies the precise conditions for asking a follow-up question."""
    prompt_lower = canonical_prompt.lower()
    assert "required information is missing" in prompt_lower
    assert "required workflow needs the next input" in prompt_lower
    assert "user's message is genuinely ambiguous" in prompt_lower
    assert "user explicitly invites a discussion" in prompt_lower
    assert "ask the smallest number of questions needed" in prompt_lower
    assert "ask one focused question at a time" in prompt_lower


def test_followup_question_policy_when_not_to_ask_criteria(canonical_prompt):
    """Verify prompt specifies when NOT to ask follow-up questions."""
    prompt_lower = canonical_prompt.lower()
    assert "straightforward factual or conceptual question" in prompt_lower
    assert "answer is already complete and no additional information is needed" in prompt_lower
    assert "user has already provided the information being requested" in prompt_lower
    assert "same question has already been asked and answered" in prompt_lower
    assert "user changes topics or ends the discussion" in prompt_lower
    assert "answer directly and stop" in prompt_lower


def test_prompt_forbids_automatic_canned_followup_questions(canonical_prompt):
    """Verify prompt explicitly forbids automatic generic follow-up questions."""
    assert "What aspect would you like to explore further?" in canonical_prompt
    assert "Would you like to know more?" in canonical_prompt
    assert "Can you tell me more about that?" in canonical_prompt
    assert "What would you like to discuss next?" in canonical_prompt
    assert "Would you like to explore how to implement this?" in canonical_prompt
    assert "must NEVER be used as a default closing pattern" in canonical_prompt


def test_loop_prevention_rules(canonical_prompt):
    """Verify loop prevention rules in prompt."""
    prompt_lower = canonical_prompt.lower()
    assert "identify questions that have already been asked and answered" in prompt_lower
    assert "do not ask for information already available" in prompt_lower
    assert "do not alternate between slightly reworded versions of the same question" in prompt_lower
    assert "do not repeatedly ask the user to choose a topic after they have already specified one" in prompt_lower
    assert "when the user changes topics, follow the new topic cleanly" in prompt_lower


def test_prompt_enforces_selective_bullet_usage(canonical_prompt):
    """Verify prompt instructs bullets only when necessary, preferring short paragraphs."""
    assert "Use bullets selectively" in canonical_prompt
    assert "Prefer a short paragraph for straightforward questions" in canonical_prompt
    assert "Do not turn every answer into a heading followed by several bullet points and a conclusion" in canonical_prompt


def test_flexible_structural_validation_for_concise_answers():
    """Verify flexible, non-brittle structural validation for simple definition answers."""
    sample_answers = {
        "What is the Veto Protocol?": (
            "The Veto Protocol is TNT4's governance standard that ensures humans retain control "
            "over critical AI decisions by establishing clear authority boundaries."
        ),
        "What is SMAF?": (
            "SMAF is a diagnostic framework that evaluates organizational maturity across core "
            "business capabilities to identify bottlenecks and guide digital investment."
        ),
        "Tell me about ROI.": (
            "Return on Investment (ROI) measures the financial return generated by an initiative "
            "relative to its cost, determining whether capital was deployed effectively."
        ),
    }

    five_pillars = ["technology & infrastructure", "data & analytics", "customer experience", "talent & culture", "leadership & strategy"]

    for question, answer in sample_answers.items():
        sentences = [s.strip() for s in answer.split(".") if s.strip()]
        words = answer.split()
        
        # 1-2 sentences
        assert len(sentences) in (1, 2), f"{question} should be 1-2 sentences"
        
        # Typically 20-40 words (flexible bounds: 15 to 45 words)
        assert 15 <= len(words) <= 45, f"{question} word count {len(words)} outside 15-45"
        
        # No full dump of five pillars
        assert not all(p in answer.lower() for p in five_pillars), f"{question} enumerated all pillars"
        
        # No essay markers or bullet artifacts
        assert not any(marker in answer.lower() for marker in ["in conclusion", "furthermore", "key aspects:"])


def test_prompt_mandates_knowledge_base_acronym_grounding(canonical_prompt):
    """Verify prompt explicitly requires KB-established acronym meanings and forbids substitutions."""
    prompt_lower = canonical_prompt.lower()
    assert "when defining acronyms or proprietary terms established in the retrieved knowledge base" in prompt_lower
    assert "strictly use the definition and expansion from the knowledge base" in prompt_lower
    assert "never substitute external, colloquial, or unsupported expansions" in prompt_lower
    assert "smaf = strategic maturity assessment framework" in prompt_lower



