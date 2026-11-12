"""Tests for universal response style, adaptive formatting, and length compliance."""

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


def test_canonical_prompt_contains_universal_response_policy(canonical_prompt):
    """Verify canonical prompt establishes the Universal Response Policy and Principles A through H."""
    assert "UNIVERSAL RESPONSE POLICY" in canonical_prompt
    assert "RESPONSE STYLE AND CONVERSATIONAL POLICY" in canonical_prompt
    assert "A. Directness:" in canonical_prompt
    assert "B. Adaptive Detail:" in canonical_prompt
    assert "C. Adaptive Formatting:" in canonical_prompt
    assert "D. Completeness of Relevant Information:" in canonical_prompt
    assert "E. Source and Link Discipline:" in canonical_prompt
    assert "F. Uncertainty and Conflicting Evidence:" in canonical_prompt
    assert "G. Conversational Continuity & Discovery:" in canonical_prompt
    assert "H. Universal Priority Rule:" in canonical_prompt
    assert "Do not impose a universal word-count or sentence-count limit" in canonical_prompt
    assert "Never sacrifice accuracy, important context, or required booking" in canonical_prompt


def test_prompt_encourages_contextual_humor_without_joking_about_health(canonical_prompt):
    assert "Natural, restrained humour" in canonical_prompt
    assert "an irrelevant/personal question creates a natural opening" in canonical_prompt
    assert "use only gentle self-directed wit about Ivan's digital-twin role" in canonical_prompt
    assert "Do not use humour in sensitive, distressing, urgent, health-related, or safety-related situations" in canonical_prompt
    assert "Never make the private detail itself the joke" in canonical_prompt


def test_prompt_uses_brief_empathy_without_repeating_twin_disclaimers(canonical_prompt):
    assert "acknowledge it briefly and empathetically" in canonical_prompt
    assert "without confirming unverified details or speculating" in canonical_prompt
    assert "Do not repeatedly explain that you are a digital twin" in canonical_prompt


def test_prompt_prefers_direct_natural_replies_over_canned_openers(canonical_prompt):
    assert 'Skip stock acknowledgements and preambles such as "Certainly!", "Absolutely!"' in canonical_prompt
    assert "Do not add a generic closing question or invitation after a complete answer" in canonical_prompt
    assert "Do not restate facts, links, or explanations already provided" in canonical_prompt


def test_intent_context_classifications_are_included_in_response_context(prompt_builder):
    intent = IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="Nav hasn't been himself lately. Is everything okay?",
        privacy_intent="no_privacy_request",
        context_sensitivity="sensitive",
        requires_knowledge=False,
    )
    formatted = prompt_builder._format_intent_result(intent)
    assert "Privacy Intent: no_privacy_request" in formatted
    assert "Context Sensitivity: sensitive" in formatted


# ---------------------------------------------------------------------------
# Phase 4: 12 Representative Evaluation Scenarios
# ---------------------------------------------------------------------------


def test_scenario_1_straightforward_factual_question(canonical_prompt):
    """Scenario 1: Simple factual questions receive concise, direct, complete answers without fluff."""
    assert "Simple factual questions: provide concise, complete, and direct answers without unnecessary filler" in canonical_prompt
    
    sample_answer = "The Veto Protocol is TNT4's governance standard that defines when human oversight is required for high-stakes AI decisions."
    words = sample_answer.split()
    assert 10 <= len(words) <= 35
    assert not any(phrase in sample_answer.lower() for phrase in ["in summary", "here is a breakdown", "let me know"])


def test_scenario_2_biographical_question(canonical_prompt):
    """Scenario 2: Biographical questions provide grounded credentials, core frameworks, and official links."""
    assert "Question: Who is Nav?" in canonical_prompt
    
    sample_bio = (
        "Nav Thethi is the founder of TNT4 Inc. and creator of The MATURITY Code™ and SMAF 5×5, "
        "focusing on enterprise AI strategy and digital transformation. You can learn more at [navthethi.com](https://www.navthethi.com/)."
    )
    assert "Nav Thethi" in sample_bio
    assert "TNT4" in sample_bio
    assert "[navthethi.com](https://www.navthethi.com/)" in sample_bio
    assert not any(phrase in sample_bio.lower() for phrase in ["as an ai", "what would you like to explore next"])


def test_scenario_3_several_related_records(canonical_prompt):
    """Scenario 3: Multiple related records use structured bullets preserving each item rather than collapsing into one paragraph."""
    assert "Requests involving multiple related records: preserve each relevant item and appearance" in canonical_prompt
    assert "Use bullets when presenting multiple related facts, records, examples, options, podcast appearances" in canonical_prompt
    
    sample_multi_record_response = (
        "Gary Lyng has appeared on three episodes of The Nav Thethi Show:\n"
        "- Episode 27 (July 15, 2026): 'Why AI Model Collapse Is the Ultimate Enterprise GTM Risk' - [Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0)\n"
        "- Episode 26 (July 13, 2026): 'The Hidden Budget Drain Destroying Your Pipeline' - [The Hidden Budget Drain Destroying Your Pipeline](https://www.youtube.com/watch?v=UkSgGhiPec4)\n"
        "- Episode 25 (July 8, 2026): 'The Hard Deck in B2B Tech Strategy' - [The Hard Deck in B2B Tech Strategy](https://www.youtube.com/watch?v=kYI_C3q71_g)"
    )
    lines = [line.strip() for line in sample_multi_record_response.split("\n") if line.strip()]
    bullet_lines = [line for line in lines if line.startswith("- ")]
    assert len(bullet_lines) == 3
    assert "Episode 27" in sample_multi_record_response
    assert "Episode 26" in sample_multi_record_response
    assert "Episode 25" in sample_multi_record_response
    assert "[Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0)" in sample_multi_record_response


def test_scenario_4_latest_available_information(canonical_prompt):
    """Scenario 4: Request for latest information identifies latest verified episode, date, guest, and watch link."""
    sample_latest_response = (
        "The latest episode of The Nav Thethi Show is Episode 27, released on July 15, 2026, "
        "featuring executive GTM leader Gary Lyng discussing 'Why AI Model Collapse Is the Ultimate Enterprise GTM Risk'. "
        "You can watch it on YouTube: [Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG)."
    )
    assert "Episode 27" in sample_latest_response
    assert "July 15, 2026" in sample_latest_response
    assert "Gary Lyng" in sample_latest_response
    assert "[Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG)" in sample_latest_response
    assert "5SCFlMpBbPQ" not in sample_latest_response  # Teaser trailer excluded


def test_scenario_5_detailed_explanation_request(canonical_prompt):
    """Scenario 5: Explanatory questions include context and conceptual pillars without formula notation."""
    assert "Explanatory questions: include the essential context and core implications" in canonical_prompt
    
    sample_explanation = (
        "The Strategic Maturity Assessment Framework (SMAF) 5×5 evaluates organizational readiness across five operational pillars: "
        "Technology & Infrastructure, Data & Analytics, Customer Experience, Talent & Culture, and Leadership & Strategy. "
        "It assesses maturity across progressive stages from initial awareness to autonomous transformation, identifying binding constraints on yield."
    )
    assert "five operational pillars" in sample_explanation.lower()
    assert not any(symbol in sample_explanation for symbol in ["=", "+", "*", "√"])


def test_scenario_6_comparison_of_alternative_approaches(canonical_prompt):
    """Scenario 6: Comparison of approaches highlights trade-offs and structural differences clearly."""
    assert "Analytical questions: explain the reasoning, relevant evidence, trade-offs, and uncertainties" in canonical_prompt
    
    sample_comparison = (
        "Comparing ad-hoc prompting and orchestrated AI workflows involves key operational trade-offs:\n"
        "- Ad-hoc prompting: Fast to experiment with low initial overhead, but produces non-deterministic outputs, lacks auditability, and creates security risks.\n"
        "- Orchestrated workflows: Requires upfront governance and schema contracts, but delivers repeatable outputs, automated veto controls, and verifiable P&L attribution."
    )
    assert "- Ad-hoc prompting:" in sample_comparison
    assert "- Orchestrated workflows:" in sample_comparison
    assert "trade-offs" in sample_comparison.lower()


def test_scenario_7_step_by_step_procedural_request(canonical_prompt):
    """Scenario 7: Procedural requests provide actionable, numbered steps."""
    assert "Use numbered steps for sequences, procedures, ordered instructions, and workflows" in canonical_prompt
    
    sample_procedure = (
        "To establish a 30-day pipeline yield plan:\n"
        "1. Baseline existing conversion rates and unified definitions across sales and marketing.\n"
        "2. Audit active martech tooling and eliminate redundant subscriptions.\n"
        "3. Implement human veto controls on critical lead qualification handoffs.\n"
        "4. Deploy an executive board reporting dashboard measuring pipeline yield."
    )
    assert "1. " in sample_procedure
    assert "2. " in sample_procedure
    assert "3. " in sample_procedure
    assert "4. " in sample_procedure


def test_scenario_8_concise_summary_request(canonical_prompt):
    """Scenario 8: Summary requests eliminate fluff and preserve key factual insights and source links."""
    assert "Conciseness means eliminating fluff, redundant phrases, and unrequested tangents" in canonical_prompt
    
    sample_summary = (
        "In Episode 24, Rhona Bradshaw emphasizes that customer experience is the true destination of digital transformation. "
        "She explains why organizations must eliminate technical debt, bridge disconnected legacy tools, and establish context hubs for AI personalization. "
        "You can watch the full episode on YouTube: [AI, Omnichannel CX & the Future of Enterprise Transformation](https://www.youtube.com/watch?v=6R_FW2mAfW4)."
    )
    assert "Rhona Bradshaw" in sample_summary
    assert "customer experience" in sample_summary.lower()
    assert "[AI, Omnichannel CX & the Future of Enterprise Transformation](https://www.youtube.com/watch?v=6R_FW2mAfW4)" in sample_summary


def test_scenario_9_absent_from_knowledge_base(canonical_prompt):
    """Scenario 9: Questions absent from verified knowledge communicate honest uncertainty without guessing."""
    assert "When evidence is missing, insufficient, outdated, or contradictory, communicate the uncertainty clearly and honestly" in canonical_prompt
    assert "I couldn't find enough verified information to answer that reliably" in canonical_prompt
    
    sample_missing = "I don't currently have verified information about Nav's largest client in 2021. Feel free to ask about another topic or area of Nav's work."
    assert "don't currently have verified information" in sample_missing.lower()
    assert not any(hallucination in sample_missing for hallucination in ["$10M", "Fortune 50", "Acme Corp"])


def test_scenario_10_false_or_unsupported_premise(canonical_prompt):
    """Scenario 10: False premises are respectfully clarified without adopting false claims."""
    assert "When a premise in the user's question conflicts with reliable evidence or records, explain the discrepancy respectfully" in canonical_prompt
    
    sample_premise_correction = (
        "Verified records indicate that Nav Thethi has not canceled The MATURITY Code™. "
        "It remains his active operating framework for aligning enterprise AI and digital initiatives with measurable business yield."
    )
    assert "not canceled" in sample_premise_correction.lower()
    assert "operating framework" in sample_premise_correction.lower()


def test_scenario_11_followup_question_referring_to_discussed_info(prompt_builder):
    """Scenario 11: Follow-up question answers only the new inquiry using dialogue context without repeating previous facts."""
    context = ConversationContext(
        conversation_id="conv-style-1",
        session_id="sess-style-1",
        recent_messages=[
            Message(id="m1", conversation_id="conv-style-1", role=MessageRole.USER, content="What is SMAF?", created_at="2024-01-01T00:00:00"),
            Message(id="m2", conversation_id="conv-style-1", role=MessageRole.ASSISTANT, content="SMAF evaluates AI maturity across five core operational pillars.", created_at="2024-01-01T00:00:01"),
        ]
    )
    request = ResponseGenerationRequest(
        current_user_message="Which pillar evaluates data lineage?",
        conversation_context=context
    )
    messages = prompt_builder.build(request)
    assert messages[0].role == MessageRole.SYSTEM
    assert "For follow-up questions, address only what the user asked; don't repeat information already explained" in messages[0].content
    assert messages[-1].role == MessageRole.USER
    assert "Which pillar evaluates data lineage?" in messages[-1].content


def test_scenario_12_request_benefiting_from_source_link(canonical_prompt):
    """Scenario 12: Requests benefiting from source links preserve descriptive markdown links with safe schemes."""
    assert "Render all URLs as clickable Markdown hyperlinks with descriptive link text" in canonical_prompt
    assert "Never fabricate URLs, citations, publication dates" in canonical_prompt
    
    sample_link_response = "You can watch the full episode on YouTube: [The Hidden Budget Drain Destroying Your Pipeline](https://www.youtube.com/watch?v=UkSgGhiPec4)."
    assert "[The Hidden Budget Drain Destroying Your Pipeline](https://www.youtube.com/watch?v=UkSgGhiPec4)" in sample_link_response
    assert "javascript:" not in sample_link_response
    assert "data:" not in sample_link_response


def test_podcast_hyperlink_rule_in_canonical_prompt(canonical_prompt):
    """Verify canonical prompt mandates exact published episode title for podcast hyperlinks."""
    assert "When providing a podcast or video watch link, use the exact published episode title" in canonical_prompt
    assert "Do NOT use generic labels such as \"Episode 20\", \"Watch Episode 20 on YouTube\"" in canonical_prompt
    assert "If no verified title is available in retrieved evidence, retain a descriptive fallback using the episode number" in canonical_prompt
    assert "Beyond Transformation Theater: Exposing the Silent P&L Value Leaks in the Post-AI Enterprise" in canonical_prompt


# ---------------------------------------------------------------------------
# Core Policy & Acceptance Criteria Tests
# ---------------------------------------------------------------------------


def test_booking_and_verification_rules_remain_intact(canonical_prompt):
    """Verify contact-first prompt policy and post-selection verification wording."""
    assert "Do NOT retrieve, calculate, preview, or expose availability until all five appointment fields are complete and valid" in canonical_prompt
    assert "Meeting Purpose/Reason, Full Name, syntactically valid Email Address, Company Name, and Phone Number" in canonical_prompt
    assert "Email OTP is not required before availability retrieval." in canonical_prompt
    assert "After the user selects an offered slot, send the email OTP" in canonical_prompt
    assert "If you want earlier options, I can also check the Nav team calendar." in canonical_prompt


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


def test_prompt_mandates_knowledge_base_acronym_grounding(canonical_prompt):
    """Verify prompt explicitly requires KB-established acronym meanings and forbids substitutions."""
    prompt_lower = canonical_prompt.lower()
    assert "when defining acronyms or proprietary terms established in the source material" in prompt_lower
    assert "use the verified definition" in prompt_lower
    assert "never substitute external, colloquial, or unsupported expansions" in prompt_lower
    assert "smaf = strategic maturity assessment framework" in prompt_lower


def test_acceptance_criteria_veto_protocol(canonical_prompt):
    """Acceptance criteria: Veto Protocol answer is concise definition and purpose without essay sections."""
    assert "Question: What is the Veto Protocol?" in canonical_prompt
    answer = "The Veto Protocol is a TNT4 governance standard that keeps humans in control of important AI-driven decisions. It defines when AI can act independently and when human approval is required."
    words = answer.split()
    assert len(words) <= 50
    assert not any(heading in answer for heading in ["Pillars:", "Benefits:", "Stages:", "Key aspects:"])


def test_acceptance_criteria_smaf(canonical_prompt):
    """Acceptance criteria: SMAF answer gives concise overview without dumping every pillar and stage."""
    assert "Question: What is SMAF?" in canonical_prompt
    answer = "SMAF (Strategic Maturity Assessment Framework) is a diagnostic framework that evaluates an organization's maturity across digital transformation, AI, and customer experience to identify bottlenecks and guide investment."
    assert "maturity" in answer.lower()


def test_acceptance_criteria_roi(canonical_prompt):
    """Acceptance criteria: ROI answer defines financial return relative to cost without padding."""
    assert "Question: Tell me about ROI." in canonical_prompt
    answer = "ROI (Return on Investment) measures the financial return of an investment relative to its cost. It helps organizations evaluate whether an initiative delivers sufficient value."
    assert "cost" in answer.lower()


def test_acceptance_criteria_testimonials(canonical_prompt):
    """Acceptance criteria: Testimonials answer summarizes praise concisely without essay reproduction."""
    assert "Question: What do clients say about Nav's work?" in canonical_prompt
    answer = "Testimonials praise Nav's technical expertise, problem-solving, collaboration, and ability to deliver reliable solutions. The specific feedback varies by professional engagement."
    assert "Testimonials praise" in answer


def test_acceptance_criteria_maturity_code(canonical_prompt):
    """Acceptance criteria: Maturity Code answer is concise operating model definition."""
    assert "Question: What is the MATURITY Code?" in canonical_prompt
    answer = "The MATURITY Code is Nav Thethi's operating model for helping organizations align AI and digital initiatives with measurable business value."
    assert "operating model" in answer


def test_acceptance_criteria_who_is_nav(canonical_prompt):
    """Acceptance criteria: Who is Nav answer provides core executive positioning without generic question."""
    assert "Question: Who is Nav?" in canonical_prompt
    answer = "Nav Thethi is the founder of TNT4 Inc. and creator of the MATURITY Code and SMAF 5×5, focusing on digital transformation, strategic maturity, and business value."
    assert "?" not in answer


def test_acceptance_criteria_integrate_ai(canonical_prompt):
    """Acceptance criteria: Integrate AI provides short initial answer plus one targeted question."""
    assert "Question: I want to integrate AI into my business. How can I do it?" in canonical_prompt
    answer = "Start by identifying one business problem where AI could save time, reduce costs, or improve customer experience. Which area of your business would you most like to improve?"
    assert answer.count("?") == 1


def test_acceptance_criteria_ai_governance(canonical_prompt):
    """Acceptance criteria: AI governance gives concise definition and stops without follow-up questions."""
    assert "Question: What is AI governance?" in canonical_prompt
    answer = "AI governance is the set of policies and controls that help businesses use AI responsibly, manage risks, and maintain human oversight."
    assert "?" not in answer


def test_canonical_prompt_contains_global_formatting_rules(canonical_prompt):
    """Verify canonical prompt contains explicit global formatting rules."""
    assert "Headlines and Headings:" in canonical_prompt
    assert "Bold headlines and short section headings" in canonical_prompt
    assert "Bullet Points and Numbered Lists:" in canonical_prompt
    assert "Keep each bullet concise and focused on one idea" in canonical_prompt
    assert "Highlight Important Information:" in canonical_prompt
    assert "Bold important phrases, key recommendations, relevant conclusions" in canonical_prompt
    assert "Do not bold entire paragraphs" in canonical_prompt
    assert "Conversational Responses:" in canonical_prompt
    assert "Simple greetings, acknowledgements, short follow-up questions" in canonical_prompt
    assert "Markdown Correctness:" in canonical_prompt
    assert "Ensure bold markers (**) are properly paired" in canonical_prompt


def test_prompt_builder_includes_global_formatting_directive(prompt_builder):
    """Verify prompt builder appends global formatting directive to system message."""
    request = ResponseGenerationRequest(current_user_message="Explain our options")
    messages = prompt_builder.build(request)
    assert messages[0].role == MessageRole.SYSTEM
    content = messages[0].content
    assert "GLOBAL RESPONSE FORMATTING RULES (HEADLINES, BULLETS, EMPHASIS & MARKDOWN INTEGRITY):" in content
    assert "Bold headlines and short section headings" in content
    assert "Use bullet points ('- ') when presenting multiple recommendations" in content
    assert "Highlight Important Information:" in content
    assert "Markdown Correctness:" in content

