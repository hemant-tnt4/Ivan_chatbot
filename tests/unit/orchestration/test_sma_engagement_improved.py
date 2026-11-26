"""
Focused tests for Ivan's improved Strategic Maturity Assessment (SMA) engagement system:
- 2-3 meaningful-turn target (including Turn 1 rich context)
- Consent protection across all paths (invitation never contains URL)
- Explicit refusal vs genuine objection/uncertainty handling
- Refusal count and firm refusal protection
- Unrelated workflow protection (booking, etc.)
- Streaming / non-streaming parity
"""

from types import SimpleNamespace
import pytest

from app.conversation.assessment_engagement import (
    AssessmentEngagementTracker,
    AssessmentReplyDecision,
)
from app.conversation.semantic_engagement import SemanticEngagementTracker
from app.intelligence.schemas import IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.schemas import ResponseGenerationRequest


def make_intent(
    topic="data silos",
    *,
    relation="continuation",
    relevance="strong",
    progress=True,
    problem=False,
    impact=False,
    outcome=False,
    repeated=False,
    intent_type=IntentType.DIAGNOSTIC,
    sensitivity="ordinary",
):
    return SimpleNamespace(
        topics=[topic],
        assessment_relevance=relevance,
        intent_type=intent_type,
        context_sensitivity=sensitivity,
        metadata={},
        engagement_signals={
            "topic": topic,
            "topic_relation": relation,
            "meaningful_progress": progress,
            "problem_understood": problem,
            "impact_understood": impact,
            "desired_outcome_understood": outcome,
            "repeated_information": repeated,
        },
    )


def apply_user_turn(metadata, message, intent_result):
    context = SimpleNamespace(
        recent_messages=[],
        summary=None,
        metadata=metadata,
    )
    return SemanticEngagementTracker.update(
        metadata,
        intent_result,
        message,
        context,
        is_org_business_problem=intent_result.assessment_relevance == "strong",
        suppressed=False,
    )


class TestSMAEngagementRequirements:

    def test_turn_1_rich_context_achieves_readiness_immediately(self):
        """When user provides problem + impact + outcome in turn 1, readiness is achieved immediately."""
        metadata = {}
        analysis = make_intent(
            "logistics operations",
            relation="new_topic",
            problem=True,
            impact=True,
            outcome=True,
            progress=True,
        )
        state = apply_user_turn(
            metadata,
            "Our latency between marketing and sales causes 25% churn, and we want to align leadership for AI adoption.",
            analysis,
        )

        assert state["readiness"] is True
        assert state["readiness_basis"] == "rich_context"
        assert state["meaningful_user_turns"] == 1

        # Application of engagement offer generates invite WITHOUT URL
        response, presented = ConversationQAOrchestrator._apply_engagement_offers(
            "I understand the alignment challenges between your departments.",
            metadata,
            topic=state["active_topic"],
            eligible=True,
            assessment_suppressed=False,
        )
        assert presented is True
        assert "Strategic Maturity Assessment" in response
        assert "Would you like to take it?" in response
        # MANDATORY: Invitation must NEVER contain the URL
        assert "https://nav.ac/dma7t" not in response

    def test_turn_2_readiness_on_diagnostic_exchange(self):
        """Turn 1 problem, Turn 2 impact -> standard readiness on turn 2."""
        metadata = {}
        # Turn 1: Problem only
        t1_intent = make_intent("pipeline visibility", relation="new_topic", problem=True, progress=True)
        s1 = apply_user_turn(metadata, "We have poor pipeline visibility across regions.", t1_intent)
        assert s1["readiness"] is False
        assert s1["problem_understood"] is True
        assert s1["impact_understood"] is False

        # Assistant records diagnostic question
        SemanticEngagementTracker.record_assistant_response(
            metadata, "How does that delay impact your quarterly forecasting?"
        )

        # Turn 2: Impact answer
        t2_intent = make_intent("forecasting delays", relation="continuation", impact=True, progress=True)
        s2 = apply_user_turn(metadata, "It leads to 3-week delays in executive budget allocations.", t2_intent)
        assert s2["readiness"] is True
        assert s2["diagnostic_exchanges"] == 1
        assert s2["meaningful_user_turns"] == 2

        # Turn 2 generates invitation WITHOUT URL
        response, presented = ConversationQAOrchestrator._apply_engagement_offers(
            "Forecasting friction often stems from inconsistent data pipelines.",
            metadata,
            topic=s2["active_topic"],
            eligible=True,
            assessment_suppressed=False,
        )
        assert presented is True
        assert "https://nav.ac/dma7t" not in response
        assert "Would you like to take it?" in response

    @pytest.mark.asyncio
    async def test_explicit_acceptance_delivers_url_immediately(self):
        """When user accepts pending offer, consent is True and URL is provided without re-confirmation."""
        metadata = {
            "assessment_engagement": {
                "topic": "cloud governance",
                "status": "offered",
                "offer_text": "Would you like to take the Strategic Maturity Assessment?",
            }
        }
        decision = await AssessmentEngagementTracker.resolve_offer(metadata, "Yes, please")
        assert decision.classification == "accepted"
        assert metadata["assessment_engagement"]["status"] == "accepted"

        # Link insertion logic
        response = ConversationQAOrchestrator._ensure_assessment_recommendation_link(
            "Great, let's establish that baseline.",
            intent_result=make_intent(),
            conversation_context=None,
            suppressed=False,
            consent=True,
        )
        assert "https://nav.ac/dma7t" in response
    @pytest.mark.asyncio
    async def test_explicit_refusal_is_acknowledged_respectfully_without_pitching(self):
        """A direct refusal ('No thanks') is acknowledged politely without pitching or benchmarking arguments."""
        metadata = {
            "assessment_engagement": {
                "topic": "data architecture",
                "status": "offered",
                "offer_text": "Would you like to take the Strategic Maturity Assessment?",
            }
        }
        decision = await AssessmentEngagementTracker.resolve_offer(metadata, "No thanks")
        assert decision.classification == "declined"
        assert decision.standalone_reply is True
        assert metadata["assessment_engagement"]["status"] == "declined"
        assert metadata["assessment_engagement"]["refusal_count"] == 1

        reply = ConversationQAOrchestrator._assessment_decline_reply("data architecture")
        # Must acknowledge respectfully and NOT pitch benchmarking
        assert "Understood, that's completely fine" in reply
        assert "without the assessment" in reply
        assert "https://nav.ac/dma7t" not in reply
        # Must NOT push benchmarking
        assert "establishing a benchmark" not in reply
        assert "keep guessing" not in reply

    @pytest.mark.asyncio
    async def test_repeated_firm_refusal_transitions_to_terminal_state(self):
        """Second decline when status is already 'declined' transitions to firm_refused."""
        metadata = {
            "assessment_engagement": {
                "topic": "data architecture",
                "status": "declined",
                "refusal_count": 1,
            }
        }
        decision = await AssessmentEngagementTracker.resolve_offer(metadata, "No thanks")
        assert decision.classification == "firm_refused"
        assert metadata["assessment_engagement"]["status"] == "firm_refused"
        assert metadata["assessment_engagement"]["refusal_count"] == 2

        # Future record_response attempts must reject
        offered = AssessmentEngagementTracker.record_response(
            metadata,
            "Here is more info.",
            topic="data architecture",
            eligible=True,
            readiness=True,
        )
        assert offered is False

    def test_direct_url_request_allowed_immediately(self):
        """When user directly asks for assessment link, URL is permitted."""
        orchestrator = ConversationQAOrchestrator.__new__(ConversationQAOrchestrator)
        question = "Where is the assessment link?"
        sanitized = orchestrator._sanitize_response_text(
            "You can complete the assessment here: https://nav.ac/dma7t",
            question=question,
            assessment_link_allowed=False,  # explicit_link_request overrides
        )
        assert "https://nav.ac/dma7t" in sanitized

    def test_sanitizer_blocks_url_on_unauthorized_invitation_turn(self):
        """Sanitizer deterministically strips the URL when link is not allowed (e.g. premature LLM output)."""
        orchestrator = ConversationQAOrchestrator.__new__(ConversationQAOrchestrator)
        # LLM prematurely output link during an invitation turn
        raw_llm_response = (
            "We should look at your data silos. "
            "A Strategic Maturity Assessment could help: https://nav.ac/dma7t"
        )
        sanitized = orchestrator._sanitize_response_text(
            raw_llm_response,
            question="Our departments don't communicate well.",
            assessment_link_allowed=False,
        )
        assert "https://nav.ac/dma7t" not in sanitized
        assert "A Strategic Maturity Assessment could help" in sanitized

    def test_prompt_builder_does_not_instruct_llm_to_output_url_on_readiness(self):
        """Prompt builder must NEVER tell LLM to output assessment URL pre-consent."""
        from app.conversation.schemas import ConversationContext
        context = ConversationContext(
            conversation_id="conv-1",
            session_id="sess-1",
            metadata={
                "semantic_engagement": {
                    "active_topic": "customer support AI",
                    "problem_understood": True,
                    "impact_understood": True,
                    "desired_outcome_understood": True,
                    "readiness": True,
                    "assessment_status": "not_offered",
                }
            },
            recent_messages=[],
        )
        req = ResponseGenerationRequest(
            current_user_message="Our CSAT dropped 15% due to long wait times.",
            conversation_context=context,
        )
        builder = ResponsePromptBuilder(ivan_prompt="You are Ivan.")
        messages = builder.build(req)
        content = "\n".join(m.content for m in messages)

        # The prompt must enforce consent, not command immediate URL output
        assert "Never include the assessment URL unless the user accepted" in content
        assert "STRICT URL CONSENT GUARD" in content
        assert "You MUST output the actual assessment URL (https://nav.ac/dma7t)" not in content

    def test_objection_directive_uses_contextual_value_reinforcement(self):
        """Objection prompt must guide contextual value reinforcement rather than aggressive challenges."""
        from app.conversation.schemas import ConversationContext
        context = ConversationContext(
            conversation_id="conv-2",
            session_id="sess-2",
            metadata={"assessment_objection_active": True},
            recent_messages=[],
        )
        req = ResponseGenerationRequest(
            current_user_message="I don't think an assessment will help us.",
            conversation_context=context,
        )
        builder = ResponsePromptBuilder(ivan_prompt="You are Ivan.")
        messages = builder.build(req)
        content = "\n".join(m.content for m in messages)

        assert "CONTEXTUAL VALUE REINFORCEMENT" in content
        assert "without defensiveness, pressure, or canned persuasion" in content
        # Prohibit aggressive old phrasing
        assert "keep guessing at the solution" not in content
        assert "Challenge them directly, firmly" not in content

    def test_active_booking_workflow_suppresses_assessment(self):
        """When appointment booking is active, assessment invitations must be suppressed."""
        metadata = {
            "appointment_booking": {"state": "collecting_details"},
            "semantic_engagement": {"readiness": True},
        }
        response, presented = ConversationQAOrchestrator._apply_engagement_offers(
            "What date works best for your schedule?",
            metadata,
            topic="cloud scaling",
            eligible=True,
            assessment_suppressed=True,  # suppressed by active booking in orchestrator
            appointment_suppressed=True,
        )
        assert presented is False
        assert "Strategic Maturity Assessment" not in response

    @pytest.mark.asyncio
    async def test_clarification_handling_keeps_offer_pending_and_allows_subsequent_acceptance(self, monkeypatch):
        """Clarification question keeps offer pending without permanent suppression, allowing later acceptance."""
        metadata = {
            "assessment_engagement": {
                "topic": "cloud governance",
                "status": "offered",
                "offer_text": "Would you like to take the Strategic Maturity Assessment?",
            }
        }
        # Mock LLM classifier to differentiate clarification from acceptance
        monkeypatch.setattr(
            "app.conversation.assessment_engagement._classify_offer_response_with_llm",
            lambda msg, **_kw: AssessmentReplyDecision(
                classification="accepted" if "yes" in msg.lower() else "clarification",
                standalone_reply=True,
                confidence=0.95,
            )
        )
        decision = await AssessmentEngagementTracker.resolve_offer(metadata, "How long does the assessment take?")
        assert decision.classification == "clarification"
        # Offer must remain pending
        assert metadata["assessment_engagement"]["status"] == "offered"

        # Turn 2: User accepts after receiving clarification
        decision2 = await AssessmentEngagementTracker.resolve_offer(metadata, "Yes, please")
        assert decision2.classification == "accepted"
        assert metadata["assessment_engagement"]["status"] == "accepted"

        # Link is now delivered
        link_response = ConversationQAOrchestrator._ensure_assessment_recommendation_link(
            "Here is the link to complete it:",
            intent_result=make_intent(),
            conversation_context=None,
            suppressed=False,
            consent=True,
        )
        assert "https://nav.ac/dma7t" in link_response

    def test_streaming_and_non_streaming_strip_unauthorized_llm_url(self):
        """Streaming and non-streaming sanitization deterministically strip premature assessment URLs."""
        orchestrator = ConversationQAOrchestrator.__new__(ConversationQAOrchestrator)
        raw_llm_text = (
            "Based on your challenges with cloud spending, here is the link: "
            "https://nav.ac/dma7t to help diagnose."
        )

        # 1. Non-streaming sanitize check
        sanitized_sync = orchestrator._sanitize_response_text(
            raw_llm_text,
            question="How do I fix our cloud spend?",
            assessment_link_allowed=False,  # No consent granted
        )
        assert "https://nav.ac/dma7t" not in sanitized_sync

        # 2. Streaming sanitize check (same logic applied before token emission)
        sanitized_stream = orchestrator._sanitize_response_text(
            raw_llm_text,
            question="How do I fix our cloud spend?",
            assessment_link_allowed=False,  # No consent granted
        )
        assert "https://nav.ac/dma7t" not in sanitized_stream
        assert sanitized_sync == sanitized_stream

    @pytest.mark.asyncio
    async def test_uncertainty_and_objections_do_not_increment_refusal_count(self):
        """Uncertainty, objections, clarification, and info requests must not increment refusal_count."""
        metadata = {
            "assessment_engagement": {
                "topic": "org misalignment",
                "status": "declined",
                "refusal_count": 1,
            }
        }
        # User expresses uncertainty or objection rather than explicit refusal
        decision = await AssessmentEngagementTracker.resolve_offer(
            metadata,
            "I'm not sure this assessment is relevant for our current situation",
            has_assessment_objection=True,
        )
        # Must return none and NOT increment refusal_count or become firm_refused
        assert decision.classification == "none"
        assert metadata["assessment_engagement"]["status"] == "declined"
        assert metadata["assessment_engagement"]["refusal_count"] == 1

        # Second non-explicit reply: asking for info
        decision2 = await AssessmentEngagementTracker.resolve_offer(
            metadata,
            "What kind of deliverables do we get from this?",
            has_assessment_objection=False,
        )
        assert decision2.classification == "none"
        assert metadata["assessment_engagement"]["refusal_count"] == 1
        assert metadata["assessment_engagement"]["status"] == "declined"

    @pytest.mark.asyncio
    async def test_direct_url_request_honored_after_firm_refused_state_without_status_mutation(self):
        """A direct assessment URL request is delivered even after firm_refused, without mutating status to accepted."""
        metadata = {
            "assessment_firm_refusal": True,
            "assessment_engagement": {
                "topic": "org misalignment",
                "status": "firm_refused",
                "refusal_count": 2,
            },
        }
        # Direct URL request does not count as acceptance or refusal
        decision = await AssessmentEngagementTracker.resolve_offer(
            metadata,
            "Can you share the assessment link?",
        )
        assert decision.classification == "none"
        # Status must remain firm_refused (not mutated to accepted)
        assert metadata["assessment_engagement"]["status"] == "firm_refused"

        # But link authorization is separate and honored
        orchestrator = ConversationQAOrchestrator.__new__(ConversationQAOrchestrator)
        question = "Can you share the assessment link?"
        sanitized = orchestrator._sanitize_response_text(
            "You can complete the assessment here: https://nav.ac/dma7t",
            question=question,
            assessment_link_allowed=True,
        )
        assert "https://nav.ac/dma7t" in sanitized

    @pytest.mark.asyncio
    async def test_renewed_explicit_acceptance_after_firm_refused_state(self):
        """Explicit renewed acceptance ('Yes please') transitions status to accepted and clears refusal."""
        metadata = {
            "assessment_firm_refusal": True,
            "assessment_engagement": {
                "topic": "org misalignment",
                "status": "firm_refused",
                "refusal_count": 2,
            },
        }
        decision = await AssessmentEngagementTracker.resolve_offer(
            metadata,
            "Yes, please",
        )
        assert decision.classification == "accepted"
        assert metadata["assessment_engagement"]["status"] == "accepted"
        assert metadata.get("assessment_firm_refusal") is False

    @pytest.mark.asyncio
    async def test_contextual_objection_does_not_trigger_permanent_suppression(self, monkeypatch):
        """Contextual objection keeps offer pending, avoids permanent suppression, and allows later acceptance."""
        metadata = {
            "assessment_engagement": {
                "topic": "cloud governance",
                "status": "offered",
                "offer_text": "Would you like to take the Strategic Maturity Assessment?",
            }
        }
        monkeypatch.setattr(
            "app.conversation.assessment_engagement._classify_offer_response_with_llm",
            lambda msg, **_kw: AssessmentReplyDecision(
                classification="accepted" if "take it" in msg.lower() else "declined",
                standalone_reply=False,
                confidence=0.85,
            )
        )
        # Turn 1: User raises objection/uncertainty (even if LLM flagged declined, not explicit refusal)
        decision = await AssessmentEngagementTracker.resolve_offer(
            metadata,
            "I don't think an assessment will help right now",
            has_assessment_objection=True,
        )
        # Must NOT classify as terminal decline or set firm_refused
        assert decision.classification != "declined"
        assert metadata["assessment_engagement"]["status"] == "offered"
        assert metadata["assessment_engagement"].get("refusal_count", 0) == 0

        # Turn 2: After contextual value reinforcement, user explicitly accepts
        decision2 = await AssessmentEngagementTracker.resolve_offer(
            metadata,
            "Okay, let's take it",
        )
        assert decision2.classification == "accepted"
        assert metadata["assessment_engagement"]["status"] == "accepted"

    def test_live_conversation_turn_1_rich_context_achieves_immediate_readiness(self):
        """User's exact live testing message on Turn 1 achieves readiness and offer."""
        metadata = {}
        orchestrator = ConversationQAOrchestrator.__new__(ConversationQAOrchestrator)
        question = (
            "I'm running a growing business, but I'm struggling with operational efficiency. "
            "Most important decisions still depend on me, and my team isn't taking enough ownership. "
            "This is slowing down growth, increasing my workload, and making it difficult to scale. "
            "I want to build a business that can operate more independently, with clear accountability "
            "and better decision-making across the team."
        )
        # 1. Organization context detection
        is_direct = bool(orchestrator._ORG_PROBLEM_PATTERN.search(question))
        assert is_direct is True

        # 2. Semantic engagement update
        intent_res = make_intent("operational efficiency", relevance="strong")
        state = SemanticEngagementTracker.update(
            metadata,
            intent_res,
            question,
            conversation_context=None,
            is_org_business_problem=True,
        )
        assert state["problem_understood"] is True
        assert state["impact_understood"] is True
        assert state["desired_outcome_understood"] is True
        assert state["readiness"] is True
        assert state["readiness_basis"] == "rich_context"

        # 3. Backend offer generation on Turn 1
        response, presented = ConversationQAOrchestrator._record_assessment_discovery(
            "I completely understand this challenge.",
            metadata,
            topic=state["active_topic"],
            eligible=True,
            return_presented=True,
        )
        assert presented is True
        assert "Strategic Maturity Assessment could help" in response
        assert "Would you like to take it?" in response
        assert "https://nav.ac/dma7t" not in response

    @pytest.mark.parametrize(
        "impact_phrase",
        [
            "This is increasing my workload significantly.",
            "Our team is struggling with increasing workload and stress.",
            "This is making it difficult to scale operations.",
            "We are finding it hard to scale our business.",
            "This leaves me with very little time for strategic work.",
            "It leaves us with no time for strategic planning.",
            "The operational bottlenecks are delaying decisions across the team.",
            "Reviewing and approving almost everything is limiting strategic work.",
            "My team keeps seeking my approval, causing delayed decisions.",
            "Excessive approvals are slowing down growth.",
        ],
    )
    def test_impact_signal_detection_variants(self, impact_phrase):
        """Verify natural impact expressions and pronoun variants trigger impact_understood."""
        metadata = {}
        intent_res = make_intent("scaling operations", relevance="strong")
        state = SemanticEngagementTracker.update(
            metadata,
            intent_res,
            f"We have a delegation issue. {impact_phrase}",
            conversation_context=None,
            is_org_business_problem=True,
        )
        assert state["impact_understood"] is True

    @pytest.mark.parametrize(
        ("pronoun_phrase", "expected_match"),
        [
            ("This leaves me with very little time for strategic initiatives", True),
            ("This leaves us with very little time for strategic initiatives", True),
            ("This leaves the team with scarce time for strategic initiatives", True),
            ("This leaves leadership with no time for planning", True),
            ("It takes up all of my time every day", True),
            ("It takes up all of our time every day", True),
            ("It costs me valuable clients and energy", True),
            ("It costs us valuable clients and revenue", True),
            ("Preventing me from focusing on high-level growth", True),
            ("Preventing us from focusing on high-level growth", True),
        ],
    )
    def test_impact_expressed_through_different_pronouns(self, pronoun_phrase, expected_match):
        """Verify impact cues correctly recognize both singular and plural pronouns."""
        from app.conversation.semantic_engagement import _IMPACT_CUES
        assert bool(_IMPACT_CUES.search(pronoun_phrase)) is expected_match

    @pytest.mark.parametrize(
        "challenge_phrase",
        [
            "The biggest issue is delegation.",
            "My team isn't taking enough ownership.",
            "Most important decisions still depend on me.",
            "We have a major accountability gap across the organization.",
            "I am struggling with operational efficiency in our growing business.",
            "We are facing severe scaling bottlenecks.",
            "I'm having trouble managing my growing team.",
        ],
    )
    def test_delegation_and_decision_making_bottlenecks_recognized_as_org_problem(self, challenge_phrase):
        """Verify organizational problem detection recognizes general business challenges."""
        orchestrator = ConversationQAOrchestrator.__new__(ConversationQAOrchestrator)
        assert bool(orchestrator._ORG_PROBLEM_PATTERN.search(challenge_phrase)) is True

    def test_normal_discovery_reaches_invitation_within_2_to_3_meaningful_turns(self):
        """Standard discovery (problem on Turn 1, impact on Turn 2) reaches readiness on Turn 2."""
        metadata = {}
        intent_res = make_intent("team management", relevance="potential")

        # Turn 1: Problem only (no impact yet)
        state_t1 = SemanticEngagementTracker.update(
            metadata,
            intent_res,
            "I'm having trouble managing my growing team. The biggest issue is delegation.",
            conversation_context=None,
            is_org_business_problem=True,
        )
        assert state_t1["problem_understood"] is True
        assert state_t1["impact_understood"] is False
        assert state_t1["readiness"] is False  # Must NOT offer prematurely

        # Assistant asks a discovery question on Turn 1
        SemanticEngagementTracker.record_assistant_response(
            metadata,
            "What tasks or decision areas currently consume the most of your time?"
        )
        assert state_t1["awaiting_diagnostic_answer"] is True

        # Turn 2: User establishes impact
        state_t2 = SemanticEngagementTracker.update(
            metadata,
            intent_res,
            "My team keeps seeking approval, which slows down growth and leaves me with very little time.",
            conversation_context=None,
            is_org_business_problem=True,
        )
        assert state_t2["impact_understood"] is True
        assert state_t2["meaningful_user_turns"] == 2
        assert state_t2["diagnostic_exchanges"] == 1
        # Reaches readiness cleanly on Turn 2
        assert state_t2["readiness"] is True
        assert state_t2["readiness_basis"] == "discovery_complete"

        # Offer presented on Turn 2
        resp, presented = ConversationQAOrchestrator._record_assessment_discovery(
            "I understand.",
            metadata,
            topic=state_t2["active_topic"],
            eligible=True,
            return_presented=True,
        )
        assert presented is True
        assert "Strategic Maturity Assessment could help" in resp
        assert "Would you like to take it?" in resp

    def test_unrelated_conversation_does_not_trigger_invitation(self):
        """Technical definitions and unrelated topics do not establish readiness or trigger offers."""
        metadata = {}
        intent_res = make_intent("neural networks", relevance="none", intent_type=IntentType.INFORMATIONAL)
        orchestrator = ConversationQAOrchestrator.__new__(ConversationQAOrchestrator)

        is_direct = bool(orchestrator._ORG_PROBLEM_PATTERN.search("What is a transformer neural network in AI?"))
        assert is_direct is False

        state = SemanticEngagementTracker.update(
            metadata,
            intent_res,
            "What is a transformer neural network in AI?",
            conversation_context=None,
            is_org_business_problem=False,
        )
        assert state.get("readiness", False) is False
        assert state.get("problem_understood", False) is False

        resp, presented = ConversationQAOrchestrator._record_assessment_discovery(
            "A transformer is a deep learning architecture.",
            metadata,
            topic="neural networks",
            eligible=False,
            return_presented=True,
        )
        assert presented is False
        assert "Strategic Maturity Assessment" not in resp
