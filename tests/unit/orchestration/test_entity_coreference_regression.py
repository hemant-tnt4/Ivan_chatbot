"""
Regression test suite for Global Conversation Context & Coreference Resolution.

Tests verified corrections for:
- Resolving pronouns using recent messages in reverse chronological order (newest to oldest).
- Prioritizing the active subject of the latest turn over older subjects.
- Correctly distinguishing topic switches.
- Explicit person in current question overriding older context.
- Detecting genuinely ambiguous referents and prompting concise clarification.
"""

from dataclasses import dataclass
import pytest
from app.retrieval.entity_matching import resolve_coreference


@dataclass
class ConversationMessageMock:
    content: str
    role: str = "user"


class TestConversationCoreferenceResolution:
    """Verifies that conversational context resolves using recent reverse-chronological subjects."""

    def test_latest_turn_takes_precedence_over_older_turn(self):
        # Turn 1: Scott Brinker
        # Turn 2: Scott Berg
        # Turn 3: "What were his main takeaways?" -> Must be Scott Berg, NOT Scott Brinker
        history = [
            ConversationMessageMock("What did Scott Brinker discuss with Nav?", role="user"),
            ConversationMessageMock("Scott Brinker discussed MarTech stack complexity and lack of tool pruning.", role="assistant"),
            ConversationMessageMock("Now tell me about Scott Berg.", role="user"),
            ConversationMessageMock("Scott Berg appeared on Episode 10 to discuss why CMOs are disappearing and GTM metrics.", role="assistant"),
        ]
        resolved_q, entity, is_ambig, candidates = resolve_coreference(
            "What were his main takeaways?",
            history
        )
        assert entity == "Scott Berg"
        assert "Scott Berg" in resolved_q
        assert is_ambig is False

    def test_reverse_order_switched_sequence(self):
        # Turn 1: Scott Berg
        # Turn 2: Scott Brinker
        # Turn 3: "What did he discuss?" -> Must be Scott Brinker
        history = [
            ConversationMessageMock("Tell me about Scott Berg.", role="user"),
            ConversationMessageMock("Scott Berg discussed revenue attribution.", role="assistant"),
            ConversationMessageMock("What about Scott Brinker?", role="user"),
            ConversationMessageMock("Scott Brinker was a panelist on Webinar 1.", role="assistant"),
        ]
        resolved_q, entity, is_ambig, candidates = resolve_coreference(
            "What did he discuss?",
            history
        )
        assert entity == "Scott Brinker"
        assert "Scott Brinker" in resolved_q
        assert is_ambig is False

    def test_ambiguous_two_people_in_same_turn(self):
        # Both Scott Brinker and Scott Berg mentioned in the same turn
        history = [
            ConversationMessageMock("Compare Scott Brinker and Scott Berg.", role="user"),
            ConversationMessageMock("Both Scott Brinker and Scott Berg discussed marketing and AI.", role="assistant")
        ]
        resolved_q, entity, is_ambig, candidates = resolve_coreference(
            "What was his view?",
            history
        )
        assert is_ambig is True
        assert set(candidates) == {"Scott Brinker", "Scott Berg"}

    def test_gender_pronoun_disambiguation(self):
        # Rhona Bradshaw (female) and Scott Berg (male) in same turn
        history = [
            ConversationMessageMock("Compare Scott Berg and Rhona Bradshaw.", role="user"),
            ConversationMessageMock("Scott Berg and Rhona Bradshaw were panelists on Webinar 2.", role="assistant")
        ]
        # "What were her takeaways?" -> Must resolve to Rhona Bradshaw
        res_q_her, entity_her, is_ambig_her, _ = resolve_coreference("What were her takeaways?", history)
        assert is_ambig_her is False
        assert entity_her == "Rhona Bradshaw"
        assert "Rhona Bradshaw" in res_q_her

        # "What were his takeaways?" -> Must resolve to Scott Berg
        res_q_his, entity_his, is_ambig_his, _ = resolve_coreference("What were his takeaways?", history)
        assert is_ambig_his is False
        assert entity_his == "Scott Berg"
        assert "Scott Berg" in res_q_his

    def test_topic_switch_to_clear_new_subject(self):
        history = [
            ConversationMessageMock("What did Bill Schmarzo say about data quality?", role="user"),
            ConversationMessageMock("Bill Schmarzo emphasized starting with business outcomes.", role="assistant"),
            ConversationMessageMock("Switching gears, let's talk about Antonio Nieto-Rodriguez.", role="user"),
            ConversationMessageMock("Antonio Nieto-Rodriguez focuses on the project economy.", role="assistant"),
        ]
        resolved_q, entity, is_ambig, _ = resolve_coreference(
            "What is his perspective on AI projects?",
            history
        )
        assert entity == "Antonio Nieto-Rodriguez"
        assert is_ambig is False

    def test_explicit_person_in_current_query_overrides_older_context(self):
        history = [
            ConversationMessageMock("What did Scott Brinker discuss?", role="user"),
            ConversationMessageMock("Scott Brinker discussed MarTech stacks.", role="assistant"),
        ]
        # Current message explicitly names Scott Berg
        resolved_q, entity, is_ambig, _ = resolve_coreference(
            "Tell me about Scott Berg and his episode",
            history
        )
        assert entity == "Scott Berg"
        assert is_ambig is False

    def test_relative_references_like_that_guest(self):
        history = [
            ConversationMessageMock("Who is Gary Lyng?", role="user"),
            ConversationMessageMock("Gary Lyng is an executive who appeared on The Nav Thethi Show.", role="assistant"),
        ]
        resolved_q, entity, is_ambig, _ = resolve_coreference(
            "Where can I listen to that guest?",
            history
        )
        assert entity == "Gary Lyng"
        assert "Gary Lyng" in resolved_q
        assert is_ambig is False

    def test_this_person_reference(self):
        history = [
            ConversationMessageMock("Tell me about Justin Robbins.", role="user"),
            ConversationMessageMock("Justin Robbins discussed contact center maturity.", role="assistant"),
        ]
        resolved_q, entity, is_ambig, _ = resolve_coreference(
            "What did this person think about AI adoption?",
            history
        )
        assert entity == "Justin Robbins"
        assert "Justin Robbins" in resolved_q
        assert is_ambig is False

    def test_the_other_individual_contrast(self):
        history = [
            ConversationMessageMock("Compare Scott Brinker and Scott Berg.", role="user"),
            ConversationMessageMock("Scott Brinker and Scott Berg discussed marketing and growth.", role="assistant"),
            ConversationMessageMock("What were Scott Berg's takeaways?", role="user"),
            ConversationMessageMock("Scott Berg emphasized sales and marketing alignment.", role="assistant"),
        ]
        resolved_q, entity, is_ambig, _ = resolve_coreference(
            "Now what did the other individual say?",
            history
        )
        assert entity == "Scott Brinker"
        assert "Scott Brinker" in resolved_q
        assert is_ambig is False
