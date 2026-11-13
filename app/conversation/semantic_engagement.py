"""Conversation-scoped semantic readiness tracking for assessment engagement.

The tracker deliberately keeps its public API small so existing orchestrator
call sites can continue using ``update`` and ``record_assistant_response``.
Semantic judgments come from the existing intent analyzer; deterministic
question classification and state transitions provide safe fallbacks.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any


_ACKNOWLEDGEMENT = re.compile(
    r"^(?:yes|yeah|yep|yup|no|nope|nah|ok|okay|sure|thanks|thank you|"
    r"got it|understood|not sure|not really|i don't know|i do not know|no idea)[.! ]*$",
    re.IGNORECASE,
)

_SHORT_NON_SUBSTANTIVE_REPLY = re.compile(
    r"^(?:not sure|not really|i don't know|i do not know|no idea|same here|"
    r"nothing yet|not at the moment|maybe|perhaps)[.! ]*$",
    re.IGNORECASE,
)

_IMPACT_CUES = re.compile(
    r"\b(?:"
    # Causation / consequence openers
    r"because|as a result|which means|leading to|causing|consequence|so that|"
    # Cost / spending
    r"costs?\s+(?:me|us|the\s+(?:company|team|business))|"
    r"spend(?:ing)?\s+(?:most|all|hours|days|too\s+much\s+time)|"
    # Time / strategic constraint / workload
    r"takes?\s+up\s+(?:all|most|too\s+much|valuable)?\s*(?:of\s+)?(?:my|our)?\s*time|"
    r"(?:leaves?|leaving)\s+(?:me|us|the\s+team|leadership)\b|"
    r"(?:very\s+)?little\s+(?:to\s+no\s+)?time\s+for|"
    r"(?:no|less|scarce)\s+time\s+for\s+(?:strategic|planning|growth)|"
    r"limit(?:ing|s)?\s+(?:strategic|growth|our\s+ability)|"
    r"prevent(?:ing|s)?\s+(?:me|us)\s+from|"
    r"(?:increas\w*|heavy|high|overwhelm\w*)\s+(?:my|our|the)?\s*workload|"
    r"workload\s+(?:is\s+)?(?:increasing|heavy|too\s+high|overwhelming)|"
    # Growth / Scaling / Bottlenecks
    r"slow(?:s|ing|ed)?\s+down\s+(?:growth|progress|operations?|scaling|decisions?)|"
    r"slow(?:s|ing)?\s+(?:growth|progress|scaling|decisions?)|"
    r"(?:difficult|hard|struggl\w*|unable|cannot|can't|fail\w*)\s+to\s+scale|"
    r"scal(?:ing|ability)\s+(?:challenges?|issues?|problems?|bottlenecks?)|"
    r"(?:operational\s+)?bottlenecks?|bottlenecking|"
    # Approvals / Decision delays
    r"delayed?\s+decisions?|decision\w*\s+(?:are\s+)?delayed|delays?\s+in\s+decision\w*|"
    r"review(?:ing)?\s+and\s+approv(?:ing)?|"
    r"(?:excessive|constant|endless)\s+approvals?|"
    r"(?:approv(?:ing|al)\s+(?:almost\s+)?everything)|"
    r"(?:need|needs|seeking|waits?\s+for)\s+(?:my|our)?\s*approval|"
    # General impact & operational pain
    r"affects?|impacts?|delays?|delay|rework|lost\s+(?:revenue|time|clients?|customers?|deals?)|"
    r"missed\s+deadlines?|customer\s+complaints?|churn|burnout"
    r")\b",
    re.IGNORECASE,
)

_OUTCOME_CUES = re.compile(
    r"\b(?:want to|aim to|goal is|need to|trying to|hope to|looking to|so we can|"
    r"so that we|would like to|plan to|objective is|our priority is|we intend to|"
    r"build a (?:business|company|team)|operate more independently|free up (?:my|our)?\s*time)\b",
    re.IGNORECASE,
)
_FIRST_PERSON_PATTERN = re.compile(
    r"\b(?:i|i'm|i've|i'd|i'll|me|my|mine|we|we're|we've|our|ours|you|your)\b",
    re.IGNORECASE,
)

_URL_PATTERN = re.compile(r"https?://|www\.|@|\.com|\.co", re.IGNORECASE)

# Exclude only explicit calls to action. Do not blacklist conversational
# openings such as "would you like", because they can introduce discovery.
_ASSESSMENT_CTA = re.compile(
    r"\b(?:take|start|begin|complete|fill\s*out|open|access|do|send|share|"
    r"go\s+through)\b.{0,70}\b(?:strategic\s+maturity\s+)?assessment\b|"
    r"\bassessment\b.{0,50}\b(?:link|start|complete|take|send|share)\b",
    re.IGNORECASE,
)

_APPOINTMENT_CTA = re.compile(
    r"\b(?:book|schedule|reserve|confirm|arrange|set\s+up)\b.{0,70}"
    r"\b(?:appointment|meeting|call|consultation|slot|time|session)\b|"
    r"\b(?:appointment|meeting|consultation)\s+(?:booking|slot)\b",
    re.IGNORECASE,
)

_GENERIC_CONVERSATIONAL_QUESTION = re.compile(
    r"^(?:does that help|did that answer your question|is that clear|"
    r"anything else|would you like me to help(?: with that)?|"
    r"can i help with anything else)[?.! ]*$",
    re.IGNORECASE,
)

# A question must contain a discovery action or an organizational/problem cue.
# This avoids counting generic questions such as "What do you think?".

_DIAGNOSTIC_CUES = re.compile(
    r"\b(?:describe|explain|walk me through|tell me more|share|clarify|"
    r"elaborate|expand on|outline|identify|happen\w*|affect\w*|impact\w*|"
    r"cause\w*|lead to|delay\w*|process\w*|decision\w*|team|customer\w*|"
    r"goal\w*|outcome\w*|challenge\w*|problem\w*|issue\w*|bottleneck\w*|"
    r"workflow\w*|operation\w*|risk\w*|cost\w*|result\w*|frequency|"
    r"often|measure\w*|handle\w*|manage\w*|depend\w*|approval\w*|"
    r"growth|scale\w*|capacity|resource\w*|quality|delivery|"
    r"performance|priority|responsibility|accountability|"
    r"handoff\w*|escalation\w*|rework\w*|achieve\w*|"
    r"improve\w*|change\w*|target\w*|success|objective\w*)\b",
    re.IGNORECASE,
)

_QUESTION_OPENERS = re.compile(
    r"^(?:what|how|why|where|when|which|who|whose|can|could|would|"
    r"do|does|did|are|is|have|has)\b",
    re.IGNORECASE,
)


class SemanticEngagementTracker:
    """Track organizational-topic discovery and assessment readiness.

    ``update`` is called once per user turn. ``record_assistant_response`` is
    called after the assistant response has passed the assessment-offer gate.
    A diagnostic exchange is counted only when a meaningful user response
    follows a diagnostic question recorded by the latter method.
    """

    STATE_KEY = "semantic_engagement"

    # Keep thresholds centralized so they can be tuned without changing the
    # tracker state model or orchestrator interface.
    EARLY_READINESS_EXCHANGES = 1
    STANDARD_READINESS_EXCHANGES = 1

    @staticmethod
    def _signals(intent_result: Any) -> dict:
        signals = getattr(intent_result, "engagement_signals", None)
        return signals if isinstance(signals, dict) else {}

    @staticmethod
    def _message_signature(message: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", (message or "").casefold()))

    @staticmethod
    def _topic_tokens(topic: str) -> set[str]:
        stop_words = {"the", "and", "for", "with", "our", "your", "business"}
        return {
            token
            for token in re.findall(r"[a-z0-9]+", (topic or "").casefold())
            if len(token) > 2 and token not in stop_words
        }

    @classmethod
    def _validate_topic_label(cls, label: Any) -> str:
        """Enforces strict constraints on topic phrases before they enter state."""
        if not label:
            return ""
        text = " ".join(str(label).split())
        if not text or len(text) > 90 or len(text.split()) > 10:
            return ""
        if _FIRST_PERSON_PATTERN.search(text):
            return ""
        if _URL_PATTERN.search(text):
            return ""
        if re.search(r"[.!?](?:\s|$)", text):
            return ""
        return text

    @classmethod
    def _derive_topic(
        cls, intent_result: Any, metadata: dict, signals: dict, message: str
    ) -> str:
        """Derives a safe noun phrase topic. NEVER falls back to the raw user message."""
        # 1. Try the strict LLM topic_label first
        topic_label = getattr(intent_result, "topic_label", None)
        if not topic_label and isinstance(getattr(intent_result, "metadata", None), dict):
            topic_label = intent_result.metadata.get("topic_label")
            
        valid_label = cls._validate_topic_label(topic_label)
        if valid_label:
            return valid_label
            
        # 2. Fallback to existing signal topic if it passes strict validation
        signal_topic = cls._validate_topic_label(signals.get("topic"))
        if signal_topic:
            return signal_topic

        # 3. Try to use previously established safe topics. NEVER fall back to raw message.
        prior = str(
            metadata.get("original_problem_statement") 
            or metadata.get("last_discussed_topic") 
            or ""
        )
        return cls._validate_topic_label(prior)

    
    @staticmethod
    def _extract_questions(response: str) -> list[str]:
        """Extract individual questions without preceding declarative sentences."""
        if not response:
            return []

        # Split at sentence boundaries so a diagnostic question is not prefixed
        # with an earlier acknowledgement or explanatory sentence.
        segments = re.split(r"(?<=[.!?])\s+|\n+", response.strip())

        return [
            segment.strip()
            for segment in segments
            if "?" in segment and segment.strip()
        ]


    @classmethod
    def _is_diagnostic_question(cls, question: str) -> bool:
        """Classify question purpose without blacklisting generic phrase openings."""
        normalized = " ".join((question or "").casefold().split())
        if not normalized:
            return False

        # Explicit offer/booking calls to action are never discovery questions.
        if _ASSESSMENT_CTA.search(normalized) or _APPOINTMENT_CTA.search(normalized):
            return False
        # Questions about the assessment itself are clarification, not discovery.
        if re.search(r"\bassessment\b", normalized):
            return False
        if _GENERIC_CONVERSATIONAL_QUESTION.fullmatch(normalized):
            return False

        # "Would you like to explain ...?" is diagnostic; "Would you like to
        # take the assessment?" was already excluded above.
        has_discovery_cue = bool(_DIAGNOSTIC_CUES.search(normalized))
        has_question_opener = bool(_QUESTION_OPENERS.search(normalized))
        return has_discovery_cue and has_question_opener

    @classmethod
    def update(
        cls,
        metadata: dict,
        intent_result: Any,
        user_message: str,
        conversation_context: Any = None,
        *,
        is_org_business_problem: bool = False,
        suppressed: bool = False,
    ) -> dict:
        """Update state once for the current user turn and return its snapshot."""
        state = metadata.setdefault(cls.STATE_KEY, {})
        if not isinstance(state, dict):
            state = {}
            metadata[cls.STATE_KEY] = state

        signals = cls._signals(intent_result)
        relation = signals.get("topic_relation", "uncertain")
        relevance = getattr(intent_result, "assessment_relevance", "none")
        raw_intent_type = getattr(intent_result, "intent_type", None)
        intent_type = getattr(raw_intent_type, "value", raw_intent_type)
        relevant = bool(
            is_org_business_problem or relevance in {"strong", "potential"}
        )
        message = (user_message or "").strip()
        signature = cls._message_signature(message)

        # Interruptions, booking turns, unrelated turns and suppressed turns
        # must not erase accumulated discovery or consume a pending question.
        if (
            relation == "interruption"
            or intent_type == "appointment_booking"
            or not relevant
        ):
            state["interrupted"] = True
            state.setdefault("readiness", False)
            state["last_turn_relevant"] = False
            return state

        if suppressed:
            state.setdefault("readiness", False)
            state["last_turn_relevant"] = False
            return state

        topic = cls._derive_topic(intent_result, metadata, signals, message)
        prior_topic = str(state.get("active_topic") or "")
        prior_tags = set(state.get("topic_tags") or [])
        current_tags = {
            str(item).strip().casefold().replace("_", " ")
            for item in (getattr(intent_result, "topics", None) or [])
            if str(item).strip()
        }

        # Only an explicit semantic new_topic classification resets discovery.
        if relation == "uncertain" and prior_topic and state.get("interrupted"):
            relation = "continuation"

        if relation == "new_topic":
            state.clear()
            prior_topic = ""

        if not prior_topic or relation == "new_topic":
            state.update(
                active_topic=topic,
                topic_tags=sorted(current_tags),
                meaningful_user_turns=0,
                user_disclosures=[],
                diagnostic_exchanges=0,
                diagnostic_question_sequence=0,
                pending_diagnostic_question=None,
                awaiting_diagnostic_answer=False,
                problem_understood=False,
                impact_understood=False,
                desired_outcome_understood=False,
                assessment_status="not_offered",
            )
        elif topic:
            # Keep the original topic label stable across semantic paraphrases.
            state["topic_tags"] = sorted(prior_tags | current_tags)
            if not state.get("active_topic"):
                state["active_topic"] = topic

        state["interrupted"] = False
        state["last_turn_relevant"] = True
        state["assessment_relevance"] = relevance

        history = getattr(conversation_context, "recent_messages", None) or []
        user_history = [
            str(getattr(item, "content", "") or "")
            for item in history
            if str(
                getattr(
                    getattr(item, "role", None),
                    "value",
                    getattr(item, "role", ""),
                )
            ).lower()
            == "user"
        ]
        summary = getattr(conversation_context, "summary", None)
        summary_text = getattr(
            summary,
            "summary_text",
            summary if isinstance(summary, str) else "",
        ) or ""
        fact_text = " ".join(
            str(item.get("original_value") or item.get("value") or "")
            for item in (metadata.get("fact_ledger") or [])
            if isinstance(item, dict)
        )
        accumulated_text = " ".join(
            user_history + [message, str(summary_text), fact_text]
        )

        if "meaningful_progress" in signals:
            meaningful = signals.get("meaningful_progress") is True
        else:
            meaningful = bool(
                message
                and not _ACKNOWLEDGEMENT.fullmatch(message)
                and not _SHORT_NON_SUBSTANTIVE_REPLY.fullmatch(message)
                and len(message.split()) >= 3
            )

        if signals.get("repeated_information") is True:
            meaningful = False

        disclosure_key = (
            hashlib.sha256(signature.encode("utf-8")).hexdigest()
            if signature
            else ""
        )
        previous_signatures = state.setdefault("user_disclosures", [])
        if disclosure_key and disclosure_key in previous_signatures:
            meaningful = False

        if meaningful and disclosure_key:
            previous_signatures.append(disclosure_key)
            del previous_signatures[:-12]
            state["meaningful_user_turns"] = (
                int(state.get("meaningful_user_turns", 0)) + 1
            )

            # One assistant response creates at most one pending exchange, so
            # multiple questions in that response cannot inflate the counter.
            pending_question = state.get("pending_diagnostic_question")
            if state.get("awaiting_diagnostic_answer") and pending_question:
                pending_question["status"] = "answered"
                pending_question["answered_by_signature"] = disclosure_key
                state["diagnostic_exchanges"] = (
                    int(state.get("diagnostic_exchanges", 0)) + 1
                )
                state["last_answered_diagnostic_question"] = pending_question.get(
                    "question"
                )
                state["pending_diagnostic_question"] = None
                state["awaiting_diagnostic_answer"] = False

        state["problem_understood"] = bool(
            state.get("problem_understood")
            or signals.get("problem_understood") is True
            or (meaningful and relevance in {"strong", "potential"})
        )
        state["impact_understood"] = bool(
            state.get("impact_understood")
            or signals.get("impact_understood") is True
            or _IMPACT_CUES.search(accumulated_text)
        )
        state["desired_outcome_understood"] = bool(
            state.get("desired_outcome_understood")
            or signals.get("desired_outcome_understood") is True
            or _OUTCOME_CUES.search(accumulated_text)
        )

        dynamic_problem = getattr(
            intent_result, "dynamic_problem_statement", None
        )
        if not dynamic_problem:
            intent_metadata = getattr(intent_result, "metadata", None)
            if isinstance(intent_metadata, dict):
                dynamic_problem = intent_metadata.get("dynamic_problem_statement")

        if dynamic_problem and str(dynamic_problem).strip().casefold() not in {
            "none",
            "",
        }:
            state["dynamic_problem_statement"] = str(dynamic_problem).strip()
            if not state.get("active_topic"):
                state["active_topic"] = state["dynamic_problem_statement"]

        cls._evaluate_readiness(state)
        return state

    @classmethod
    def _evaluate_readiness(cls, state: dict) -> dict:
        """Evaluate mutually exclusive early and standard readiness paths."""
        has_problem = bool(
            state.get("dynamic_problem_statement") or state.get("active_topic")
        )
        problem_understood = state.get("problem_understood") is True
        impact_understood = state.get("impact_understood") is True
        desired_outcome_understood = (
            state.get("desired_outcome_understood") is True
        )
        diagnostic_exchanges = int(state.get("diagnostic_exchanges", 0))
        meaningful_turns = int(state.get("meaningful_user_turns", 0))

        early_ready = bool(
            has_problem
            and problem_understood
            and impact_understood
            and desired_outcome_understood
            and (
                diagnostic_exchanges >= cls.EARLY_READINESS_EXCHANGES
                or meaningful_turns >= 1
            )
        )
        standard_ready = bool(
            has_problem
            and problem_understood
            and impact_understood
            and (
                diagnostic_exchanges >= cls.STANDARD_READINESS_EXCHANGES
                or meaningful_turns >= 2
            )
        )

        state["readiness"] = early_ready or standard_ready
        if early_ready:
            state["readiness_basis"] = "rich_context"
        elif standard_ready:
            state["readiness_basis"] = "discovery_complete"
        else:
            state["readiness_basis"] = None
        return state

    
    @classmethod
    def record_assistant_response(cls, metadata: dict, response: str) -> dict:
        """Record one pending diagnostic exchange from the assistant response."""
        state = metadata.get(cls.STATE_KEY)

        if not isinstance(state, dict) or not state.get("last_turn_relevant"):
            return state or {}

        if state.get("readiness"):
            state["pending_diagnostic_question"] = None
            state["awaiting_diagnostic_answer"] = False
            state["last_diagnostic_question"] = None
            return state

        questions = cls._extract_questions(response)

        diagnostic_questions = [
            question
            for question in questions
            if cls._is_diagnostic_question(question)
        ]

        if not diagnostic_questions:
            state["pending_diagnostic_question"] = None
            state["awaiting_diagnostic_answer"] = False
            state["last_diagnostic_question"] = None
            return state

        # Multiple diagnostic questions in one assistant turn count as
        # one exchange. Keep the last diagnostic question as pending.
        selected_question = diagnostic_questions[-1][:500]

        sequence = int(state.get("diagnostic_question_sequence", 0)) + 1
        state["diagnostic_question_sequence"] = sequence

        state["pending_diagnostic_question"] = {
            "question": selected_question,
            "topic": state.get("active_topic"),
            "sequence": sequence,
            "status": "awaiting_answer",
        }

        state["awaiting_diagnostic_answer"] = True
        state["last_diagnostic_question"] = selected_question[:240]

        return state
