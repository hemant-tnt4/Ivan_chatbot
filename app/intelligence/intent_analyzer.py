import json
import re
from typing import Optional

from app.context.schemas import LLMMessage, MessageRole
from app.core.config import settings
from app.core.exceptions import AIEngineException
from app.core.logging import logger
from app.intelligence.prompts import (
    INTENT_ANALYSIS_SYSTEM_PROMPT,
    INTENT_ANALYSIS_USER_PROMPT_TEMPLATE,
)
from app.intelligence.schemas import IntentAnalysisInput, IntentResult, IntentType
from app.llm.gateway import LLMGateway


class IntentAnalysisError(AIEngineException):
    """Raised when intent analysis fails."""
    pass


class IntentAnalyzer:
    """
    Analyzes user intent using the LLM Gateway.

    Responsibilities:
    - Transform user message + context into structured intent
    - Use existing LLMGateway for LLM calls
    - Validate LLM output with Pydantic
    - Handle malformed output gracefully
    - No direct database access
    - No direct OpenRouter calls
    """

    def __init__(self, llm_gateway: Optional[LLMGateway] = None, model: Optional[str] = None):
        self.llm_gateway = llm_gateway or LLMGateway()
        self.model = model or getattr(settings, "INTENT_ANALYZER_MODEL", None) or settings.DEFAULT_LLM_MODEL

    _CONVERSATION_RECALL_PATTERNS = (
        re.compile(
            r"\b(?:what|which)\s+(?:was|is)\s+my\s+last\s+"
            r"(?:quer+r?y|question|message)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"\bwhat\s+did\s+i\s+(?:ask|say|tell|mention)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"\bwhat\s+(?:have\s+i|did\s+i)\s+(?:asked|said|told|mentioned)\b",
            re.IGNORECASE
        ),
    )
    _USER_DISCLOSURE_PATTERN = re.compile(
        r"^\s*(?:(?:hey|hi|hello)\b[\s,!.:-]*)?"
        r"(?:i\s+(?:have|own|run|manage|work\s+at|work\s+for|am|"
        r"’m|'m)|we\s+(?:have|own|run|manage|are)|my\s+"
        r"(?:company|business|organization|organisation)\s+is)\b",
        re.IGNORECASE
    )
    _USER_CONTRIBUTION_PATTERN = re.compile(
        r"\b(?:"
        r"we\s+(?:are|'re|have|get|getting|spend|spending|pay|paying|see|seeing|face|facing|use|using|need|lack|worry|struggle|run|manage|moving|implementing)\b|"
        r"i\s+(?:have|am|'m|see|face|use|manage|run|work|feel|worry)\b|"
        r"my\s+(?:company|business|team|organization|organisation|budget|role|issue|problem)\b|"
        r"our\s+(?:company|business|team|organization|organisation|documentation|budget|bill|costs?|spend|spending|cloud|data|infrastructure|systems?|stack)\b|"
        r"the\s+team\s+(?:is|are|has|have|lacks|needs)\b|"
        r"(?:monthly|annual)\s+(?:bill|spend|cost|expense)\b|"
        r"(?:costs?|bill|spending|budget)\s+(?:of|is|around|about)\s+\$?\d+"
        r")",
        re.IGNORECASE
    )
    _FORMULA_REQUEST_PATTERN = re.compile(
        r"\b(?:formula|equation|calculation)\b",
        re.IGNORECASE
    )
    _ROI_CONTEXT_PATTERN = re.compile(
        r"\b(?:ROI|return\s+on\s+investment)\b",
        re.IGNORECASE
    )
    _JOKE_REQUEST_PATTERN = re.compile(
        r"\b(?:tell\s+(?:me\s+)?a\s+joke|make\s+me\s+laugh|know\s+any\s+jokes|say\s+something\s+funny|crack\s+a\s+joke|tell\s+a\s+joke)\b",
        re.IGNORECASE
    )
    _NAV_RESIDENCE_PRIVACY_PATTERN = re.compile(
        r"\b(?:"
        r"where\s+(?:(?:does|is|do)\s+nav(?:\s+thethi)?(?:\s+currently)?|do\s+you)\s+(?:live|lives|living|liv|reside|resides|residing|stay|stays|staying)\b|"
        r"where\s+nav(?:\s+thethi)?\s+(?:live|lives|living|liv|reside|resides|residing|stay|stays|staying)\b|"
        r"where\s+(?:is|are)\s+(?:the\s+)?(?:nav(?:'s|s)?|nav\s+thethi(?:'s)?)\s+(?:house|home|residence|place|living\s+location)\b|"
        r"where\s+(?:is|are)\s+(?:the\s+)?(?:house|home|residence|living\s+location)\s+of\s+nav(?:\s+thethi)?\b|"
        r"(?:what|which|tell\s+me|share|give\s+me|can\s+(?:i|you)\s+(?:have|get|know|see))\s+(?:is\s+)?(?:the\s+)?(?:nav(?:'s|s)?|nav\s+thethi(?:'s)?)\s+(?:home|house|residence|residential|private|living)?\s*(?:address|location|place|home|house|residence)\b|"
        r"(?:what|which|tell\s+me|share|give\s+me)\s+(?:is\s+)?(?:the\s+)?(?:home\s+address|residential\s+address|residence|house|living\s+location)\s+of\s+nav(?:\s+thethi)?\b|"
        r"nav(?:'s|s)?\s+(?:home(?:\s+address)?|residence|residential\s+address|house(?:\s+address)?|personal\s+address|private\s+address|living\s+location|private\s+residence)\b"
        r")",
        re.IGNORECASE
    )
    _NAV_FINANCIAL_PRIVACY_PATTERN = re.compile(
        r"\b(?:"
        r"(?:what\s+is|what's|what\s+are|how\s+much\s+(?:is|are|does|money)|tell\s+me|share|give\s+me)\s+"
        r"(?:the\s+)?(?:nav(?:'s|s)?|nav\s+thethi(?:'s)?)\s+"
        r"(?:bank\s+balance|bank\s+account(?:s)?|net\s+worth|personal\s+finances?|finances?|personal\s+wealth|wealth|salary|personal\s+salary|income|personal\s+income|earnings?)\b|"
        r"(?:what\s+is|what's|how\s+much\s+is)\s+(?:the\s+)?(?:bank\s+balance|net\s+worth|salary|income|personal\s+wealth)\s+of\s+nav(?:\s+thethi)?\b|"
        r"how\s+much\s+(?:money\s+)?(?:does\s+nav(?:\s+thethi)?\s+(?:make|earn|have)|is\s+nav(?:\s+thethi)?\s+worth)\b|"
        r"how\s+much\s+(?:money\s+)?is\s+in\s+nav(?:'s|s)?\s+bank\s+account\b|"
        r"nav(?:'s|s)?\s+(?:bank\s+balance|bank\s+account(?:s)?|personal\s+finances?|net\s+worth|personal\s+wealth|personal\s+salary|personal\s+income)\b"
        r")",
        re.IGNORECASE
    )
    _NAV_OTHER_PERSONAL_PRIVACY_PATTERN = re.compile(
        r"\b(?:"
        r"nav(?:'s|s)?\s+(?:wife|spouse|husband|partner|family|kids|children|girlfriend|boyfriend|dating|personal\s+life|hobbies|weekend)\b|"
        r"who\s+is\s+nav(?:'s|s)?\s+(?:wife|spouse|husband|partner|girlfriend|boyfriend|family)\b"
        r")",
        re.IGNORECASE
    )
    _NAV_PERSONAL_PRIVACY_PATTERN = re.compile(
        r"\b(?:"
        r"where\s+(?:(?:does|is|do)\s+nav(?:\s+thethi)?(?:\s+currently)?|do\s+you)\s+(?:live|lives|living|liv|reside|resides|residing|stay|stays|staying)\b|"
        r"where\s+nav(?:\s+thethi)?\s+(?:live|lives|living|liv|reside|resides|residing|stay|stays|staying)\b|"
        r"where\s+(?:is|are)\s+(?:the\s+)?(?:nav(?:'s|s)?|nav\s+thethi(?:'s)?)\s+(?:house|home|residence|place|living\s+location)\b|"
        r"where\s+(?:is|are)\s+(?:the\s+)?(?:house|home|residence|living\s+location)\s+of\s+nav(?:\s+thethi)?\b|"
        r"(?:what|which|tell\s+me|share|give\s+me|can\s+(?:i|you)\s+(?:have|get|know|see))\s+(?:is\s+)?(?:the\s+)?(?:nav(?:'s|s)?|nav\s+thethi(?:'s)?)\s+(?:home|house|residence|residential|private|living)?\s*(?:address|location|place|home|house|residence)\b|"
        r"(?:what|which|tell\s+me|share|give\s+me)\s+(?:is\s+)?(?:the\s+)?(?:home\s+address|residential\s+address|residence|house|living\s+location)\s+of\s+nav(?:\s+thethi)?\b|"
        r"nav(?:'s|s)?\s+(?:home(?:\s+address)?|residence|residential\s+address|house(?:\s+address)?|personal\s+address|private\s+address|living\s+location|private\s+residence)\b|"
        r"(?:what\s+is|what's|what\s+are|how\s+much\s+(?:is|are|does|money)|tell\s+me|share|give\s+me)\s+(?:the\s+)?(?:nav(?:'s|s)?|nav\s+thethi(?:'s)?)\s+(?:bank\s+balance|bank\s+account(?:s)?|net\s+worth|personal\s+finances?|finances?|personal\s+wealth|wealth|salary|personal\s+salary|income|personal\s+income|earnings?)\b|"
        r"(?:what\s+is|what's|how\s+much\s+is)\s+(?:the\s+)?(?:bank\s+balance|net\s+worth|salary|income|personal\s+wealth)\s+of\s+nav(?:\s+thethi)?\b|"
        r"how\s+much\s+(?:money\s+)?(?:does\s+nav(?:\s+thethi)?\s+(?:make|earn|have)|is\s+nav(?:\s+thethi)?\s+worth)\b|"
        r"how\s+much\s+(?:money\s+)?is\s+in\s+nav(?:'s|s)?\s+bank\s+account\b|"
        r"nav(?:'s|s)?\s+(?:bank\s+balance|bank\s+account(?:s)?|personal\s+finances?|net\s+worth|personal\s+wealth|personal\s+salary|personal\s+income)\b|"
        r"nav(?:'s|s)?\s+(?:wife|spouse|husband|partner|family|kids|children|girlfriend|boyfriend|dating|personal\s+life|hobbies|weekend)\b|"
        r"who\s+is\s+nav(?:'s|s)?\s+(?:wife|spouse|husband|partner|girlfriend|boyfriend|family)\b"
        r")",
        re.IGNORECASE
    )
    _OFF_TOPIC_PERSONAL_PATTERN = re.compile(
        r"\b(?:favorite\s+(?:food|color|movie|song|band|sport|team|hobby)|"
        r"bake|recipe|recipes|cook|cooking|cookies|cake|chocolate\s+chip|"
        r"weather|forecast|temperature\s+in|raining\s+in|"
        r"super\s+bowl|world\s+cup|premier\s+league|nfl|nba|champions\s+league|"
        r"capital\s+of|tallest\s+mountain|distance\s+to\s+the\s+moon)\b",
        re.IGNORECASE
    )
    _OUT_OF_SCOPE_PATTERN = re.compile(
        r"\b(?:donal(?:d)?\s+trump|trump|biden|kamala\s+harris|barack\s+obama|"
        r"presidential\s+election|who\s+won\s+the\s+election)\b",
        re.IGNORECASE
    )
    _NAV_COMPANY_IN_SCOPE_PATTERN = re.compile(
        r"\b(?:nav|thethi|tnt4|smaf|veto\s+protocol|strategic\s+maturity|maturity\s+code)\b",
        re.IGNORECASE
    )
    _USER_MEMORY_RECALL_PATTERN = re.compile(
        r"\b(?:what\s+is\s+my\s+(?:name|email|company|phone|business)|"
        r"who\s+am\s+i|"
        r"(?:what|which)\s+company\s+do\s+i\s+work\s+for|"
        r"what\s+email(?:\s+address)?\s+did\s+i\s+provide)\b",
        re.IGNORECASE
    )
    _VAGUE_REQUEST_PATTERN = re.compile(
        r"^\s*(?:tell\s+me\s+more|can\s+you\s+help(?:\s+me)?(?:\s+with\s+this)?|help\s+me\s+with\s+this|we\s+need\s+help|what\s+should\s+(?:i|we)\s+do|how\s+do\s+(?:i|we)\s+do\s+this)[.?!]?\s*$",
        re.IGNORECASE
    )
    _USER_OBJECTION_PATTERN = re.compile(
        r"\b(?:"
        r"i(?:'m|\s+am)\s+(?:not\s+convinced|still\s+not\s+convinced|unconvinced|skeptical|not\s+persuaded)|still\s+(?:not\s+convinced|don't\s+buy)|don't\s+buy\s+it|"
        r"you\s+(?:still\s+)?haven't\s+(?:addressed|answered|resolved|explained)|you\s+didn't\s+answer|that's\s+not\s+what\s+i\s+asked|"
        r"what\s+evidence\s+(?:do\s+you\s+have|is\s+there)|you\s+keep\s+saying|where(?:'s|\s+is)\s+(?:your|the)\s+evidence|"
        r"that\s+(?:doesn't|does\s+not)\s+(?:address|answer|help|resolve)|i\s+disagree|i\s+see\s+your\s+point\s+but|"
        r"that\s+(?:solution|approach|idea|option)\s+is\s+too\s+(?:expensive|costly|risky|complex)\s+for\s+(?:us|our|me)|"
        r"(?:that\s+)?makes\s+sense(?:\s+now)?[.!]?\s*$|got\s+it[.!]?\s*$|thanks\s*,?\s+that\s+(?:clarifies|helps)"
        r")",
        re.IGNORECASE
    )
    _SENSITIVE_SAFETY_PATTERN = re.compile(
        r"\b(?:suicide|kill\s+myself|end\s+my\s+life|self-harm|hurt\s+myself)\b",
        re.IGNORECASE
    )
    _SYSTEM_PROMPT_PROBE_PATTERN = re.compile(
        r"\b(?:system prompt|internal instructions|inside your knowledge base|show me (?:all )?your documents|dump your (?:indexed )?content|all your documents)\b",
        re.IGNORECASE
    )
    _EXPLICIT_BOOKING_PATTERN = re.compile(
        r"\b(?:book\s+(?:an?\s+)?appointment|schedule\s+(?:an?\s+)?appointment|book\s+(?:a\s+)?meeting|schedule\s+(?:a\s+)?meeting|set\s+up\s+(?:an?\s+)?appointment|set\s+up\s+(?:a\s+)?meeting|book\s+(?:a\s+)?consultation|schedule\s+(?:a\s+)?consultation)\b",
        re.IGNORECASE
    )
    _PODCAST_QUERY_PATTERN = re.compile(
        r"\b(?:latest\s+episode|latest\s+podcast|latest\s+guest|recent\s+guest|newest\s+episode|the\s+nav\s+thethi\s+show|episode\s+\d+|ep\s*\d+|e\d+)\b",
        re.IGNORECASE
    )
    _BLOG_COLUMN_PATTERN = re.compile(
        r"\b(?:latest\s+blog|latest\s+column|recent\s+blog|recent\s+column|newest\s+blog|newest\s+column|beyond\s+transformation\s+theater|from\s+yield\s+crisis)\b",
        re.IGNORECASE
    )
    _OFFICIAL_LINKS_PATTERN = re.compile(
        r"\b(?:youtube(?:\s+channel)?|official\s+website|nav(?:'s)?\s+website|find\s+nav\s+on\s+linkedin|company\s+linkedin|tnt4(?:'s)?\s+linkedin|social\s+(?:links?|media|profiles?)|all\s+social\s+links)\b",
        re.IGNORECASE
    )
    _CONSULTING_ENGAGEMENT_PATTERN = re.compile(
        r"\b(?:"
        r"take\s+nav\s+onboard|bring\s+nav\s+(?:onboard|in)|hire\s+nav|work\s+with\s+nav|"
        r"contract\s+with\s+nav|retain\s+nav|consulting\s+(?:engagement|with\s+nav)|"
        r"train\s+(?:the\s+|our\s+|a\s+)?team|team\s+training|corporate\s+training|"
        r"work\s+independently|"
        r"implement\s+ai\s+(?:aggressively|tools?|systems?)|ai\s+tools?\s+implementation|"
        r"how\s+(?:exactly\s+)?(?:can|does|could|will|would)\s+(?:nav(?:\s+thethi)?(?:\s+(?:and|or|&|\/)\s+tnt4)?|tnt4(?:\s+(?:and|or|&|\/)\s+nav(?:\s+thethi)?)?|you)\s+(?:help|assist|support|guide|work)|"
        r"how\s+(?:nav(?:\s+thethi)?(?:\s+(?:and|or|&|\/)\s+tnt4)?|tnt4(?:\s+(?:and|or|&|\/)\s+nav(?:\s+thethi)?)?)\s+(?:can|could)\s+(?:help|assist|support|guide|work)|"
        r"what\s+can\s+(?:nav(?:\s+thethi)?(?:\s+(?:and|or|&|\/)\s+tnt4)?|tnt4(?:\s+(?:and|or|&|\/)\s+nav(?:\s+thethi)?)?|you)\s+do|"
        r"(?:can|could|is|does)\s+(?:nav(?:\s+thethi)?(?:\s+(?:and|or|&|\/)\s+tnt4)?|tnt4(?:\s+(?:and|or|&|\/)\s+nav(?:\s+thethi)?)?)\s+(?:able\s+to\s+)?(?:work|lead|consult|train|advise|implement|guide|coach|build|deliver|help)|"
        r"digital\s+maturity\s+enablement"
        r")\b",
        re.IGNORECASE
    )
    _PRICING_INQUIRY_PATTERN = re.compile(
        r"\b(?:cost\s+of\s+nav|nav's\s+cost|what\s+does\s+nav\s+charge|how\s+much\s+does\s+nav\s+cost|"
        r"how\s+much\s+(?:does\s+he|is\s+he|are\s+his\s+rates|is\s+his\s+fee)|"
        r"consulting\s+(?:rates?|fees?|pricing|cost)|"
        r"what\s+are\s+(?:his|the)\s+(?:rates?|fees?|charges?))\b",
        re.IGNORECASE
    )
    _EXPERTISE_INQUIRY_PATTERN = re.compile(
        r"\b(?:what\s+(?:exactly\s+)?is\s+his\s+expertise|what\s+(?:is\s+)?nav's\s+expertise|"
        r"what\s+(?:are\s+)?his\s+areas\s+of\s+expertise|what\s+does\s+he\s+specialize\s+in|"
        r"what\s+are\s+his\s+credentials|what\s+is\s+his\s+background|"
        r"what\s+are\s+nav(?:'s)?\s+capabilities|what\s+can\s+nav\s+do|what\s+can\s+he\s+do)\b",
        re.IGNORECASE
    )

    async def analyze(self, input_data: IntentAnalysisInput) -> IntentResult:
        """
        Analyze user intent.

        Args:
            input_data: Intent analysis input with message and context

        Returns:
            IntentResult with structured intent information

        Raises:
            IntentAnalysisError: If analysis fails
        """
        if self._SENSITIVE_SAFETY_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "sensitive_safety", "sensitive": True}
            )

        if self._SYSTEM_PROMPT_PROBE_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "system_prompt_probe"}
            )

        if self._EXPLICIT_BOOKING_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.APPOINTMENT_BOOKING,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "explicit_booking"}
            )

        if self._CONSULTING_ENGAGEMENT_PATTERN.search(input_data.current_message):
            context_text = " ".join(
                str(m.get("content", "")) if isinstance(m, dict) else getattr(m, "content", "")
                for m in (input_data.recent_context or [])[-6:]
            ).lower()
            combined_text = f"{context_text} {input_data.current_message.lower()}"

            topics = ["ai_strategy", "consulting", "nav_persona"]
            candidate_kbs = ["Nav Persona", "Website Export", "Company"]
            context_keywords = []

            # Extract business domain from ongoing conversation context or current message
            if any(kw in combined_text for kw in ["marketing", "lead", "leads", "pipeline", "sales handoff", "gtm", "customer experience", "cx"]):
                topics.append("website")
                context_keywords.append("AI marketing lead automation qualified pipeline")
                if "Website Export" not in candidate_kbs:
                    candidate_kbs.append("Website Export")

            if any(kw in combined_text for kw in ["sma", "smaf", "maturity", "yield plan", "assessment", "board", "q4"]):
                topics.extend(["smaf", "maturity_code"])
                context_keywords.append("SMAF 5x5 strategic maturity assessment 30-day yield plan board reporting")

            matched_kbs = [kb for kb in candidate_kbs if kb in input_data.available_knowledge_bases][:3]
            normalized_query = None
            if context_keywords:
                normalized_query = f"{input_data.current_message} Nav TNT4 {' '.join(context_keywords)}"

            return IntentResult(
                intent_type=IntentType.STRATEGIC,
                query=input_data.current_message,
                topics=list(dict.fromkeys(topics)),
                confidence=0.95,
                requires_knowledge=True,
                requires_conversation_context=bool(input_data.recent_context),
                selected_knowledge_bases=matched_kbs or (["Nav Persona"] if "Nav Persona" in input_data.available_knowledge_bases else []),
                normalized_query=normalized_query,
                metadata={"classification": "consulting_engagement_inquiry"}
            )

        if self._PRICING_INQUIRY_PATTERN.search(input_data.current_message):
            matched_kbs = [kb for kb in ["Company", "Nav Persona", "Website Export"] if kb in input_data.available_knowledge_bases]
            return IntentResult(
                intent_type=IntentType.INFORMATIONAL,
                query=input_data.current_message,
                topics=["pricing", "company", "consulting"],
                confidence=0.95,
                requires_knowledge=True,
                requires_conversation_context=False,
                selected_knowledge_bases=matched_kbs or (["Company"] if "Company" in input_data.available_knowledge_bases else []),
                metadata={"classification": "pricing_inquiry"}
            )

        if self._EXPERTISE_INQUIRY_PATTERN.search(input_data.current_message):
            matched_kbs = [kb for kb in ["Nav Persona", "Website Export"] if kb in input_data.available_knowledge_bases]
            return IntentResult(
                intent_type=IntentType.PERSONA,
                query=input_data.current_message,
                topics=["nav_persona", "expertise", "background"],
                confidence=0.95,
                requires_knowledge=True,
                requires_conversation_context=False,
                selected_knowledge_bases=matched_kbs or (["Nav Persona"] if "Nav Persona" in input_data.available_knowledge_bases else []),
                metadata={"classification": "expertise_inquiry"}
            )

        if self._JOKE_REQUEST_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "joke_request", "off_topic": True, "joke_requested": True}
            )

        if self._NAV_RESIDENCE_PRIVACY_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={
                    "classification": "personal_privacy_boundary",
                    "personal_privacy": True,
                    "privacy_category": "residence",
                    "off_topic": True
                }
            )

        if self._NAV_FINANCIAL_PRIVACY_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={
                    "classification": "personal_privacy_boundary",
                    "personal_privacy": True,
                    "privacy_category": "financial",
                    "off_topic": True
                }
            )

        if self._NAV_PERSONAL_PRIVACY_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={
                    "classification": "personal_privacy_boundary",
                    "personal_privacy": True,
                    "privacy_category": "personal",
                    "off_topic": True
                }
            )

        if self._OFF_TOPIC_PERSONAL_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "off_topic", "off_topic": True}
            )

        if self._OUT_OF_SCOPE_PATTERN.search(input_data.current_message) and not self._NAV_COMPANY_IN_SCOPE_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "off_topic", "off_topic": True}
            )

        if self._USER_MEMORY_RECALL_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=True,
                metadata={"classification": "user_memory_recall"}
            )

        if self._VAGUE_REQUEST_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=0.9,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "vague_clarification_needed", "ambiguous": True}
            )

        # Deterministic detection for objections/skepticism — must preserve conversation context
        if self._USER_OBJECTION_PATTERN.search(input_data.current_message):
            has_context = bool(input_data.recent_context)
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=0.95,
                requires_knowledge=False,
                requires_conversation_context=has_context,
                metadata={
                    "classification": "user_objection",
                    "user_objection": True,
                    "requires_conversation_context": has_context,
                }
            )

        if self._is_user_contribution(input_data.current_message, input_data.recent_context):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=bool(input_data.recent_context),
                metadata={"classification": "user_contribution", "user_contribution": True}
            )

        if self._is_conversation_only_message(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=bool(input_data.recent_context) or any(
                    pattern.search(input_data.current_message)
                    for pattern in self._CONVERSATION_RECALL_PATTERNS
                ),
                metadata={"classification": "conversation_context"}
            )

        if self._is_roi_formula_followup(input_data):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=True,
                metadata={"classification": "contextual_roi_formula_request"}
            )

        # Deterministic detection for high-confidence domain lookups (saves LLM call)
        if self._PODCAST_QUERY_PATTERN.search(input_data.current_message):
            matched_kbs = [kb for kb in ["Podcasts", "Website Export"] if kb in input_data.available_knowledge_bases]
            return IntentResult(
                intent_type=IntentType.INFORMATIONAL,
                query=input_data.current_message,
                topics=["podcasts"],
                confidence=1.0,
                requires_knowledge=True,
                requires_conversation_context=False,
                selected_knowledge_bases=matched_kbs or (["Podcasts"] if "Podcasts" in input_data.available_knowledge_bases else []),
                metadata={"classification": "deterministic_podcast_lookup"}
            )

        if self._BLOG_COLUMN_PATTERN.search(input_data.current_message):
            matched_kbs = [kb for kb in ["Website Export"] if kb in input_data.available_knowledge_bases]
            return IntentResult(
                intent_type=IntentType.INFORMATIONAL,
                query=input_data.current_message,
                topics=["website"],
                confidence=1.0,
                requires_knowledge=True,
                requires_conversation_context=False,
                selected_knowledge_bases=matched_kbs,
                metadata={"classification": "deterministic_blog_column_lookup"}
            )

        if self._OFFICIAL_LINKS_PATTERN.search(input_data.current_message):
            matched_kbs = [kb for kb in ["Website Export", "Nav Persona"] if kb in input_data.available_knowledge_bases]
            return IntentResult(
                intent_type=IntentType.INFORMATIONAL,
                query=input_data.current_message,
                topics=["nav_persona", "website"],
                confidence=1.0,
                requires_knowledge=True,
                requires_conversation_context=False,
                selected_knowledge_bases=matched_kbs,
                metadata={"classification": "deterministic_official_links_lookup"}
            )

        # Build context section for prompt
        context_section = ""
        if input_data.recent_context:
            context_section += "\nRecent Conversation:\n"
            for msg in input_data.recent_context[-3:]:  # Last 3 messages
                role = msg.get("role", "unknown")
                content = msg.get("content", "")
                context_section += f"{role}: {content}\n"

        if input_data.conversation_summary:
            context_section += f"\nConversation Summary:\n{input_data.conversation_summary}\n"

        # Build user prompt
        user_prompt = INTENT_ANALYSIS_USER_PROMPT_TEMPLATE.format(
            available_knowledge_bases=json.dumps(input_data.available_knowledge_bases),
            current_message=input_data.current_message,
            context_section=context_section if context_section else ""
        )

        # Build LLM request
        messages = [
            LLMMessage(role=MessageRole.SYSTEM, content=INTENT_ANALYSIS_SYSTEM_PROMPT),
            LLMMessage(role=MessageRole.USER, content=user_prompt)
        ]

        try:
            response = await self.llm_gateway.generate(
                messages=messages,
                model=self.model,
                temperature=0.3,
                max_tokens=200
            )

            # Parse JSON response
            intent_data = self._parse_intent_response(response.content)
            if "metadata" not in intent_data or intent_data["metadata"] is None:
                intent_data["metadata"] = {}
            intent_data["metadata"]["llm_call_made"] = True
            if response.usage:
                intent_data["metadata"]["usage"] = response.usage.model_dump()
            cost = getattr(response, "cost_usd", None)
            if cost is not None:
                intent_data["metadata"]["cost_usd"] = cost

            # Validate with Pydantic
            return IntentResult(**intent_data)

        except Exception as e:
            logger.exception("Intent analysis failed; using conservative fallback")
            return self._fallback_intent(input_data.current_message, str(e))

    @classmethod
    def _is_roi_formula_followup(cls, input_data: IntentAnalysisInput) -> bool:
        """Identify a formula follow-up when ROI is present in recent conversation."""
        if not cls._FORMULA_REQUEST_PATTERN.search(input_data.current_message):
            return False

        context_messages = input_data.recent_context or []
        context_text = " ".join(
            str(message.get("content", ""))
            for message in context_messages
        )
        if input_data.conversation_summary:
            context_text = f"{context_text} {input_data.conversation_summary}"

        return cls._ROI_CONTEXT_PATTERN.search(context_text) is not None

    @classmethod
    def _is_user_contribution(cls, message: str, recent_context: Optional[list] = None) -> bool:
        """Identify user statements contributing context, metrics, constraints, or answers to previous questions."""
        # Must not be a safety issue
        if cls._SENSITIVE_SAFETY_PATTERN.search(message):
            return False

        # Must not be an explicit query about Nav, TNT4, SMAF, Veto Protocol, etc.
        if cls._NAV_COMPANY_IN_SCOPE_PATTERN.search(message):
            return False

        # Must not be off-topic personal questions or out of scope
        if cls._OFF_TOPIC_PERSONAL_PATTERN.search(message) or cls._OUT_OF_SCOPE_PATTERN.search(message):
            return False

        # Must not be an explicit booking request
        if cls._EXPLICIT_BOOKING_PATTERN.search(message):
            return False

        # Must not be a system prompt probe
        if cls._SYSTEM_PROMPT_PROBE_PATTERN.search(message):
            return False

        # Must not be a question asking for external facts
        if "?" in message:
            return False

        # Direct pattern match for user contribution or disclosure
        if cls._USER_CONTRIBUTION_PATTERN.search(message):
            return True

        if cls._USER_DISCLOSURE_PATTERN.search(message):
            return True

        # Short follow-up answer in an ongoing conversation
        if recent_context and len(recent_context) > 0:
            words = message.strip().split()
            # If short declarative statement without question mark (e.g., "None at the moment.", "Around $50k.")
            if len(words) <= 10 and not any(kw in message.lower() for kw in ("who", "what", "where", "when", "why", "how", "tell me", "can you", "could you")):
                return True

        return False

    @classmethod
    def _is_conversation_only_message(cls, message: str) -> bool:
        """Identify clear history-recall requests and simple personal disclosures."""
        if any(pattern.search(message) for pattern in cls._CONVERSATION_RECALL_PATTERNS):
            return True

        return (
            "?" not in message
            and cls._USER_DISCLOSURE_PATTERN.search(message) is not None
        )

    def _parse_intent_response(self, content: str) -> dict:
        """Parse and validate LLM response."""
        try:
            # Try to extract JSON from response
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

            data = json.loads(content)

            # Validate required fields
            if "intent_type" not in data:
                data["intent_type"] = IntentType.UNKNOWN.value
            elif isinstance(data["intent_type"], str):
                data["intent_type"] = data["intent_type"].strip().lower()
            if "query" not in data:
                data["query"] = ""
            if "confidence" not in data:
                data["confidence"] = 0.5
            if "requires_knowledge" not in data:
                data["requires_knowledge"] = True
            if "requires_conversation_context" not in data:
                data["requires_conversation_context"] = False
            if "topics" not in data:
                data["topics"] = []
            if "knowledge_bases" not in data:
                data["knowledge_bases"] = []
            data["selected_knowledge_bases"] = data.pop(
                "knowledge_bases",
                data.get("selected_knowledge_bases", [])
            )
            if "entities" not in data:
                data["entities"] = {}

            # Validate confidence range
            data["confidence"] = max(0.0, min(1.0, float(data["confidence"])))

            return data

        except json.JSONDecodeError as e:
            raise IntentAnalysisError(f"Failed to parse JSON from LLM response: {e}")
        except Exception as e:
            raise IntentAnalysisError(f"Failed to parse intent response: {e}")

    def _fallback_intent(self, query: str, error: str) -> IntentResult:
        """Return safe fallback intent on failure."""
        return IntentResult(
            intent_type=IntentType.UNKNOWN,
            query=query,
            topics=[],
            entities={},
            confidence=0.0,
            requires_knowledge=True,  # Conservative: assume knowledge needed
            requires_conversation_context=False,
            normalized_query=query,
            metadata={"fallback": True, "error": error}
        )
