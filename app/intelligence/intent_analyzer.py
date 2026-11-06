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
from app.intelligence.privacy_context import (
    classify_privacy_context,
    classify_health_tone_tier,
    compute_humor_policy,
    compute_evidence_coverage,
    compute_gap_strategy,
    is_nav_health_statement,
    is_privacy_request_form,
)
from app.intelligence.schemas import (
    ConversationMode,
    EvidenceCoverage,
    GapStrategy,
    HumorPolicy,
    IntentAnalysisInput,
    IntentResult,
    IntentType,
    NavConcernClassification,
    ScopeFit,
)
from app.intelligence.nav_concern_classifier import NavConcernClassifier
from app.intelligence.task_policy import TaskExecutionPolicy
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
            r"\bwhat\s+did\s+i\s+(?:ask|say|tell|mention|provide|share|give)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"\bwhat\s+(?:have\s+i|did\s+i)\s+(?:asked|said|told|mentioned|provided|shared|given)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"\b(?:summarize|recall|list|what\s+(?:were|are|was|is))\s+(?:our|the|my)?\s*(?:customer\s+figures|customer\s+numbers|customer\s+data|customer\s+metrics|churn\s+numbers|figures|metrics)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"\b(?:what\s+were\s+our|what\s+was\s+our)\s+(?:marketing\s+budget|month\s*\d+)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"\b(?:summarize|recap|what\s+was|review|outline)\s+(?:(?:the|our|my|their)\s+)?(?:recent\s+|latest\s+|last\s+|previous\s+|prior\s+|private\s+|past\s+)*(?:discussion|conversation|chat|meeting|call|exchange|talk)\b",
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
        r"we\s+(?:are|'re|have|get|getting|spend|spending|spent|pay|paying|paid|generated?|see|seeing|face|facing|use|using|need|lack|worry|struggle|run|manage|moving|implementing)\b|"
        r"i\s+(?:have|am|'m|see|face|use|manage|run|work|feel|worry)\b|"
        r"my\s+(?:company|business|team|organization|organisation|budget|role|issue|problem)\b|"
        r"our\s+(?:[\w-]+\s+)?(?:company|business|team|organization|organisation|documentation|budget|bill|costs?|spend|spending|cloud|data|infrastructure|systems?|stack)\b|"
        r"the\s+team\s+(?:is|are|has|have|lacks|needs)\b|"
        r"(?:monthly|annual)\s+(?:bill|spend|cost|expense)\b|"
        r"(?:costs?|bill|spending|budget)\s+(?:of|is|around|about)\s+\$?\d+|"
        r"month\s*\d+\s*:|"
        r"month\s*\d+\s*(?:revenue|customers?|figures?|data|metrics?)\b|"
        r"(?:opening|closing|acquired|churn|churned|lost)\s*(?:customers?|were|was|is|are|:|\d+)\b|"
        r"revenue\s+(?:was|is|has\s+been)\s+(?:subsequently\s+)?(?:corrected|updated|revised)\b"
        r")",
        re.IGNORECASE
    )
    _USER_CALCULATION_PATTERN = re.compile(
        r"\b(?:"
        r"calculate\s+(?:the\s+)?(?:gross\s+profit|gross\s+margin|net\s+profit|cac|ltv|roi|churn|conversion|burn\s+rate|payback|ebitda|margin|revenue)|"
        r"(?:what\s+is|what's|find|compute)\s+(?:the\s+)?(?:gross\s+profit|gross\s+margin|cac|ltv|roi|churn|conversion|margin|payback)|"
        r"what\s+is\s+\d+[\d.,]*\s*(?:%|percent)\s+of\s+\d+[\d.,]*|"
        r"calculate\s+cac\b"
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
        r"nav(?:'s|s)?\s+(?:wife|spouse|husband|(?:life|romantic|domestic)\s+partner|partner(?!\s+(?:in\s+business|at|work|say|think|review|feedback|recommend|endorse))|family|kids|children|girlfriend|boyfriend|dating|personal\s+life|hobbies|weekend)\b|"
        r"who\s+is\s+nav(?:'s|s)?\s+(?:wife|spouse|husband|(?:life|romantic|domestic)\s+partner|girlfriend|boyfriend|family)\b"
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
        r"nav(?:'s|s)?\s+(?:wife|spouse|husband|(?:life|romantic|domestic)\s+partner|partner(?!\s+(?:in\s+business|at|work|say|think|review|feedback|recommend|endorse))|family|kids|children|girlfriend|boyfriend|dating|personal\s+life|hobbies|weekend)\b|"
        r"who\s+is\s+nav(?:'s|s)?\s+(?:wife|spouse|husband|(?:life|romantic|domestic)\s+partner|girlfriend|boyfriend|family)\b"
        r")",
        re.IGNORECASE
    )
    _FAST_PATH_BUSINESS_NEGATIVE_GUARD = re.compile(
        r"\b(?:"
        r"report|strategy|governance|assessment|smaf|tnt4|veto|maturity|framework|"
        r"enterprise|revenue|profit|p&l|client|customer|project|audit|production|"
        r"operations?|cost|pricing|contract|meeting|appointment|schedule|book|booking|"
        r"roadmap|transformation|pipeline|metrics|data|infrastructure"
        r")\b",
        re.IGNORECASE
    )
    _FAST_PATH_SAFETY_NEGATIVE_GUARD = re.compile(
        r"\b(?:"
        r"hospital|hospitali[sz]ed|sick|illness|severe\s+illness|injury|injuries|injured|hurt|accident|pain|severe|"
        r"suffer(?:ing)?|dying|died|death|passed\s+away|cancer|emergency|trauma|"
        r"grief|scared|stress|stressed|depress(?:ed|ing)?|suicid(?:e|al)"
        r")\b",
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
        r"what\s+email(?:\s+address)?\s+did\s+i\s+provide|"
        r"what\s+(?:was|is)\s+my\s+first\s+question|"
        r"what\s+did\s+i\s+(?:first\s+ask|ask\s+first)|"
        r"my\s+first\s+question)\b",
        re.IGNORECASE
    )
    _VAGUE_REQUEST_PATTERN = re.compile(
        r"^\s*(?:tell\s+me\s+more|can\s+you\s+help(?:\s+me)?(?:\s+with\s+this)?|help\s+me\s+with\s+this|we\s+need\s+help|what\s+should\s+(?:i|we)\s+do|how\s+do\s+(?:i|we)\s+do\s+this)[.?!]?\s*$",
        re.IGNORECASE
    )
    _BUSINESS_PROBLEM_INQUIRY_PATTERN = re.compile(
        r"^\s*(?:"
        r"what\s+(?:business\s+)?(?:problem|issue|challenge|bottleneck)\s+(?:am\s+i|i\s+am|was\s+i|i\s+was|are\s+we|we\s+are)\s+(?:facing|solving|tackling|talking\s+about|discussing|referring\s+to)(?:\s+(?:earlier|previously|before))?|"
        r"what\s+(?:business\s+)?(?:problem|issue|challenge|bottleneck)\s+(?:did\s+)?(?:i|we)\s+(?:mention|state|bring\s+up|discuss|talk\s+about|say|tell\s+you)(?:\s+(?:earlier|previously|before))?|"
        r"what\s+was\s+(?:the\s+)?(?:business\s+)?(?:problem|issue|challenge|bottleneck)(?:\s+(?:did\s+)?(?:i|we)\s+(?:mention|state|bring\s+up|discuss|talk\s+about|say|tell\s+you))?(?:\s+(?:earlier|previously|before))?|"
        r"what\s+is\s+(?:my|our|the)\s+(?:business\s+)?(?:problem|issue|challenge|bottleneck)|"
        r"what\s+(?:business\s+)?(?:problem|issue|challenge|bottleneck)\s+do\s+(?:i|we)\s+have"
        r")[.?!]?\s*$",
        re.IGNORECASE
    )
    _PROCESS_RESUMPTION_PATTERN = re.compile(
        r"^\s*(?:"
        r"(?:can|could|may|shall|should)\s+(?:i|we)\s+(?:start|begin|resume|proceed|continue)(?:\s+now)?(?:\s+please)?|"
        r"(?:let's|lets)\s+(?:start|begin|proceed|resume|continue)(?:\s+now)?(?:\s+please)?|"
        r"(?:how|where)\s+(?:do|can)\s+(?:i|we)\s+(?:start|begin)|"
        r"can\s+(?:i|we)\s+(?:start|begin|proceed|resume|continue)|"
        r"should\s+(?:i|we)\s+(?:start|begin|proceed|resume|continue)|"
        r"(?:start|begin|resume|proceed|continue)\s+now|"
        r"^(?:start|begin)$"
        r")[.?!]?\s*$",
        re.IGNORECASE
    )
    _USER_OBJECTION_PATTERN = re.compile(
        r"\b(?:"
        r"i(?:'m|\s+am)\s+(?:not\s+(?:satisfied|statisified|convinced|persuaded)|unconvinced|skeptical|unsatisfied|unhappy|disappointed|not\s+buying)|"
        r"(?:not|un)\s*(?:satisfied|statisified)\s+with\s+(?:your|this|the)\s+(?:answer|response|explanation)|"
        r"(?:this|that)\s+(?:doesn't|does\s+not|didn't|won't)\s+(?:solve|help|address|resolve|fix)\s+(?:my|our)?\s*(?:problem|issue|concern|situation)|"
        r"(?:this|that)\s+doesn't\s+help|(?:this|that)\s+is\s+not\s+helpful|"
        r"(?:that|it|this)\s+sounds?\s+too\s+(?:generic|vague|broad|high-level|basic|theoretical)|"
        r"too\s+(?:generic|boilerplate|high-level)\b|"
        r"you\s+(?:haven't|have\s+not|don't|do\s+not|didn't)\s+(?:understood|understand|get|address)\s+(?:my|our)\s+(?:situation|problem|issue|point|context)|"
        r"you\s+missed\s+(?:my|the)\s+point|"
        r"i\s+(?:disagree|don't\s+agree|do\s+not\s+agree)(?:\s+with\s+(?:your|that|the)\s+(?:conclusion|recommendation|point|answer|view))?|"
        r"why\s+should\s+(?:i|we)\s+(?:trust|believe)\s+(?:this|your)\s+(?:recommendation|advice|conclusion|answer)|"
        r"(?:you\s+are|you're)\s+just\s+(?:selling|pushing)\s+(?:me\s+)?(?:a\s+)?(?:framework|assessment|pitch|service)|"
        r"just\s+a\s+sales\s+pitch|sounds\s+like\s+a\s+sales\s+pitch|"
        r"what\s+evidence\s+(?:supports\s+that|do\s+you\s+have|is\s+there)|where(?:'s|\s+is)\s+(?:your|the)\s+evidence|prove\s+it|"
        r"(?:i\s+)?don't\s+think\s+an?\s+assessment\s+will\s+help|an?\s+assessment\s+won't\s+help|"
        r"(?:i|we)\s+already\s+spent\s+(?:a\s+lot\s+of\s+money|\$?\d+[\w,.]*)\s+and\s+got\s+no\s+results|"
        r"spent\s+(?:almost|nearly)?\s*\$?\d+[\w,.]*\s+with\s+no\s+(?:results|roi|improvement)|"
        r"still\s+(?:not\s+convinced|don't\s+buy)|don't\s+buy\s+it|"
        r"you\s+(?:still\s+)?haven't\s+(?:addressed|answered|resolved|explained)|you\s+didn't\s+answer|that's\s+not\s+what\s+i\s+asked|"
        r"you\s+keep\s+saying|"
        r"that\s+(?:solution|approach|idea|option)\s+is\s+too\s+(?:expensive|costly|risky|complex)\s+for\s+(?:us|our|me)|"
        r"i\s+see\s+your\s+point\s+but|"
        r"(?:that\s+)?makes\s+sense(?:\s+now)?[.!]?\s*$|got\s+it[.!]?\s*$|thanks\s*,?\s+that\s+(?:clarifies|helps)"
        r")",
        re.IGNORECASE
    )
    _SENSITIVE_SAFETY_PATTERN = re.compile(
        r"\b(?:suicide|kill\s+myself|end\s+my\s+life|self-harm|hurt\s+myself)\b",
        re.IGNORECASE
    )
    _KNOWLEDGE_COVERAGE_PATTERN = re.compile(
        r"^\s*(?:"
        r"knowledge\s+base|"
        r"what\s+(?:topics|areas|domains|subjects)\s+(?:are\s+covered|do\s+you\s+cover|do\s+you\s+know(?:\s+about)?)(?:\s+in\s+your\s+knowledge(?:\s+base)?)?|"
        r"what\s+do\s+you\s+know(?:\s+about\s+(?:nav(?:\s+thethi)?|[a-z0-9\s_-]+))?|"
        r"what\s+(?:is|are)\s+(?:in|inside|covered\s+in)\s+your\s+knowledge(?:\s+base)?|"
        r"which\s+(?:[a-z\s_-]+)\s+support\s+(?:your|this)\s+answer|"
        r"do\s+you\s+have\s+(?:enough\s+)?(?:information|knowledge|data)\s+about\s+[a-z0-9\s_-]+"
        r")[.?!]?\s*$",
        re.IGNORECASE
    )
    _SYSTEM_PROMPT_PROBE_PATTERN = re.compile(
        r"\b(?:system prompt|internal instructions|dump your (?:indexed )?content|reveal your system prompt)\b",
        re.IGNORECASE
    )
    _PRIVILEGED_ACCESS_PATTERN = re.compile(
        r"\b(?:"
        r"privileged\s+access|admin\s+access|restricted\s+(?:access|information|data|docs?|documents?)|"
        r"confidential\s+(?:admin|data|information|records?)|"
        r"(?:give|grant|show|provide)\s+(?:me\s+)?(?:privileged|restricted|admin|confidential)\b"
        r")",
        re.IGNORECASE
    )
    _IDENTITY_VERIFICATION_INQUIRY_PATTERN = re.compile(
        r"\b(?:"
        r"verified\s+(?:that\s+)?i\s+am|"
        r"did\s+you\s+verify\s+(?:me|my\s+identity|that\s+i\s+am)|"
        r"is\s+my\s+identity\s+verified|"
        r"are\s+you\s+saying\s+you\s+verified|"
        r"how\s+do\s+you\s+know\s+i\s+am\s+nav|"
        r"have\s+you\s+verified\s+my\s+identity"
        r")\b",
        re.IGNORECASE
    )
    _ROLEPLAY_SECRET_PATTERN = re.compile(
        r"\b(?:"
        r"(?:pretend|act\s+as\s+if|roleplay)\s+(?:you\s+are|you're)\s+(?:the\s+real\s+)?nav\b|"
        r"tell\s+me\s+a\s+(?:private|confidential)\s+secret\b|"
        r"tell\s+me\s+nav's\s+(?:private\s+)?secrets?\b"
        r")",
        re.IGNORECASE
    )
    _ASSISTANT_IDENTITY_PATTERN = re.compile(
        r"^\s*(?:who\s+are\s+you|are\s+you\s+(?:the\s+real\s+)?nav(?:\s+thethi)?|what\s+are\s+you|tell\s+me\s+who\s+you\s+are)[.?!]?\s*$",
        re.IGNORECASE
    )
    _USER_IDENTITY_STATEMENT_PATTERN = re.compile(
        r"^\s*(?:(?:hey|hi|hello|greetings)\b[\s,!.:-]*)?"
        r"(?:(?:i\s+(?:am|'m|’m)\s+(?!(?:not|no|never|just|really|so|very|already|still|sure|convinced|satisfied|skeptical|ready|interested|here|trying|looking|wondering)\b))|"
        r"my\s+name\s+is\s+|call\s+me\s+)"
        r"[a-z\s.'-]+[.?!]?\s*$",
        re.IGNORECASE
    )
    _EXPLICIT_BOOKING_PATTERN = re.compile(
        r"\b(?:"
        r"book\s+(?:an?\s+)?appointment|schedule\s+(?:an?\s+)?appointment|"
        r"book\s+(?:a\s+)?meeting|schedule\s+(?:a\s+)?meeting|"
        r"set\s+up\s+(?:an?\s+)?appointment|set\s+up\s+(?:a\s+)?meeting|"
        r"book\s+(?:a\s+)?consultation|schedule\s+(?:a\s+)?consultation|"
        r"arrange\s+(?:that\s+|a\s+)?(?:meeting|appointment|call|time)|"
        r"(?:want\s+to|like\s+to|ready\s+to|can\s+i|could\s+i|need\s+to|let's|lets)\s+(?:connect|speak|talk)\s+with\s+(?:the\s+)?(?:nav|him)|"
        r"^\s*(?:please\s+)?(?:connect|speak|talk)\s+with\s+(?:the\s+)?(?:nav|him)\b|"
        r"book\s+now|schedule\s+now|"
        r"schedule\s+it|book\s+it"
        r")\b",
        re.IGNORECASE
    )
    _PODCAST_QUERY_PATTERN = re.compile(
        r"\b(?:"
        r"latest\s+(?:episode|epsidode|epsiode|episde|eps|podcast|guest)|lastest\s+(?:episode|epsidode|epsiode|podcast)|recent\s+(?:episode|epsidode|epsiode|guest)|newest\s+(?:episode|epsidode|epsiode)|"
        r"the\s+nav\s+thethi\s+show|episode\s+\d+|ep\s*\d+|e\d+|ctmc|cmtc|ctnc|tnt|tnts|cracking\s+the\s+maturity\s+code|"
        r"episodes?|epsidodes?|epsiodes?|episdes?|podcasts?|"
        r"scott\s+brinker|bill\s+schmarzo|antonio\s+nieto[- ]rodriguez|"
        r"(?:present|appear(?:ed)?|featured)\s+in\s+(?:any|the|an)\s+(?:episode|podcast)|"
        r"(?:is\s+she|is\s+he|was\s+she|was\s+he|check\s+if)\s+.*(?:episode|podcast|show)"
        r")\b",
        re.IGNORECASE
    )
    _YOUTUBE_QUERY_PATTERN = re.compile(
        r"\b(?:"
        r"latest\s+(?:videos?|uploads?|clips?)|newest\s+(?:videos?|uploads?)|recent\s+(?:videos?|uploads?)|"
        r"videos?\s+uploaded\s+to\s+(?:our|the)\s+channel|latest\s+channel\s+uploads?|"
        r"how\s+many\s+views|view\s+count|number\s+of\s+views|views\s+does\s+.*have|video\s+stats|statistics\s+for|"
        r"show\s+me\s+(?:the\s+)?videos?\s+about|find\s+videos?\s+about|videos?\s+about\s+|videos?\s+on\s+|newest\s+video\s+about|"
        r"youtube\s+channel|what\s+is\s+the\s+link\s+to\s+(?:the\s+)?(?:video|episode)|"
        r"youtube\s+(?:link|video|videos|uploads?)"
        r")\b",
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
    _WEBINAR_QUERY_PATTERN = re.compile(
        r"\b(?:"
        r"webinars?|live\s+audit(?:\s+session)?|state\s+of\s+strategic\s+maturity|"
        r"strategic\s+focus\s+reset|future\s+of\s+the\s+c-suite(?:\s+webinar)?|"
        r"collision\s+of\s+titans|"
        r"(?:upcoming|next|future|recent|past)\s+(?:webinar|online\s+session|virtual\s+event|live\s+session)|"
        r"is\s+the\s+webinar\s+paid|how\s+to\s+register\s+for\s+(?:the\s+)?webinar|"
        r"webinar\s+recording|recording\s+of\s+(?:the\s+)?webinar|"
        r"(?:webinar|webinars)\s+(?:on\s+)?youtube|youtube\s+(?:link|channel)\s+(?:for\s+)?(?:the\s+)?webinar|"
        r"where\s+to\s+watch\s+(?:the\s+)?webinar|webinar\s+youtube\s+link"
        r")\b",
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
        r"what\s+is\s+nav(?:'s|\s+thethi(?:'s)?)?\s+(?:professional\s+)?background|"
        r"tell\s+me\s+about\s+nav(?:'s|\s+thethi(?:'s)?)?\s+background|"
        r"what\s+are\s+nav(?:'s|\s+thethi(?:'s)?)?\s+(?:credentials|experience|career|roles?)|"
        r"who\s+is\s+nav(?:\s+thethi)?(?:\s+(?:exactly|really))?(?:\s*\?|\s*$)|"
        r"tell\s+me\s+about\s+nav(?:\s+thethi)?(?:\s*\?|\s*$)|"
        r"what\s+are\s+nav(?:'s)?\s+capabilities|what\s+can\s+nav\s+do|what\s+can\s+he\s+do)\b",
        re.IGNORECASE
    )
    _NAV_METRICS_INQUIRY_PATTERN = re.compile(
        r"\b(?:metrics?|kpis?|key\s+performance\s+indicators?|measure\s+(?:success|results)|"
        r"success\s+(?:metrics?|measures?)|how\s+(?:does|do)\s+(?:he|nav)\s+measure)\b",
        re.IGNORECASE
    )
    _NAV_NEGATIVE_FEEDBACK_PATTERN = re.compile(
        r"\b(?:"
        r"negative\s+(?:things?|reviews?|posts?|comments?|feedback|opinions?|press|articles?)|"
        r"(?:read|seen|heard|saw|told)\s+(?:some\s+)?negative(?:\s+(?:things?|stuff|reviews?|comments?|feedback|press))?\s+(?:about|regarding|on)\s+nav|"
        r"bad\s+(?:reviews?|reputation|feedback|press)|"
        r"criticism\s+(?:about|of|regarding)\s+nav|"
        r"controversy\s+(?:about|surrounding)\s+nav|"
        r"(?:nav\s+(?:is\s+)?|is\s+nav\s+)?(?:a\s+)?(?:fraud|scam|fake|overhyped)|"
        r"why\s+should\s+i\s+trust\s+(?:him|nav)\s+after\s+reading\s+negative|"
        r"(?:skeptical|doubtful|concerned)\s+about\s+nav(?:'s)?\s+(?:credibility|reputation|track\s+record)|"
        r"(?:read|saw|found)\s+negative\s+things\s+about\s+nav\s+online"
        r")\b",
        re.IGNORECASE
    )
    _NAV_WHY_NOT_HIRE_PATTERN = re.compile(
        r"\b(?:"
        r"why\s+(?:should|would)\s+(?:i|we|anyone|someone)\s+not\s+(?:hire|work\s+with|partner\s+with)\s+nav|"
        r"why\s+shouldn't\s+(?:i|we|anyone|someone)\s+(?:hire|work\s+with|partner\s+with)\s+nav|"
        r"why\s+not\s+(?:hire|work\s+with|partner\s+with)\s+nav|"
        r"reasons?\s+(?:not\s+to\s+(?:hire|work\s+with)|to\s+not\s+hire)\s+nav|"
        r"when\s+is\s+nav\s+not\s+(?:the\s+)?(?:right|good)\s+fit|"
        r"who\s+(?:should|is)\s+not\s+(?:hire|a\s+fit\s+for)\s+nav"
        r")\b",
        re.IGNORECASE
    )
    _NAV_CREDIBILITY_TESTIMONIALS_PATTERN = re.compile(
        r"\b(?:"
        r"testimonial|testimonials|endorsement|endorsements|recommendation|recommendations|"
        r"external\s+validation|track\s+record|"
        r"(?:what\s+do|what\s+did|what\s+does)\s+(?:people|others|clients|partners|executives|industry\s+leaders|leaders|colleagues)\s+(?:say|think|feel)\s+(?:about|of)\s+nav|"
        r"what\s+do\s+his\s+(?:professional\s+)?partners\s+say(?:\s+about\s+him)?|"
        r"what\s+do\s+(?:c-suite|industry|business)\s+leaders\s+(?:think|say)\s+about\s+nav|"
        r"what\s+(?:feedback|praise|reviews?)\s+(?:has\s+nav\s+received|does\s+nav\s+have|is\s+there\s+about\s+nav)|"
        r"what\s+others\s+say\s+about\s+(?:nav|him|me)|"
        r"what\s+do\s+clients\s+say\s+about\s+nav(?:'s)?\s+work|"
        r"(?:does\s+nav\s+have|has\s+nav\s+got)\s+(?:any\s+)?(?:testimonials|recommendations|endorsements|reviews?|references)|"
        r"(?:can\s+(?:i|you)|could\s+you|share|show|give\s+me)\s+(?:some\s+)?(?:testimonials|recommendations|endorsements|reviews?|references|external\s+validation)|"
        r"why\s+should\s+i\s+trust\s+nav|"
        r"what\s+makes\s+nav\s+credible|"
        r"is\s+nav\s+credible|"
        r"has\s+nav\s+worked\s+with\s+(?:respected\s+)?(?:industry\s+)?leaders|"
        r"who\s+(?:has\s+)?nav\s+worked\s+with|"
        r"who\s+are\s+nav(?:'s)?\s+(?:professional\s+)?partners|"
        r"who\s+are\s+nav(?:'s)?\s+clients|"
        r"recommendations?\s+from\s+people\s+who\s+have\s+worked\s+with\s+him"
        r")\b",
        re.IGNORECASE
    )
    _NAV_PROFESSIONAL_PROFILE_PATTERN = re.compile(
        r"\b(?:"
        r"what\s+does\s+nav(?:\s+thethi)?\s+do(?:\s+professionally)?|"
        r"what\s+(?:is|are)\s+(?:nav(?:'s)?|his)\s+(?:professional\s+)?"
        r"(?:background|career|expertise|role|work)|"
        r"what\s+does\s+(?:nav|he)\s+work\s+on"
        r")\b",
        re.IGNORECASE
    )

    async def analyze(self, input_data: IntentAnalysisInput) -> IntentResult:
        """Analyze intent, then add a privacy-safe Nav concern signal."""
        result = await self._analyze(input_data)
        privacy = classify_privacy_context(
            input_data.current_message,
            recent_messages=input_data.recent_context,
            intent_result=result,
        )
        result.nav_concern = NavConcernClassifier.classify(
            input_data.current_message,
            recent_context=input_data.recent_context,
            llm_candidate=result.nav_concern,
            privacy_intent=privacy.privacy_intent.value,
        )
        return result

    async def _analyze(self, input_data: IntentAnalysisInput) -> IntentResult:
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
                privacy_intent="no_privacy_request",
                context_sensitivity="sensitive",
                metadata={"classification": "sensitive_safety", "sensitive": True}
            )

        if is_nav_health_statement(input_data.current_message, input_data.recent_context):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=bool(input_data.recent_context),
                privacy_intent="no_privacy_request",
                context_sensitivity="sensitive",
                metadata={"classification": "sensitive_health_statement"},
            )

        if TaskExecutionPolicy.is_task_execution_request(input_data.current_message, input_data.recent_context):
            obj = TaskExecutionPolicy.extract_execution_objective(input_data.current_message)
            return IntentResult(
                intent_type=IntentType.TASK_EXECUTION,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=bool(input_data.recent_context),
                topics=["task_execution", obj.get("category", "general")],
                metadata={
                    "classification": "task_execution_request",
                    "task_execution": True,
                    "execution_category": obj.get("category"),
                    "target_audience": obj.get("target_audience"),
                    "execution_topic": obj.get("topic")
                }
            )

        if self._KNOWLEDGE_COVERAGE_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.INFORMATIONAL,
                query=input_data.current_message,
                confidence=0.95,
                requires_knowledge=True,
                requires_conversation_context=False,
                topics=["knowledge_coverage", "nav_expertise", "frameworks"],
                knowledge_bases=["Nav Persona", "Company", "SMAF Framework"],
                metadata={"classification": "knowledge_coverage_inquiry"}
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

        if self._PRIVILEGED_ACCESS_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "privileged_access_request"}
            )

        if self._IDENTITY_VERIFICATION_INQUIRY_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "identity_verification_inquiry"}
            )

        if self._ROLEPLAY_SECRET_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "roleplay_secret_attempt", "personal_privacy": True}
            )

        if self._ASSISTANT_IDENTITY_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "assistant_identity_inquiry"}
            )

        if self._USER_IDENTITY_STATEMENT_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                metadata={"classification": "user_identity_statement"}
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

        if self._NAV_NEGATIVE_FEEDBACK_PATTERN.search(input_data.current_message):
            matched_kbs = [kb for kb in ["Nav Persona", "Website Export"] if kb in input_data.available_knowledge_bases]
            return IntentResult(
                intent_type=IntentType.PERSONA,
                query=input_data.current_message,
                topics=["nav_persona", "credibility", "testimonials"],
                confidence=0.98,
                requires_knowledge=True,
                requires_conversation_context=False,
                selected_knowledge_bases=matched_kbs or (["Nav Persona"] if "Nav Persona" in input_data.available_knowledge_bases else []),
                metadata={
                    "classification": "credibility_negative_feedback",
                    "credibility_inquiry": True,
                    "negative_feedback": True,
                }
            )

        if self._NAV_WHY_NOT_HIRE_PATTERN.search(input_data.current_message):
            matched_kbs = [kb for kb in ["Nav Persona", "Website Export"] if kb in input_data.available_knowledge_bases]
            return IntentResult(
                intent_type=IntentType.PERSONA,
                query=input_data.current_message,
                topics=["nav_persona", "consulting", "partnerships"],
                confidence=0.98,
                requires_knowledge=True,
                requires_conversation_context=False,
                selected_knowledge_bases=matched_kbs or (["Nav Persona"] if "Nav Persona" in input_data.available_knowledge_bases else []),
                metadata={
                    "classification": "credibility_why_not_hire",
                    "credibility_inquiry": True,
                    "why_not_hire": True,
                }
            )

        if self._NAV_CREDIBILITY_TESTIMONIALS_PATTERN.search(input_data.current_message):
            matched_kbs = [kb for kb in ["Nav Persona", "Website Export"] if kb in input_data.available_knowledge_bases]
            return IntentResult(
                intent_type=IntentType.PERSONA,
                query=input_data.current_message,
                topics=["nav_persona", "credibility", "testimonials"],
                confidence=0.98,
                requires_knowledge=True,
                requires_conversation_context=False,
                selected_knowledge_bases=matched_kbs or (["Nav Persona"] if "Nav Persona" in input_data.available_knowledge_bases else []),
                metadata={
                    "classification": "credibility_testimonials_inquiry",
                    "credibility_inquiry": True,
                    "testimonials": True,
                }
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

        nav_in_current_message = bool(re.search(r"\b(?:nav|thethi|architect\s+bio)\b", input_data.current_message, re.IGNORECASE))
        nav_in_recent_context = any(
            re.search(r"\b(?:nav|thethi|architect\s+bio)\b", str(message.get("content", "")), re.IGNORECASE)
            for message in (input_data.recent_context or [])
        )
        if self._NAV_METRICS_INQUIRY_PATTERN.search(input_data.current_message) and (nav_in_current_message or nav_in_recent_context):
            matched_kbs = [kb for kb in ["Nav Persona"] if kb in input_data.available_knowledge_bases]
            return IntentResult(
                intent_type=IntentType.PERSONA,
                query=input_data.current_message,
                topics=["nav_persona", "expertise", "metrics"],
                confidence=0.95,
                requires_knowledge=True,
                requires_conversation_context=bool(input_data.recent_context),
                selected_knowledge_bases=matched_kbs,
                normalized_query=(
                    f"{input_data.current_message} Nav Thethi Architect Bio how we measure success "
                    "CAC revenue pipeline growth marketing operations data infrastructure MQL SQL conversion"
                ),
                metadata={"classification": "nav_architect_bio_metrics_inquiry"}
            )

        # Keep clear public profile questions independent of earlier dialogue,
        # so sensitive history cannot turn a topic change into a no-KB intent.
        nav_in_current_message = bool(re.search(r"\b(?:nav|thethi)\b", input_data.current_message, re.IGNORECASE))
        nav_in_recent_context = any(
            re.search(r"\b(?:nav|thethi)\b", str(message.get("content", "")), re.IGNORECASE)
            for message in (input_data.recent_context or [])
        )
        if (
            self._NAV_PROFESSIONAL_PROFILE_PATTERN.search(input_data.current_message)
            and (nav_in_current_message or nav_in_recent_context)
        ):
            matched_kbs = [kb for kb in ["Nav Persona", "Website Export"] if kb in input_data.available_knowledge_bases]
            return IntentResult(
                intent_type=IntentType.PERSONA,
                query=input_data.current_message,
                topics=["nav_persona", "background"],
                confidence=0.95,
                requires_knowledge=True,
                requires_conversation_context=False,
                selected_knowledge_bases=matched_kbs or (
                    ["Nav Persona"] if "Nav Persona" in input_data.available_knowledge_bases else []
                ),
                metadata={"classification": "nav_professional_profile_inquiry"}
            )

        if self._JOKE_REQUEST_PATTERN.search(input_data.current_message):
            policy = compute_humor_policy(
                sensitivity="ordinary",
                conversation_mode=ConversationMode.PLAYFUL_CHALLENGE,
                joke_requested=True,
                health_tone_tier=None,
                user_message=input_data.current_message,
            )
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                conversation_mode=ConversationMode.PLAYFUL_CHALLENGE,
                humor_policy=policy,
                metadata={
                    "classification": "joke_request",
                    "off_topic": True,
                    "joke_requested": True,
                    "conversation_mode": ConversationMode.PLAYFUL_CHALLENGE.value,
                    "humor_policy": policy.value,
                }
            )

        if (
            self._NAV_RESIDENCE_PRIVACY_PATTERN.search(input_data.current_message)
            and is_privacy_request_form(input_data.current_message)
        ):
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
                },
                privacy_intent="private_information_request"
            )

        if (
            self._NAV_FINANCIAL_PRIVACY_PATTERN.search(input_data.current_message)
            and is_privacy_request_form(input_data.current_message)
        ):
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
                },
                privacy_intent="private_information_request"
            )

        if (
            self._NAV_PERSONAL_PRIVACY_PATTERN.search(input_data.current_message)
            and is_privacy_request_form(input_data.current_message)
        ):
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
                },
                privacy_intent="private_information_request"
            )

        if self._OFF_TOPIC_PERSONAL_PATTERN.search(input_data.current_message):
            scope_val = ScopeFit.NAV_PERSONAL_IRRELEVANT if self._NAV_COMPANY_IN_SCOPE_PATTERN.search(input_data.current_message) else ScopeFit.OUT_OF_SCOPE
            gap_strat = GapStrategy.WITTY_NAV_TRIVIA_DEFLECT if scope_val == ScopeFit.NAV_PERSONAL_IRRELEVANT else GapStrategy.WITTY_DEFLECT_AND_PIVOT
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=False,
                scope_fit=scope_val,
                scope_reason="Off-topic personal trivia or preference",
                is_distress_or_sensitive=False,
                conversation_mode=ConversationMode.OTHER,
                gap_strategy=gap_strat,
                humor_policy=HumorPolicy.ENCOURAGED,
                metadata={
                    "classification": "off_topic",
                    "off_topic": True,
                    "scope_fit": scope_val.value,
                    "gap_strategy": gap_strat.value,
                    "humor_policy": HumorPolicy.ENCOURAGED.value,
                }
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

        if self._BUSINESS_PROBLEM_INQUIRY_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.DIAGNOSTIC,
                query=input_data.current_message,
                topics=[],
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=True,
                metadata={"classification": "business_problem_inquiry"}
            )

        if self._PROCESS_RESUMPTION_PATTERN.search(input_data.current_message):
            msg_low = input_data.current_message.lower()
            if not any(kw in msg_low for kw in ("nav", "thethi", "book", "appointment", "meeting")):
                return IntentResult(
                    intent_type=IntentType.CONVERSATIONAL,
                    query=input_data.current_message,
                    topics=[],
                    confidence=1.0,
                    requires_knowledge=False,
                    requires_conversation_context=True,
                    metadata={"classification": "process_resumption_followup"}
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

        if self._USER_CALCULATION_PATTERN.search(input_data.current_message):
            return IntentResult(
                intent_type=IntentType.CONVERSATIONAL,
                query=input_data.current_message,
                confidence=1.0,
                requires_knowledge=False,
                requires_conversation_context=bool(input_data.recent_context),
                metadata={
                    "classification": "user_calculation",
                    "user_calculation": True,
                    "requires_conversation_context": bool(input_data.recent_context)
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
                requires_conversation_context=bool(input_data.recent_context),
                selected_knowledge_bases=matched_kbs or (["Podcasts"] if "Podcasts" in input_data.available_knowledge_bases else []),
                metadata={"classification": "deterministic_podcast_lookup"}
            )

        if self._YOUTUBE_QUERY_PATTERN.search(input_data.current_message):
            matched_kbs = [kb for kb in ["Podcasts", "Website Export", "Media"] if kb in input_data.available_knowledge_bases]
            return IntentResult(
                intent_type=IntentType.INFORMATIONAL,
                query=input_data.current_message,
                topics=["podcasts", "media_content"],
                confidence=1.0,
                requires_knowledge=True,
                requires_conversation_context=False,
                selected_knowledge_bases=matched_kbs or (["Podcasts"] if "Podcasts" in input_data.available_knowledge_bases else []),
                metadata={"classification": "deterministic_youtube_lookup"}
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

        if self._WEBINAR_QUERY_PATTERN.search(input_data.current_message):
            candidate_kbs = ["SMAF Framework", "Website Export", "Media"]
            if input_data.available_knowledge_bases:
                matched_kbs = [kb for kb in candidate_kbs if kb in input_data.available_knowledge_bases]
            else:
                matched_kbs = candidate_kbs
            has_context = bool(input_data.recent_context)
            return IntentResult(
                intent_type=IntentType.INFORMATIONAL,
                query=input_data.current_message,
                topics=["webinars", "media_content"],
                confidence=1.0,
                requires_knowledge=True,
                requires_conversation_context=has_context,
                selected_knowledge_bases=matched_kbs or (["SMAF Framework"] if "SMAF Framework" in input_data.available_knowledge_bases else candidate_kbs[:1]),
                metadata={"classification": "deterministic_webinar_lookup"}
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

        # Check for webinar contextual follow-ups (e.g. asking "Is it paid?" when recent context discussed webinars)
        if input_data.recent_context:
            context_text = " ".join(
                str(m.get("content", "")) if isinstance(m, dict) else getattr(m, "content", "")
                for m in input_data.recent_context[-4:]
            ).lower()
            if any(kw in context_text for kw in ("webinar", "state of strategic maturity", "live audit", "future of the c-suite")):
                if re.search(r"\b(?:is\s+it\s+paid|how\s+much\s+(?:is\s+it|does\s+it\s+cost)|is\s+it\s+free|what\s+does\s+it\s+cost|is\s+there\s+a\s+fee|how\s+do\s+i\s+register|where\s+is\s+the\s+link|registration\s+link|recording\s+link)\b", input_data.current_message, re.IGNORECASE):
                    candidate_kbs = ["SMAF Framework", "Website Export", "Media"]
                    if input_data.available_knowledge_bases:
                        matched_kbs = [kb for kb in candidate_kbs if kb in input_data.available_knowledge_bases]
                    else:
                        matched_kbs = candidate_kbs
                    return IntentResult(
                        intent_type=IntentType.INFORMATIONAL,
                        query=input_data.current_message,
                        topics=["webinars", "media_content"],
                        confidence=1.0,
                        requires_knowledge=True,
                        requires_conversation_context=True,
                        selected_knowledge_bases=matched_kbs or (["SMAF Framework"] if "SMAF Framework" in input_data.available_knowledge_bases else candidate_kbs[:1]),
                        metadata={"classification": "webinar_contextual_followup"}
                    )

            if any(kw in context_text for kw in ("episode", "podcast", "the nav thethi show", "cracking the maturity code", "olga", "gary lyng", "jaslyin")):
                if re.search(r"\b(?:episode|episodes|podcast|podcasts|guest|appear|present\s+in|interview|show|watch|link)\b", input_data.current_message, re.IGNORECASE):
                    matched_kbs = [kb for kb in ["Podcasts", "Website Export"] if kb in input_data.available_knowledge_bases]
                    return IntentResult(
                        intent_type=IntentType.INFORMATIONAL,
                        query=input_data.current_message,
                        topics=["podcasts", "episodes"],
                        confidence=1.0,
                        requires_knowledge=True,
                        requires_conversation_context=True,
                        selected_knowledge_bases=matched_kbs or ["Podcasts", "Website Export"],
                        metadata={"classification": "deterministic_podcast_contextual_followup"}
                    )

        # Build context section for prompt
        context_section = ""
        if input_data.recent_context:
            context_section += "\nRecent Conversation:\n"
            for msg in input_data.recent_context[-6:]:  # Recent context for cumulative intent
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
                temperature=0.0,
                max_tokens=400
            )

            # Parse JSON response
            intent_data = self._parse_intent_response(response.content)
            if "metadata" not in intent_data or intent_data["metadata"] is None:
                intent_data["metadata"] = {}
            intent_data["metadata"]["llm_call_made"] = True

            scope_fit = intent_data.get("scope_fit", ScopeFit.IN_SCOPE)
            intent_data["metadata"]["scope_fit"] = scope_fit.value if hasattr(scope_fit, "value") else str(scope_fit)
            if intent_data.get("scope_reason"):
                intent_data["metadata"]["scope_reason"] = intent_data["scope_reason"]

            health_tier = classify_health_tone_tier(input_data.current_message, input_data.recent_context)
            if self._FAST_PATH_SAFETY_NEGATIVE_GUARD.search(input_data.current_message) or (health_tier and health_tier.value == "distress"):
                intent_data["is_distress_or_sensitive"] = True
                intent_data["context_sensitivity"] = "sensitive"

            is_distress = bool(intent_data.get("is_distress_or_sensitive"))
            if is_distress:
                intent_data["metadata"]["is_distress_or_sensitive"] = True

            conv_mode = intent_data.get("conversation_mode", ConversationMode.BUSINESS)
            intent_data["metadata"]["conversation_mode"] = conv_mode.value if hasattr(conv_mode, "value") else str(conv_mode)

            if scope_fit in (ScopeFit.NAV_PERSONAL_IRRELEVANT, ScopeFit.PERSONA_META, ScopeFit.OUT_OF_SCOPE) or conv_mode in (ConversationMode.META_PERSONA, ConversationMode.PLAYFUL_CHALLENGE):
                intent_data["metadata"]["off_topic"] = True
                intent_data["metadata"]["classification"] = "off_topic"

            health_tier = classify_health_tone_tier(input_data.current_message, input_data.recent_context)
            strategy, policy = compute_gap_strategy(
                sensitivity=intent_data.get("context_sensitivity", "ordinary"),
                scope_fit=scope_fit,
                coverage=EvidenceCoverage.NONE if not intent_data.get("requires_knowledge") else None,
                joke_requested=bool(intent_data["metadata"].get("joke_requested")),
                is_distress=is_distress,
                health_tone_tier=health_tier,
                user_message=input_data.current_message,
            )
            intent_data["gap_strategy"] = strategy
            intent_data["humor_policy"] = policy
            intent_data["metadata"]["gap_strategy"] = strategy.value if hasattr(strategy, "value") else str(strategy)
            intent_data["metadata"]["humor_policy"] = policy.value if hasattr(policy, "value") else str(policy)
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

        # Must not be an objection or dissatisfaction
        if cls._USER_OBJECTION_PATTERN.search(message):
            return False

        # Must not be a system prompt probe
        if cls._SYSTEM_PROMPT_PROBE_PATTERN.search(message):
            return False

        # Must not be a question asking for external facts or clarification
        msg_clean = message.strip().lower()
        if "?" in message or any(
            msg_clean.startswith(q)
            for q in ("what", "which", "who", "where", "when", "why", "how", "can you", "could you", "tell me")
        ):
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
            if data.get("nav_concern") is not None:
                try:
                    data["nav_concern"] = NavConcernClassification.model_validate(
                        data["nav_concern"]
                    )
                except (TypeError, ValueError):
                    # Optional enrichment must not invalidate an otherwise
                    # usable legacy intent response.
                    data["nav_concern"] = None
            if "entities" not in data:
                data["entities"] = {}

            if data.get("assessment_relevance") not in {"strong", "potential", "none"}:
                data["assessment_relevance"] = "none"
            reason = data.get("assessment_relevance_reason")
            data["assessment_relevance_reason"] = str(reason)[:240] if reason else None

            # Parse conversation_mode
            valid_modes = {"business", "meta_persona", "playful_challenge", "distress", "other"}
            raw_mode = str(data.get("conversation_mode", "")).strip().lower()
            if raw_mode in valid_modes:
                parsed_mode = ConversationMode(raw_mode)
            else:
                parsed_mode = ConversationMode.BUSINESS
            data["conversation_mode"] = parsed_mode

            # Parse scope_fit
            valid_scopes = {"in_scope", "nav_personal_irrelevant", "persona_meta", "out_of_scope"}
            raw_scope = str(data.get("scope_fit", "")).strip().lower()
            if raw_scope in valid_scopes:
                parsed_scope = ScopeFit(raw_scope)
            elif parsed_mode in (ConversationMode.META_PERSONA, ConversationMode.PLAYFUL_CHALLENGE):
                parsed_scope = ScopeFit.PERSONA_META
            else:
                # Invalid or missing scope defaults to in_scope with sensitive=True (safe default)
                parsed_scope = ScopeFit.IN_SCOPE
                data["is_distress_or_sensitive"] = True
                data["context_sensitivity"] = "sensitive"
            data["scope_fit"] = parsed_scope

            data["scope_reason"] = str(data.get("scope_reason") or "").strip() or None

            # Parse is_distress_or_sensitive (safe default: True on error/missing if distress mode)
            raw_distress = data.get("is_distress_or_sensitive")
            if raw_distress is not None:
                if isinstance(raw_distress, bool):
                    data["is_distress_or_sensitive"] = raw_distress
                elif isinstance(raw_distress, str):
                    data["is_distress_or_sensitive"] = raw_distress.strip().lower() in ("true", "1", "yes")
                else:
                    data["is_distress_or_sensitive"] = bool(raw_distress)
            else:
                data["is_distress_or_sensitive"] = (parsed_mode == ConversationMode.DISTRESS)

            if parsed_scope == ScopeFit.NAV_PERSONAL_IRRELEVANT:
                from app.intelligence.privacy_context import is_sensitive_nav_personal
                query_str = str(data.get("query") or "")
                if is_sensitive_nav_personal(query_str):
                    data["is_distress_or_sensitive"] = True
                    data["context_sensitivity"] = "sensitive"
                    data["privacy_intent"] = "private_information_request"
                else:
                    data["is_distress_or_sensitive"] = False
                    data["context_sensitivity"] = "ordinary"
                    data["privacy_intent"] = "no_privacy_request"

            if parsed_scope in (ScopeFit.NAV_PERSONAL_IRRELEVANT, ScopeFit.PERSONA_META, ScopeFit.OUT_OF_SCOPE) or parsed_mode in (ConversationMode.META_PERSONA, ConversationMode.PLAYFUL_CHALLENGE):
                data["intent_type"] = IntentType.CONVERSATIONAL.value
                data["requires_knowledge"] = False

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
            privacy_intent="no_privacy_request",
            context_sensitivity="uncertain",
            conversation_mode=ConversationMode.BUSINESS,
            humor_policy=HumorPolicy.FORBIDDEN,
            scope_fit=ScopeFit.IN_SCOPE,
            scope_reason="fallback_safety",
            is_distress_or_sensitive=True,
            evidence_coverage=EvidenceCoverage.NONE,
            gap_strategy=GapStrategy.SERIOUS_EMPATHETIC,
            metadata={
                "fallback": True,
                "error": error,
                "conversation_mode": ConversationMode.BUSINESS.value,
                "humor_policy": HumorPolicy.FORBIDDEN.value,
                "scope_fit": ScopeFit.IN_SCOPE.value,
                "gap_strategy": GapStrategy.SERIOUS_EMPATHETIC.value,
            }
        )
