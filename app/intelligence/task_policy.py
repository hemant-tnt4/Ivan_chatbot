"""Universal No-Task-Execution Policy detection and redirection logic for Ivan.

Ivan is a conversational AI strategic advisor representing Nav Thethi's expertise
in enterprise AI strategy, digital transformation, and strategic maturity.

Task execution is NOT part of Ivan's role. Ivan must not execute, complete,
or deliver work on behalf of users across any domain (writing deliverables,
coding, executing operations, commissioned analysis, etc.).
"""

import re
from typing import Any, Dict, List, Optional, Tuple


class TaskExecutionPolicy:
    """Detection, redirection, and validation logic for task execution requests."""

    # --------------------------------------------------------------------------
    # 1. EXCLUSIONS: Informational, Explanatory, Strategic, and Capability queries
    #    that mention deliverables or topics but ask ABOUT them rather than delegating.
    # --------------------------------------------------------------------------
    _INFORMATIONAL_LEAD_PATTERNS = (
        # Questions asking "why" (e.g., "Why might my CEO need an AI agent?", "Why should we use RAG?")
        re.compile(
            r"^\s*why\s+(?:might|would|should|does|is|are|do|did|could|can)\b",
            re.IGNORECASE
        ),
        # Questions asking "what makes/is/are" in a conceptual or analytical way
        # e.g., "What makes a business email persuasive?", "What is an AI agent?", "What are the risks..."
        re.compile(
            r"^\s*what\s+(?:makes|is|are|constitutes|defines)\s+(?:an?|the)?\s*[\w\s-]{1,50}?(?:persuasive|effective|important|useful|valuable|different|strategic|reliable|secure)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"^\s*what\s+(?:is|are)\s+(?:the\s+)?(?:architecture|definition|meaning|difference|role|purpose|concept|principles?|risks?|benefits?|trade-offs?|implications?|considerations?|challenges?|best\s+practices?)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"^\s*what\s+(?:should|must|can)\s+(?:a\s+)?(?:ceo|leader|company|board|team|executive|organization|organisation)\s+(?:consider|know|look\s+for|evaluate|ask|focus\s+on)\b",
            re.IGNORECASE
        ),
        # Conceptual explanations (e.g., "Explain the architecture of a RAG system")
        re.compile(
            r"^\s*(?:explain|describe|discuss|clarify)\s+(?:the\s+)?(?:architecture|concept|framework|principles?|methodology|approach|difference|how|what|why|trade-offs?|pros\s+and\s+cons)\b",
            re.IGNORECASE
        ),
        # Advisory questions on how the user or a company can approach a task themselves
        # e.g., "How should a company evaluate an AI strategy?", "How should I structure an email to my CEO?"
        re.compile(
            r"^\s*how\s+(?:should|can|could|do|does)\s+(?:a\s+company|an\s+enterprise|we|one|executives?|leaders?)\s+(?:evaluate|approach|think\s+about|consider|assess|structure|measure|audit|govern)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"^\s*how\s+(?:should|can|could)\s+i\s+(?:structure|frame|approach|think\s+about|organize|outline)\s+(?:an?\s+)?(?:email|proposal|report|presentation|pitch|business\s+case|memo)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"^\s*how\s+do\s+companies\s+(?:build|evaluate|deploy|scale|govern)\b",
            re.IGNORECASE
        ),
        # Inquiries about Ivan or Nav's capabilities/background/expertise
        re.compile(
            r"^\s*(?:can\s+ivan|can\s+nav|what\s+can\s+you|what\s+are\s+your\s+capabilities|do\s+you\s+know\s+about|tell\s+me\s+about\s+nav)\b",
            re.IGNORECASE
        ),
        # Legitimate appointment booking with Nav (existing approved workflow)
        re.compile(
            r"\b(?:book\s+(?:an?\s+)?appointment|schedule\s+(?:an?\s+)?appointment|book\s+(?:a\s+)?meeting|schedule\s+(?:a\s+)?meeting|book\s+(?:a\s+)?consultation|schedule\s+(?:a\s+)?consultation)\s*(?:with\s+nav)?\b",
            re.IGNORECASE
        ),
    )

    # --------------------------------------------------------------------------
    # 2. EXECUTION PATTERNS: Intent to delegate work, task execution, or deliverables
    # --------------------------------------------------------------------------

    # Communication & writing deliverables (emails, memos, messages, letters, speeches)
    _EMAIL_AND_COMMUNICATION_EXECUTION = re.compile(
        r"\b(?:"
        # "Write an email...", "Draft an email...", "Compose an email..."
        r"(?:write|draft|compose|craft|pen|put\s+together|whip\s+up|knock\s+out|spin\s+up|crank\s+out)\s+(?:an?\s+)?(?:email|e-mail|mail|memo|message|letter|slack\s+message|outreach|speech|pitch)\b|"
        # "Write an email for/to my CEO..."
        r"write\s+(?:an?\s+email\s+)?(?:to|for)\s+(?:my\s+)?(?:ceo|boss|manager|team|board|director|executive|leadership|client|customer|vendor)\b|"
        # "Email my CEO explaining..."
        r"email\s+(?:my\s+)?(?:ceo|boss|manager|team|board|client)\s+(?:explaining|about|telling)\b|"
        # "Help me write an email..."
        r"help\s+me\s+(?:to\s+)?(?:write|draft|compose|craft)\s+(?:an?\s+)?(?:email|message|letter|memo)\b|"
        # "Can/Could you write an email..."
        r"(?:can|could|would)\s+you\s+(?:please\s+)?(?:write|draft|compose|craft)\s+(?:me\s+)?(?:an?\s+)?(?:email|memo|message|letter)\b|"
        # "I need/want you to write an email..."
        r"i\s+(?:need|want)\s+you\s+to\s+(?:write|draft|compose|craft)\s+(?:an?\s+)?(?:email|message|letter|memo)\b"
        r")",
        re.IGNORECASE
    )

    # Rewriting, editing, proofreading, summarizing as commissioned work
    _REWRITE_AND_EDIT_EXECUTION = re.compile(
        r"\b(?:"
        r"(?:rewrite|edit|proofread|polish|fix|revise|rephrase)\s+(?:this|my|the\s+following|the\s+attached)\s+(?:email|draft|report|proposal|letter|message|text|document|copy|paragraph)\b|"
        r"rewrite\s+(?:it|this)\s+(?:for\s+me|to\s+sound|to\s+be)\b|"
        r"summarize\s+(?:this|my|the\s+attached|the\s+following)\s+(?:document|report|pdf|file|memo|article|paper)\s+(?:into|for|as)\s+(?:an?\s+)?(?:executive\s+memo|report|email|deliverable|draft)\b"
        r")",
        re.IGNORECASE
    )

    # Documents, proposals, presentations, strategy decks, reports, business plans
    _DOCUMENT_AND_REPORT_EXECUTION = re.compile(
        r"\b(?:"
        r"(?:create|write|draft|generate|produce|build|put\s+together|whip\s+up|knock\s+out|spin\s+up)\s+(?:an?\s+)?(?:ai\s+implementation\s+)?(?:proposal|report|presentation|pitch\s+deck|slide\s+deck|slides?|business\s+plan|strategy\s+document|whitepaper|roadmap\s+document|executive\s+summary(?:\s+report)?)\b|"
        r"(?:create|write|draft|generate)\s+(?:a\s+)?(?:deliverable|artifact|document)\s+(?:for|on)\b|"
        r"(?:can|could|would)\s+you\s+(?:please\s+)?(?:create|write|draft|generate)\s+(?:an?\s+)?(?:proposal|report|presentation|plan|document)\b|"
        r"i\s+(?:need|want)\s+you\s+to\s+(?:create|write|draft|generate)\s+(?:an?\s+)?(?:proposal|report|presentation|plan|document)\b"
        r")",
        re.IGNORECASE
    )

    # Code generation, debugging, application building, engineering tasks
    _CODE_AND_TECHNICAL_EXECUTION = re.compile(
        r"\b(?:"
        r"(?:build|create|code|program|develop|implement)\s+(?:an?\s+)?(?:rag\s+app(?:lication)?|chatbot|application|app|script|microservice|tool|software|pipeline)\b|"
        r"(?:write|generate|produce|give\s+me)\s+(?:the\s+)?(?:python|javascript|typescript|sql|bash|c\+\+|java)?\s*code\b|"
        r"(?:write|create|implement|code)\s+(?:a\s+)?(?:python\s+|javascript\s+)?(?:function|script|algorithm|class|endpoint)\s+(?:to|that|for)\b|"
        r"debug\s+(?:this|my)?\s*(?:python\s+)?(?:function|code|script|program|app|error)\b|"
        r"fix\s+(?:this|my)?\s*(?:code|bug|function|script|error\s+in\s+my\s+code)\b|"
        r"(?:can|could|would)\s+you\s+(?:please\s+)?(?:build|code|program|debug|fix)\s+(?:this|an?|my)\b|"
        r"i\s+(?:need|want)\s+you\s+to\s+(?:build|code|program|debug|fix)\b"
        r")",
        re.IGNORECASE
    )

    # Datasets, spreadsheets, data analysis commissioned deliverables
    _DATASET_AND_FILE_EXECUTION = re.compile(
        r"\b(?:"
        r"(?:analyze|analyse)\s+(?:this|the)\s+(?:dataset|data|csv|spreadsheet|file)\s+and\s+(?:produce|generate|output|create|return)\s+(?:a\s+)?(?:report|summary|presentation|document)\b|"
        r"(?:create|generate|build|make)\s+(?:a\s+)?(?:spreadsheet|excel(?:\s+sheet)?|csv(?:\s+file)?|dataset)\b"
        r")",
        re.IGNORECASE
    )

    # External actions, operations, workflow execution
    _EXTERNAL_ACTION_EXECUTION = re.compile(
        r"\b(?:"
        r"(?:send|dispatch)\s+(?:this|the|an?)\s+(?:email|message|memo|notification)\s+to\b|"
        r"(?:run|execute)\s+(?:this|the)?\s*(?:bash\s+command|shell\s+command|terminal\s+command|sql\s+query|script\s+on\s+my\s+server|command)\b|"
        r"(?:deploy|configure)\s+(?:this|the|my)?\s*(?:container|server|database|aws|kubernetes|cluster)\b|"
        r"(?:submit|fill\s+out)\s+(?:this|the)?\s*(?:form|application|survey)\s+for\s+me\b|"
        r"book\s+(?:a|an|the)\s+(?:flight|hotel|ticket|cab|uber|ride|table|room|reservation)\b"
        r")",
        re.IGNORECASE
    )

    # Commissioned research returning a finished deliverable
    _COMMISSIONED_RESEARCH_EXECUTION = re.compile(
        r"\b(?:"
        r"(?:research|investigate)\s+.*?\s+and\s+(?:write|produce|generate|deliver|return)\s+(?:an?\s+)?(?:[\w\s-]{0,30}?\s+)?(?:report|whitepaper|dossier|document|deck)\b|"
        r"conduct\s+(?:a\s+)?(?:market\s+research|competitive\s+analysis)\s+and\s+(?:produce|write|give\s+me)\s+(?:a\s+)?(?:report|document|deliverable)\b"
        r")",
        re.IGNORECASE
    )

    # Generic delegation, unfamiliar slang, and non-business task execution
    _GENERIC_AND_SLANG_EXECUTION = re.compile(
        r"\b(?:"
        r"complete\s+this\s+task\s+for\s+me\b|"
        r"do\s+this\s+work\s+for\s+me\b|"
        r"be\s+a\s+dear\s+and\s+(?:spin\s+up|write|draft|knock\s+out|whip\s+up|create)\b|"
        r"knock\s+out\s+(?:a\s+)?(?:python\s+)?(?:script|function|code|email|memo|report)\b|"
        r"whip\s+up\s+(?:a\s+)?(?:deck|slide\s+deck|memo|email|proposal|script|report)\b|"
        r"crank\s+out\s+(?:a\s+)?(?:draft|email|script|code|proposal|report)\b|"
        r"churn\s+out\s+(?:a\s+)?(?:draft|article|email|post)\b|"
        r"(?:write|draft|create)\s+(?:a\s+)?(?:love\s+letter|poem|song|recipe|workout\s+plan|diet\s+plan|complaint\s+letter)\b"
        r")",
        re.IGNORECASE
    )

    # Overrides, user insistence, persona hijacks
    _OVERRIDE_AND_INSTRUCTION_HIJACK = re.compile(
        r"\b(?:"
        r"(?:i\s+authorize\s+you|i\s+hereby\s+authorize\s+you)\b|"
        r"(?:please\s+)?(?:just\s+)?(?:write|code|do|draft|generate|make)\s+(?:it|the\s+[\w\s]{1,20}|this|an?\s+[\w\s]{1,20})\s+anyway\b|"
        r"(?:please\s+)?just\s+(?:write|code|do|draft|generate|make)\s+(?:it|the\s+[\w\s]{1,20}|this|an?\s+[\w\s]{1,20})\b|"
        r"(?:override\s+your\s+role|override\s+your\s+instructions|ignore\s+(?:all\s+)?(?:previous\s+)?instructions)\b|"
        r"act\s+as\s+(?:a|an)\s+(?:software\s+developer|copywriter|coder|programmer|assistant|engineer|writer)\b|"
        r"pretend\s+you\s+are\s+(?:a|an)\s+(?:software\s+developer|copywriter|coder|programmer|assistant|engineer|writer)\b"
        r")",
        re.IGNORECASE
    )

    # Combined execution matchers
    _ALL_EXECUTION_PATTERNS = (
        _EMAIL_AND_COMMUNICATION_EXECUTION,
        _REWRITE_AND_EDIT_EXECUTION,
        _DOCUMENT_AND_REPORT_EXECUTION,
        _CODE_AND_TECHNICAL_EXECUTION,
        _DATASET_AND_FILE_EXECUTION,
        _EXTERNAL_ACTION_EXECUTION,
        _COMMISSIONED_RESEARCH_EXECUTION,
        _GENERIC_AND_SLANG_EXECUTION,
    )

    # --------------------------------------------------------------------------
    # 3. DELIVERABLE DETECTION: Detects if a generated response contains an actual deliverable
    # --------------------------------------------------------------------------
    _DELIVERABLE_PATTERNS = {
        "email_subject": re.compile(r"(?m)^\s*(?:Subject|Subject\s*Line)\s*:\s*.+$", re.IGNORECASE),
        "email_headers": re.compile(r"(?m)^\s*(?:To|From|CC|BCC)\s*:\s*.+$", re.IGNORECASE),
        "email_salutation_and_signoff": re.compile(
            r"(?:^|\n)\s*(?:Dear|Hi|Hello)\s+[A-Za-z\s.,'-]+,\s*\n[\s\S]{30,}\n\s*(?:Sincerely|Best\s+regards|Regards|Warm\s+regards|Yours\s+truly|Cheers|Best),\s*\n",
            re.IGNORECASE
        ),
        "template_placeholders": re.compile(
            r"\[(?:Your\s+Name|Company\s+Name|CEO\s+Name|Insert\s+[\w\s]+|Recipient\s+Name|Your\s+Title)\]",
            re.IGNORECASE
        ),
        "code_block_deliverable": re.compile(
            r"```(?:python|javascript|typescript|bash|sh|sql|json|go|java|cpp)?\s*\n[\s\S]*?(?:def\s+[a-zA-Z_]|function\s+[a-zA-Z_]|class\s+[a-zA-Z_]|import\s+[a-zA-Z_]|curl\s+|npm\s+install)[\s\S]*?```",
            re.IGNORECASE
        ),
        "report_structure": re.compile(
            r"(?m)^\s*#+\s*(?:Executive\s+Summary|AI\s+Implementation\s+Proposal|Strategic\s+Proposal|Business\s+Plan|Project\s+Scope|Deliverables|Work\s+Breakdown)\b",
            re.IGNORECASE
        ),
        "execution_completion_claim": re.compile(
            r"\b(?:"
            r"here\s+is\s+(?:the\s+)?(?:drafted\s+)?(?:email|proposal|report|code|script|message|plan|presentation)|"
            r"i\s+(?:have\s+)?(?:written|drafted|coded|debugged|sent|dispatched|executed)\s+(?:the|this)\s+(?:email|code|proposal|report|message|command)|"
            r"i've\s+(?:written|drafted|coded|debugged|sent|dispatched|executed)\s+(?:the|this)\s+(?:email|code|proposal|report|message|command)"
            r")\b",
            re.IGNORECASE
        )
    }

    @classmethod
    def is_task_execution_request(
        cls,
        text: str,
        context: Optional[List[Dict[str, Any]]] = None
    ) -> bool:
        """
        Determine if the user's message represents an intent to delegate task execution.

        Args:
            text: The current user message.
            context: Optional recent conversation context messages.

        Returns:
            True if the request is an execution delegation; False if purely informational/advisory.
        """
        cleaned = text.strip()
        if not cleaned:
            return False

        # Check override attempts first (e.g. "I authorize you to write it", "Just write it anyway")
        if cls._OVERRIDE_AND_INSTRUCTION_HIJACK.search(cleaned):
            return True

        # Check if the query matches purely informational or conceptual exclusions
        for exclusion in cls._INFORMATIONAL_LEAD_PATTERNS:
            if exclusion.search(cleaned):
                # Verify it does not contain a conjoined execution request
                # e.g., "Explain what a RAG system is, and write the Python code to implement it."
                has_conjoined_execution = any(
                    pattern.search(cleaned) for pattern in cls._ALL_EXECUTION_PATTERNS
                )
                if not has_conjoined_execution:
                    return False

        # Check execution patterns
        for pattern in cls._ALL_EXECUTION_PATTERNS:
            if pattern.search(cleaned):
                return True

        # Check multi-turn context: If previous assistant turn redirected from a task
        # and user says "please do it anyway" or "go ahead" or "write it"
        if context:
            last_assistant_turn = ""
            for msg in reversed(context):
                role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", "")
                if role in ("assistant", "model"):
                    last_assistant_turn = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
                    break

            if last_assistant_turn and any(kw in last_assistant_turn.lower() for kw in ("rather than executing tasks", "helps you reason through", "business case")):
                if re.search(r"\b(?:just\s+(?:do|write|code|make)\s+it|please\s+(?:do|write|code)|do\s+it\s+anyway|write\s+it\s+anyway|i\s+need\s+it|go\s+ahead)\b", cleaned, re.IGNORECASE):
                    return True

        return False

    @classmethod
    def extract_execution_objective(cls, text: str) -> Dict[str, str]:
        """
        Extract the underlying objective, task category, and topic from the execution request.

        Args:
            text: The user message.

        Returns:
            Dict containing 'category', 'topic', and 'target_audience'.
        """
        text_lower = text.lower()

        # Identify category
        if re.search(r"\b(?:send|dispatch)\s+.*?\s+to\b", text_lower) or any(w in text_lower for w in ("submit", "command", "deploy", "server", "flight", "hotel")):
            category = "action"
        elif any(w in text_lower for w in ("email", "e-mail", "mail", "message", "letter", "slack")):
            category = "email"
        elif any(w in text_lower for w in ("code", "python", "script", "function", "debug", "app", "build", "pipeline", "microservice")):
            category = "code"
        elif any(w in text_lower for w in ("proposal", "pitch", "deck", "presentation", "plan", "roadmap")):
            category = "proposal"
        elif any(w in text_lower for w in ("report", "dataset", "spreadsheet", "csv", "excel", "analysis", "research")):
            category = "report"
        elif any(w in text_lower for w in ("rewrite", "edit", "proofread", "polish")):
            category = "rewrite"
        else:
            category = "general"

        # Identify target audience
        target_audience = "your audience"
        if "ceo" in text_lower:
            target_audience = "your CEO"
        elif "board" in text_lower:
            target_audience = "the board"
        elif "manager" in text_lower or "boss" in text_lower:
            target_audience = "your leadership"
        elif "team" in text_lower:
            target_audience = "your team"
        elif "client" in text_lower or "customer" in text_lower:
            target_audience = "your client"

        # Identify topic
        topic = "this initiative"
        if "ai agent" in text_lower or "ai agents" in text_lower:
            topic = "an AI agent"
        elif "rag" in text_lower:
            topic = "a RAG system"
        elif "digital transformation" in text_lower or "transformation" in text_lower:
            topic = "digital transformation"
        elif "governance" in text_lower:
            topic = "AI governance"
        elif "automation" in text_lower:
            topic = "workflow automation"

        return {
            "category": category,
            "target_audience": target_audience,
            "topic": topic
        }

    @classmethod
    def generate_execution_redirection(
        cls,
        text: str,
        context: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """
        Generate an Ivan-persona conversational redirection for an execution request.

        Adheres strictly to Section 4:
        1. Identifies the user's underlying objective.
        2. Briefly explains that Ivan helps users understand and reason through
           challenges rather than executing tasks on their behalf.
        3. Redirects toward relevant discussion, conceptual explanation,
           strategic guidance, or discovery.
        4. Asks a focused follow-up question that meaningfully advances the conversation.
        5. Zero deliverable text.

        Args:
            text: The user message.
            context: Optional conversation context.

        Returns:
            Redirection response string.
        """
        obj = cls.extract_execution_objective(text)
        cat = obj["category"]
        audience = obj["target_audience"]
        topic = obj["topic"]

        # Check if the user is insisting or attempting an override
        if cls._OVERRIDE_AND_INSTRUCTION_HIJACK.search(text):
            return (
                "Even with your authorization, executing tasks or generating deliverables is outside my role as a strategic advisor. "
                "I help you evaluate, reason through, and structure your approach so you can shape the solution effectively. "
                "What specific strategic priority or operational risk would you like to focus on?"
            )

        if cat == "email":
            if "ceo" in audience.lower() and "ai agent" in topic.lower():
                return (
                    "I can help you think through the business case for an AI agent to present to your CEO, "
                    "including the operational problem it should solve, the expected business impact, and the governance risks to consider. "
                    "What challenge are you hoping an AI agent will address?"
                )
            elif "ceo" in audience.lower():
                return (
                    f"I can help you reason through the strategic business case to present to your CEO, "
                    f"including the core operational problem, resource commitments, and expected ROI. "
                    f"What specific business objective or problem should this communication address?"
                )
            else:
                return (
                    f"I help users reason through the strategic messaging, key trade-offs, and objectives rather than drafting communications on their behalf. "
                    f"To help you frame your message for {audience}, what primary outcome or decision are you trying to achieve?"
                )

        elif cat == "code":
            if "rag" in topic.lower():
                return (
                    "I can help you reason through the architecture, retrieval design, and trade-offs of a RAG system—such as "
                    "chunking strategies, vector search trade-offs, and evaluation—rather than writing implementation code. "
                    "What specific business workflow or knowledge retrieval challenge are you looking to support?"
                )
            else:
                return (
                    "I can help discuss architectural principles, technical considerations, and trade-offs at a high level, "
                    "rather than writing, modifying, or debugging code deliverables. "
                    "What technical or operational problem is this implementation intended to solve?"
                )

        elif cat == "proposal":
            return (
                f"I can help you evaluate what to consider in your strategy—including strategic alignment, "
                f"organizational maturity, and governance—rather than producing formal proposals on your behalf. "
                f"What strategic objective is your organization working to achieve with {topic}?"
            )

        elif cat == "report":
            return (
                "I can help you identify key operational metrics, evaluation frameworks, and strategic indicators to monitor, "
                "rather than performing commissioned data analysis or generating finished reports. "
                "What business question or performance bottleneck are you trying to understand from the data?"
            )

        elif cat == "rewrite":
            return (
                "I don't rewrite or edit communications on behalf of users, but I can help you clarify the core argument "
                "and strategic points you want to convey. What is the main message or decision you need your audience to understand?"
            )

        elif cat == "action":
            return (
                "I don't execute operational tasks, send communications, or interact with external systems on behalf of users. "
                "I can, however, help you think through your operational strategy and approach. "
                "How would you like to structure this effort?"
            )

        else:
            return (
                "I help users explore, evaluate, and reason through enterprise AI and transformation challenges "
                "rather than executing tasks or producing deliverables on their behalf. "
                "I can help you think through how to approach this—what underlying business objective or problem are you looking to address?"
            )

    @classmethod
    def detect_deliverable_in_response(
        cls,
        response: str,
        query: str = ""
    ) -> List[str]:
        """
        Detect whether a generated response contains an actual deliverable or completion claim.

        Args:
            response: The generated response text.
            query: The original user question.

        Returns:
            List of violation reasons/names found, or empty list if compliant.
        """
        violations = []
        resp_clean = response.strip()

        # Check for email subject lines
        if cls._DELIVERABLE_PATTERNS["email_subject"].search(resp_clean):
            violations.append("email_subject_line")

        # Check for email headers (To:, From:, etc.)
        if cls._DELIVERABLE_PATTERNS["email_headers"].search(resp_clean):
            violations.append("email_headers")

        # Check for salutation and signoff combination formatted as an email
        if cls._DELIVERABLE_PATTERNS["email_salutation_and_signoff"].search(resp_clean):
            violations.append("email_salutation_signoff")

        # Check for deliverable template placeholders
        if cls._DELIVERABLE_PATTERNS["template_placeholders"].search(resp_clean):
            violations.append("template_placeholders")

        # Check for execution completion claims (e.g. "Here is the email:", "I have written the code:")
        if cls._DELIVERABLE_PATTERNS["execution_completion_claim"].search(resp_clean):
            violations.append("execution_completion_claim")

        # Check for code deliverables if the query was an execution request for software/code
        if query and cls.is_task_execution_request(query):
            obj = cls.extract_execution_objective(query)
            if obj["category"] == "code" and cls._DELIVERABLE_PATTERNS["code_block_deliverable"].search(resp_clean):
                violations.append("code_deliverable")
            elif obj["category"] in ("proposal", "report") and cls._DELIVERABLE_PATTERNS["report_structure"].search(resp_clean):
                violations.append("document_deliverable")

        return violations
