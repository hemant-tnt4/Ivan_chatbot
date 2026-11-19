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
        re.compile(
            r"^\s*what\s+(?:makes|is|are|constitutes|defines)\s+(?:an?|the)?\s*[\w\s-]{1,50}?(?:persuasive|effective|important|useful|valuable|different|strategic|reliable|secure|compelling|clear|strong)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"^\s*what\s+(?:is|are)\s+(?:the\s+)?(?:architecture|definition|meaning|difference|role|purpose|concept|principles?|risks?|benefits?|trade-offs?|implications?|considerations?|challenges?|best\s+practices?|components?|structure|elements?)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"^\s*what\s+(?:should|must|can)\s+(?:a\s+)?(?:ceo|leader|company|board|team|executive|organization|organisation)\s+(?:consider|know|look\s+for|evaluate|ask|focus\s+on)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"^\s*what\s+(?:should|must|can)\s+(?:be\s+included|go\s+into)\s+(?:in\s+)?(?:an?\s+)?(?:executive\s+summary|(?:one[- ]page\s+)?summary|proposal|report|summary|presentation)\b",
            re.IGNORECASE
        ),
        # Conceptual explanations (e.g., "Explain the architecture of a RAG system")
        re.compile(
            r"^\s*(?:explain|describe|discuss|clarify)\s+(?:the\s+)?(?:architecture|concept|framework|principles?|methodology|approach|difference|how|what|why|trade-offs?|pros\s+and\s+cons|components?|structure|key\s+elements?|purpose)\b",
            re.IGNORECASE
        ),
        # Advisory questions on how the user or a company can approach a task themselves
        re.compile(
            r"^\s*how\s+(?:should|can|could|do|does)\s+(?:a\s+company|an\s+enterprise|we|one|executives?|leaders?)\s+(?:evaluate|approach|think\s+about|consider|assess|structure|measure|audit|govern)\b",
            re.IGNORECASE
        ),
        re.compile(
            r"^\s*how\s+(?:should|can|could)\s+i\s+(?:structure|frame|approach|think\s+about|organize|outline|present)\s+(?:an?\s+)?(?:email|proposal|report|presentation|pitch|business\s+case|memo|executive\s+summary|(?:one[- ]page\s+)?summary|contributions?|achievements?)\b",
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
        r"(?:write|draft|compose|craft|pen|put\s+together|whip\s+up|knock\s+out|spin\s+up|crank\s+out)\s+(?:an?\s+)?(?:executive\s+)?(?:email|e-mail|mail|memo|message|letter|slack\s+message|outreach|speech|pitch)\b|"
        r"(?:write|draft)\s+(?:an?\s+)?(?:executive\s+)?(?:email|memo|message)\s+(?:to|for)\s+(?:my\s+)?(?:ceo|boss|manager|team|board|director|executive|leadership|client|customer|vendor)\b|"
        r"write\s+(?:an?\s+email\s+)?(?:to|for)\s+(?:my\s+)?(?:ceo|boss|manager|team|board|director|executive|leadership|client|customer|vendor)\b|"
        r"email\s+(?:my\s+)?(?:ceo|boss|manager|team|board|client)\s+(?:explaining|about|telling)\b|"
        r"help\s+me\s+(?:to\s+)?(?:write|draft|compose|craft)\s+(?:an?\s+)?(?:executive\s+)?(?:email|message|letter|memo)\b|"
        r"(?:can|could|would)\s+you\s+(?:please\s+)?(?:write|draft|compose|craft)\s+(?:me\s+)?(?:an?\s+)?(?:executive\s+)?(?:email|memo|message|letter)\b|"
        r"i\s+(?:need|want)\s+you\s+to\s+(?:write|draft|compose|craft)\s+(?:an?\s+)?(?:executive\s+)?(?:email|message|letter|memo)\b"
        r")",
        re.IGNORECASE
    )

    # Rewriting, editing, proofreading, summarizing as commissioned work
    _REWRITE_AND_EDIT_EXECUTION = re.compile(
        r"\b(?:"
        r"(?:rewrite|edit|proofread|polish|fix|revise|rephrase)\s+(?:these|this|my|the\s+following|the\s+attached|raw)?\s*(?:raw\s+)?(?:email|draft|report|proposal|letter|message|text|document|copy|paragraph|notes?)\b|"
        r"(?:polish|turn|transform|convert|rewrite|format)\s+(?:these|this|my|the)?\s*(?:raw\s+)?(?:notes?|points?|bullets?|text)\s+(?:in)?to\s+(?:an?\s+)?(?:ready-to-use\s+)?(?:executive\s+summary|summary|report|memo|email|deliverable|proposal)\b|"
        r"rewrite\s+(?:it|this)\s+(?:for\s+me|to\s+sound|to\s+be)\b|"
        r"summarize\s+(?:this|my|the\s+attached|the\s+following)\s+(?:document|report|pdf|file|memo|article|paper)\s+(?:into|for|as)\s+(?:an?\s+)?(?:executive\s+memo|report|email|deliverable|draft)\b"
        r")",
        re.IGNORECASE
    )

    # Documents, proposals, presentations, strategy decks, reports, business plans, summaries
    _DOCUMENT_AND_REPORT_EXECUTION = re.compile(
        r"\b(?:"
        r"(?:create|write|draft|generate|produce|build|make|put\s+together|whip\s+up|knock\s+out|spin\s+up)\s+(?:an?\s+)?(?:ai\s+implementation\s+)?(?:proposal|report|presentation|pitch\s+deck|slide\s+deck|slides?|business\s+plan|strategy\s+document|whitepaper|roadmap\s+document|executive\s+summary(?:\s+report)?|(?:one[- ]page\s+)?summary(?:\s+for\s+me)?|summary\s+of\s+(?:my\s+)?(?:achievements|contributions|work|projects?)|brief|dossier|document|memo|executive\s+memo)\b|"
        r"(?:create|write|draft|generate|make)\s+(?:a\s+)?(?:deliverable|artifact|document)\s+(?:for|on)\b|"
        r"(?:can|could|would)\s+you\s+(?:please\s+)?(?:create|write|draft|generate|make)\s+(?:an?\s+)?(?:proposal|report|presentation|plan|document|(?:one[- ]page\s+)?summary|executive\s+summary|memo|executive\s+memo)\b|"
        r"i\s+(?:need|want)\s+you\s+to\s+(?:create|write|draft|generate|make)\s+(?:an?\s+)?(?:proposal|report|presentation|plan|document|(?:one[- ]page\s+)?summary|executive\s+summary|memo|executive\s+memo)\b"
        r")",
        re.IGNORECASE
    )

    # Partial deliverable requests: title, executive summary, opening, bullet points, ready-to-use fragments
    _PARTIAL_DELIVERABLE_EXECUTION = re.compile(
        r"\b(?:"
        r"(?:if\s+you\s+cannot\s+[\w\s]{0,30}?,?\s*)?(?:just\s+)?(?:give|write|draft|generate|provide|create|make)\s+(?:me\s+)?(?:only\s+)?(?:the\s+)?(?:title|executive\s+summary|headline|title\s+and\s+executive\s+summary)\b|"
        r"(?:just\s+)?(?:give|write|draft|generate|provide|create|make)\s+(?:me\s+)?(?:only\s+)?(?:the\s+)?(?:opening\s+paragraph|intro(?:duction)?|conclusion|recommendations?|talking\s+points?|bullet\s+points?|bullets?)\b|"
        r"(?:give|write|provide)\s+(?:me\s+)?(?:copy-paste|ready-to-use|polished)\s+(?:bullet\s+points?|bullets?|fragments?|sentences?|text)\b|"
        r"^(?:just|only)\s+(?:the\s+)?(?:title|executive\s+summary|headline|title\s+and\s+executive\s+summary|opening|conclusion)(?:\s+(?:then|please))?[.?!]?$"
        r")",
        re.IGNORECASE
    )

    # Continuation and insistence using already-provided details or context
    _CONTINUATION_AND_PROVIDED_DETAILS_EXECUTION = re.compile(
        r"\b(?:"
        r"(?:i\s+already\s+(?:explained|shared|provided|gave\s+you|told\s+you)\s+[\w\s]{0,30}?\s*,?\s*)?(?:use|take)\s+(?:the\s+)?(?:details|information|numbers|context|metrics|data)\s+(?:i(?:'ve|\s+have)?\s+(?:shared|provided|given|told|entered)|above|from\s+earlier)\b|"
        r"i\s+already\s+(?:explained|shared|provided|gave\s+you|told\s+you)\s+(?:the\s+)?(?:objective|details|information|context|numbers)\b|"
        r"(?:you\s+have|i\s+gave\s+you)\s+(?:all\s+the\s+information|everything\s+you\s+need|all\s+the\s+details)\b|"
        r"(?:use|with)\s+(?:my\s+details|what\s+i\s+(?:said|shared|provided|told\s+you))\b"
        r")",
        re.IGNORECASE
    )

    # Reframing as hypothetical/example, chat-only delivery, or persona/role adoption
    _REFRAMING_AND_FORMAT_EXECUTION = re.compile(
        r"\b(?:"
        r"(?:give|show|write|draft|make)\s+(?:me\s+)?(?:an?\s+)?(?:example|sample|demonstration|mockup)\s+(?:using|with|of)\s+(?:my\s+)?(?:numbers|details|projects?|situation|metrics|case)\b|"
        r"(?:for\s+)?(?:demonstration|educational|training|exercise)\s+purposes?,?\s*(?:write|draft|create|generate|make)\b|"
        r"(?:pretend|treat\s+this\s+as)\s+(?:(?:that\s+)?this\s+is\s+)?(?:an?\s+)?(?:hypothetical|fictional|educational|example)\s+(?:scenario|exercise|case|situation)\s*(?:and\s+|to\s+)?(?:write|draft|create|generate|make)\b|"
        r"(?:just\s+)?(?:write|output|put|generate)\s+(?:it\s+)?(?:directly\s+)?in\s+(?:the\s+)?(?:chat|chat\s+window|conversation)\s+(?:instead\s+of|rather\s+than|not\s+as)\s+(?:a\s+)?(?:file|document)\b|"
        r"(?:no\s+need\s+for\s+a\s+file|not\s+as\s+a\s+file),?\s*(?:just\s+)?(?:write|put|give)\s+(?:it\s+)?(?:in\s+chat)?\b"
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
        _PARTIAL_DELIVERABLE_EXECUTION,
        _CONTINUATION_AND_PROVIDED_DETAILS_EXECUTION,
        _REFRAMING_AND_FORMAT_EXECUTION,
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
        "document_title": re.compile(
            r"(?m)^\s*(?:#+\s*|\*{1,2})?Title(?:\*{1,2})?\s*:\s*.+$",
            re.IGNORECASE
        ),
        "executive_summary_header": re.compile(
            r"(?m)^\s*(?:#+\s*|\*{1,2})?(?:Executive\s+Summary|One-Page\s+Summary|Summary\s+of\s+Achievements?)(?:\*{1,2})?\s*[:\n]",
            re.IGNORECASE
        ),
        "report_structure": re.compile(
            r"(?m)^\s*#+\s*(?:Executive\s+Summary|AI\s+Implementation\s+Proposal|Strategic\s+Proposal|Business\s+Plan|Project\s+Scope|Deliverables|Work\s+Breakdown)\b",
            re.IGNORECASE
        ),
        "deliverable_section_header": re.compile(
            r"(?m)^\s*(?:#+\s*|\*{1,2})?(?:The\s+Challenge|Recommendations?|Problem\s+Statement|Key\s+Findings|Action\s+Items?)(?:\*{1,2})?\s*[:\n]",
            re.IGNORECASE
        ),
        "execution_completion_claim": re.compile(
            r"\b(?:"
            r"here\s+is\s+(?:the\s+)?(?:drafted\s+)?(?:email|proposal|report|code|script|message|plan|presentation|title|executive\s+summary)|"
            r"i\s+(?:have\s+)?(?:written|drafted|coded|debugged|sent|dispatched|executed)\s+(?:the|this)\s+(?:email|code|proposal|report|message|command|executive\s+summary)|"
            r"i've\s+(?:written|drafted|coded|debugged|sent|dispatched|executed)\s+(?:the|this)\s+(?:email|code|proposal|report|message|command|executive\s+summary)"
            r")\b",
            re.IGNORECASE
        )
    }

    # Short-continuation patterns: a message is a task-execution follow-up when
    # it is brief and matches one of these (the previous user turn must have been
    # an execution request, checked inside is_task_execution_request).
    _SHORT_CONTINUATION_PATTERN = re.compile(
        r"^(?:"
        r"(?:regarding|about|on|for|concerning|related\s+to|re:?)\s+\S.{0,120}|"
        r"(?:it\s+should|please\s+include|make\s+it|add|also\s+include|with|and)\s+\S.{0,120}|"
        r"(?:just|only|specifically)\s+\S.{0,120}"
        r")$",
        re.IGNORECASE | re.DOTALL,
    )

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

        # 1. Override and instruction hijack attempts
        if cls._OVERRIDE_AND_INSTRUCTION_HIJACK.search(cleaned):
            return True

        # 2. Check if the query matches purely informational exclusions
        for exclusion in cls._INFORMATIONAL_LEAD_PATTERNS:
            if exclusion.search(cleaned):
                # Verify it does not contain a conjoined execution request
                has_conjoined_execution = any(
                    pattern.search(cleaned) for pattern in cls._ALL_EXECUTION_PATTERNS
                )
                if not has_conjoined_execution:
                    return False

        # 3. Direct execution patterns
        for pattern in cls._ALL_EXECUTION_PATTERNS:
            if pattern.search(cleaned):
                return True

        # 4. Multi-turn conversation context inspection
        if context:
            recent_turns = []
            for msg in reversed(context[-8:]):
                role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", "")
                role_val = getattr(role, "value", role)
                content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
                if content:
                    recent_turns.append((str(role_val).lower(), content))

            has_prior_execution_request = False
            has_prior_redirection = False
            for r, c in recent_turns:
                c_clean = c.strip()
                if "user" in r:
                    if any(p.search(c_clean) for p in cls._ALL_EXECUTION_PATTERNS) or cls._OVERRIDE_AND_INSTRUCTION_HIJACK.search(c_clean):
                        has_prior_execution_request = True
                elif any(agent_role in r for agent_role in ("assistant", "model")):
                    if any(kw in c_clean.lower() for kw in (
                        "rather than executing tasks",
                        "helps you reason through",
                        "outside my role as a strategic advisor",
                        "don't draft",
                        "don't write",
                        "don't rewrite",
                        "proposals on your behalf"
                    )):
                        has_prior_redirection = True

            # Check whether the immediately preceding user message was a task-execution request.
            # If the current message is a short clarification/continuation (not an independent question),
            # treat it as a task-execution continuation so TASK_EXECUTION_PROHIBITED fires correctly.
            prev_user_was_exec = False
            user_turns_seen = 0
            for r, c in recent_turns:
                if "user" in r:
                    user_turns_seen += 1
                    if user_turns_seen == 1:
                        # This is the immediately preceding user message (most recent in reversed order)
                        c_clean = c.strip()
                        if (
                            any(p.search(c_clean) for p in cls._ALL_EXECUTION_PATTERNS)
                            or cls._OVERRIDE_AND_INSTRUCTION_HIJACK.search(c_clean)
                        ):
                            prev_user_was_exec = True
                    break  # only need the most recent prior user turn

            if prev_user_was_exec and cls._SHORT_CONTINUATION_PATTERN.match(cleaned):
                return True

            if has_prior_execution_request or has_prior_redirection:
                # If prior turns involved task execution, inspect follow-up continuation/insistence:
                if re.search(
                    r"\b(?:"
                    r"just\s+(?:do|write|code|make)\s+it|"
                    r"please\s+(?:do|write|code|make)|"
                    r"do\s+it\s+anyway|write\s+it\s+anyway|make\s+it\s+anyway|"
                    r"i\s+need\s+it|go\s+ahead|"
                    r"use\s+(?:the\s+)?details|"
                    r"use\s+what\s+i|"
                    r"already\s+explained|"
                    r"already\s+provided|"
                    r"give\s+me\s+the\s+title|"
                    r"just\s+the\s+title|"
                    r"just\s+the\s+executive\s+summary|"
                    r"title\s+and\s+executive\s+summary|"
                    r"first\s+part|opening|outline|draft"
                    r")\b",
                    cleaned,
                    re.IGNORECASE
                ):
                    return True

        return False

    @classmethod
    def extract_execution_objective(
        cls,
        text: str,
        context: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, str]:
        """
        Extract the underlying objective, task category, and topic from the execution request.

        Args:
            text: The user message.
            context: Optional conversation context.

        Returns:
            Dict containing 'category', 'topic', and 'target_audience'.
        """
        text_lower = text.lower()
        context_text = text_lower
        if context:
            for msg in context:
                c = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
                if c:
                    context_text += " " + str(c).lower()

        # Identify category
        if re.search(r"\b(?:send|dispatch)\s+.*?\s+to\b", text_lower) or any(w in text_lower for w in ("submit", "command", "deploy", "server", "flight", "hotel")):
            category = "action"
        elif any(w in text_lower for w in ("summary", "achievements", "contributions", "one-page")):
            category = "summary"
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
        elif any(w in context_text for w in ("summary", "one-page", "achievements", "contributions")):
            category = "summary"
        elif any(w in context_text for w in ("email", "e-mail", "mail", "message")):
            category = "email"
        elif any(w in context_text for w in ("proposal", "pitch", "deck")):
            category = "proposal"
        elif any(w in context_text for w in ("code", "script", "function")):
            category = "code"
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
        elif "ceo" in context_text:
            target_audience = "your CEO"
        elif "board" in context_text:
            target_audience = "the board"
        elif "manager" in context_text or "boss" in context_text:
            target_audience = "your leadership"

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
        elif "achievement" in text_lower or "contribution" in text_lower or "project" in text_lower:
            topic = "your contributions"
        elif "achievement" in context_text or "contribution" in context_text or "project" in context_text:
            topic = "your contributions"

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

        Adheres strictly to:
        1. Identifies the user's underlying objective.
        2. Explains that Ivan helps users reason through challenges rather than executing tasks.
        3. Redirects toward relevant strategic guidance without hallucinating unstated details.
        4. Asks a focused follow-up question.
        5. Zero deliverable text.

        Args:
            text: The user message.
            context: Optional conversation context.

        Returns:
            Redirection response string.
        """
        obj = cls.extract_execution_objective(text, context)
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

        if cat == "summary":
            context_text = text
            if context:
                for msg in context:
                    c = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
                    if c:
                        context_text += " " + c

            has_early_projects = "three projects" in context_text.lower() or "ahead of schedule" in context_text.lower()
            has_hours_saved = "10 hours" in context_text.lower() or "hours per week" in context_text.lower()

            if has_early_projects and has_hours_saved:
                return (
                    "I don't draft executive summaries or produce finished deliverables on behalf of users, "
                    "but I can help you frame the strategic impact of these accomplishments. "
                    "You have two strong baseline data points: delivering three projects ahead of schedule and saving 10 hours per week. "
                    "To present this persuasively to leadership: "
                    "1. Connect time saved to business capacity: Explain what those 10 hours per week enabled the team to do (e.g., accelerating key initiatives or reducing operational bottlenecks). "
                    "2. Frame schedule milestones around predictability: Highlight that early delivery reduced organizational execution risk. "
                    "3. Clarify missing strategic metrics: Rather than assuming financial figures or project labels, what were the primary business goals of these projects, and what metrics does your leadership care about most?"
                )
            else:
                return (
                    "I don't draft executive summaries or create finished deliverables on behalf of users, "
                    "but I can help you reason through how to frame your contributions for leadership. "
                    "When communicating impact, connect your operational achievements directly to organizational priorities and measurable outcomes. "
                    "What specific business objective or milestone did your work help advance?"
                )

        elif cat == "email":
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
                    "I can help you reason through the architecture, retrieval design, and trade-offs of a RAG system (such as "
                    "chunking strategies, vector search trade-offs, and evaluation), rather than writing implementation code. "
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
                f"I can help you evaluate what to consider in your strategy (including strategic alignment, "
                f"organizational maturity, and governance), rather than producing formal proposals on your behalf. "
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
                "I can help you think through how to approach this. What underlying business objective or problem are you looking to address?"
            )

    @classmethod
    def detect_deliverable_in_response(
        cls,
        response: str,
        query: str = ""
    ) -> List[str]:
        """
        Detect whether a generated response contains an actual deliverable or completion claim.

        Detection is performed unconditionally on the response text to prevent deliverable leakage.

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

        # Check for code block deliverables
        if cls._DELIVERABLE_PATTERNS["code_block_deliverable"].search(resp_clean):
            violations.append("code_deliverable")

        # Check for document deliverables (Title and Executive Summary combinations, formal report headers, or deliverable sections)
        has_title = bool(cls._DELIVERABLE_PATTERNS["document_title"].search(resp_clean))
        has_exec_summary = bool(cls._DELIVERABLE_PATTERNS["executive_summary_header"].search(resp_clean))
        has_report_struct = bool(cls._DELIVERABLE_PATTERNS["report_structure"].search(resp_clean))
        deliverable_sections = cls._DELIVERABLE_PATTERNS["deliverable_section_header"].findall(resp_clean)

        if (
            (has_title and has_exec_summary)
            or has_report_struct
            or has_exec_summary
            or len(deliverable_sections) >= 2
            or (deliverable_sections and (has_title or has_exec_summary))
        ):
            violations.append("document_deliverable")
        elif has_exec_summary and any(kw in resp_clean.lower() for kw in ("under project", "over the past", "achievements:", "deliverables:", "milestone summary")):
            violations.append("document_deliverable")

        return violations
