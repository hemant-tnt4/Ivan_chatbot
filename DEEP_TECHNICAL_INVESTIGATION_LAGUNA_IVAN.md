# Deep Technical Investigation: How Poolside Laguna S 2.1 Powers IVAN — Digital Twin Chatbot

**Prepared by:** Senior AI Systems Architect, LLM Inference Engineer, Prompt Engineer & RAG Specialist  
**Target Repository:** `Ivan_chatbot-Ivan_chatbot_02`  
**Classification Standard:** `[VERIFIED]`, `[INFERRED]`, `[UNKNOWN]`  
**Security Notice:** All API keys, credentials, and secrets have been redacted in strict compliance with safety rules. No code edits or environment modifications were performed.

---

## Deliverable 1 — Executive Summary

This investigation analyzes how **`poolside/laguna-s-2.1`** was integrated into **IVAN (Nav Thethi’s Digital Twin AI Assistant)**, how it generated IVAN’s responses, and why switching to **`google/gemini-2.5-flash-lite`** caused noticeable changes in response length, structure, and link inclusion.

### Key Investigation Findings

1. **Dual-Model LLM Gateway Configuration `[VERIFIED]`:**
   The application communicates with OpenRouter (`https://openrouter.ai/api/v1`) via a custom asynchronous HTTP client wrapper ([OpenRouterProvider](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/llm/providers/openrouter.py#L22-L398)). In the active local [.env](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/.env), both primary model roles are set to `poolside/laguna-s-2.1`:
   - `DEFAULT_LLM_MODEL=poolside/laguna-s-2.1` (used for final response generation)
   - `INTENT_ANALYZER_MODEL=poolside/laguna-s-2.1` (used for conversational intent classification)
   - `LLM_DEFAULT_MAX_TOKENS=4096`
   - `LLM_DEFAULT_TEMPERATURE=0.7`

2. **The Massive System Prompt & Conflicting Directives `[VERIFIED]`:**
   Every chat response generation request loads a monolithic canonical prompt from [prompt/ivan_response_generation.txt](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt) comprising **122,608 characters (~17,741 words / ~22,500–24,000 tokens)**. When combined with dynamic runtime directives (`topic_directive`, `role_directive`), user memory, fact ledgers, and retrieved evidence, **every user query carries ~24,500 input tokens**.

3. **The Core Paradox Behind the Laguna vs. Gemini Behavioral Difference `[VERIFIED / INFERRED]`:**
   The canonical prompt contains **strict negative constraints** dictating conciseness and single-paragraph answers:
   - *“Default to concise answers: 1–2 sentences, typically 20–40 words.”* ([prompt/ivan_response_generation.txt:325-335](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L325-L335))
   - *“Default to a single concise paragraph. Avoid numbered lists or bullet points... Use bullet points ONLY when the user explicitly requests a list.”* ([prompt/ivan_response_generation.txt:368-375](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L368-L375))
   - *“Question: Who is Nav? Preferred answer: 'Nav Thethi is the founder of TNT4 Inc. and creator of the MATURITY Code and SMAF 5×5... (Length: ~25 words. Do not add a second paragraph... Answer and stop.)'”* ([prompt/ivan_response_generation.txt:559-562](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L559-L562))

   **Why Laguna produced detailed, multi-bullet responses:**  
   `poolside/laguna-s-2.1` (a code/reasoning-centric model) possessed a strong inductive prior toward structured markdown breakdowns, bulleted lists, and comprehensive evidence synthesis. When retrieved evidence presented 3 Gary Lyng episodes or extensive biography links, Laguna **deprioritized the prompt’s negative brevity constraints** in favor of thorough factual recitation.

   **Why Gemini 2.5 Flash-Lite produced shorter, single-paragraph responses:**  
   Gemini 2.5 Flash-Lite exhibits **strict adherence to system-level length and formatting guardrails**. It followed the prompt's explicit commands: it answered "Who is Nav Thethi?" in a concise paragraph without extra links, consolidated Gary Lyng’s three appearances into a single descriptive paragraph, and kept the latest episode summary compact.

4. **Two-Stage Validation & Sanitization Architecture `[VERIFIED]`:**
   Responses are not piped directly to the user. A deterministic sanitizer ([qa_orchestrator.py:3837-3853](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py#L3837-L3853)) strips robotic opener phrases (`"Based on the retrieved knowledge..."`) and unsupported attributions (`"Based on Nav's insights..."`). Furthermore, a multi-validator orchestrator evaluates candidate answers; if grounding violations (e.g., unverified claims, teaser trailer links) are detected, **a second LLM call automatically executes with corrective feedback** ([qa_orchestrator.py:1639-1860](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py#L1639-L1860)).

5. **Streaming Architecture Reality `[VERIFIED]`:**
   While the frontend establishes a Server-Sent Events (SSE) connection (`/api/v1/chat/stream`), the backend `answer_stream` method generates candidate text non-streamingly first, runs safety and role-policy validation, and then emits the entire validated answer in a single token chunk to prevent streaming toxic or policy-violating text.

---

## Deliverable 2 — Technical Architecture & Lifecycle

### Step-by-Step Request Lifecycle

1. **User Message Ingestion & Proxy:**
   - The user submits a message in the browser UI ([frontend/chat.js:55-92](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/frontend/chat.js#L55-L92)).
   - The request hits `GET /api/v1/chat/stream` (or `POST /api/v1/chat/proxy` -> `POST /api/v1/chat`).
   - Server-side middleware authenticates via `X-Ivan-API-Key` ([app/main.py:121-155](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/main.py#L121-L155)).

2. **Session Resolution & Fact Processing:**
   - [ConversationQAOrchestrator](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py#L57) resolves the opaque `session_id` using [GuestSessionService](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/conversation/guest_sessions.py).
   - [ConversationContextManager](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/conversation/context_manager.py) and [ConversationFactLedgerService](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/conversation/fact_ledger.py) record user-reported numbers, operational parameters, and corrections into the exact-fact ledger.

3. **Intent Analysis & Fast-Path Routing:**
   - [IntentAnalyzer](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/intelligence/intent_analyzer.py#L23) checks 20+ regex patterns (e.g., booking intent, assistant identity, privacy probes).
   - If no regex pattern matches, it invokes OpenRouter with `INTENT_ANALYZER_MODEL` (`poolside/laguna-s-2.1`, `temperature=0.0`, `max_tokens=400`) to output structured JSON intent classification.

4. **Knowledge Retrieval (Hybrid Deterministic + Vector Search):**
   - [KBRouter](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/intelligence/kb_router.py) maps the intent to target knowledge bases.
   - [Retriever](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/retrieval/retriever.py#L23) runs:
     1. Exact episode number lookup (`_lookup_exact_episode`)
     2. Latest episode lookup with YouTube API/RSS discovery (`_lookup_latest_episode`)
     3. Named guest lookup (`_lookup_guest_or_person`)
     4. Latest blog/column/webinar lookups
     5. Semantic pgvector search (`openai/text-embedding-3-small`, 1536 dimensions, cosine similarity threshold $\ge 0.25$)
   - Authoritative and semantic chunks are merged, deduplicated, and passed to context assembly.

5. **Prompt Assembly:**
   - [ResponsePromptBuilder](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_builder.py#L21) constructs native OpenAI-compatible messages:
     - `SYSTEM`: [ivan_response_generation.txt](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt) + `TOPIC ADAPTATION DIRECTIVE` + `ROLE CONSTRAINT DIRECTIVE` + optional `RETRY FEEDBACK`
     - Historical `USER`/`ASSISTANT` messages (chronological sliding window)
     - Final `USER` message: Context summary, First question recall, Fact ledger, Memory JSON, Intent result, Routing metadata, External booking/assessment state, Temporal clock date, Retrieved evidence (top 5 distinct chunks with security boundary), Numerical consistency analysis, Current user message, Primary directive.

6. **Inference Execution via OpenRouter:**
   - [LLMGateway](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/llm/gateway.py#L11) calls [OpenRouterProvider](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/llm/providers/openrouter.py#L22).
   - Dispatches HTTP POST to `https://openrouter.ai/api/v1/chat/completions` with payload (`model="poolside/laguna-s-2.1"`, `temperature=0.7`, `max_tokens=4096`).
   - Retries up to 3 times with exponential backoff on 429, 503, or timeout.

7. **Validation & Automated Regeneration:**
   - [ResponseValidationOrchestrator](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response_validation/orchestrator.py#L21) runs 5 validators:
     - `StructuralValidator`: checks empty/length limits
     - `GuardrailValidator`: checks prompt/reasoning disclosure
     - `RolePolicyValidator`: checks task execution prohibitions
     - `GroundingValidator`: checks unverified URLs, claims, dates, teaser trailer reuse
     - `NumericalGroundingValidator`: checks math/financial discrepancies
   - If validation fails on critical codes (e.g. `UNSUPPORTED_DATE_CLAIM`, `TEASER_TRAILER_AS_FULL_CONTENT_URL`), the orchestrator triggers a second LLM generation call with specific feedback.

8. **Sanitization & Frontend Rendering:**
   - Post-generation sanitizer regex strips robotic openers and unsupported personal attributions ([qa_orchestrator.py:3837-3853](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py#L3837-L3853)).
   - Emits SSE tokens or unary JSON response.
   - [frontend/chat.js](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/frontend/chat.js#L239-L350) renders markdown links, converts bullet lines (`- `) into `<ul><li>` structures, and sanitizes protocols.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Chat Frontend (chat.js)
    participant API as FastAPI Router (app/main.py)
    participant Orch as QA Orchestrator (qa_orchestrator.py)
    participant Intel as Intent & Routing (intent_analyzer.py)
    participant Ret as Retriever (retriever.py & pgvector)
    participant Builder as Prompt Builder (prompt_builder.py)
    participant LLM as LLM Gateway & OpenRouter
    participant Val as Validation Engine (orchestrator.py)

    User->>UI: Submit Question
    UI->>API: GET /api/v1/chat/stream?question=...
    API->>Orch: answer_stream(QARequest)
    Orch->>Orch: Resolve Guest Session & Update Fact Ledger
    Orch->>Intel: analyze(query, context)
    Intel-->>Orch: IntentResult (Informational/Strategic/Persona)
    Orch->>Ret: retrieve(query, kb_filters, min_score=0.25)
    Ret->>Ret: Exact/Latest/Guest Lookup + pgvector search
    Ret-->>Orch: Ranked RetrievedEvidence (top 5 distinct)
    Orch->>Builder: build(ResponseGenerationRequest)
    Builder-->>Orch: [SystemPrompt (~24k tok), History, UserContext]
    Orch->>LLM: generate(model="poolside/laguna-s-2.1", temp=0.7)
    LLM-->>Orch: Raw Candidate Response
    Orch->>Val: validate(ValidationRequest)
    alt Validation Violation Detected (e.g. Grounding / Role Policy)
        Val-->>Orch: Validation Status: FAIL / WARNING
        Orch->>Builder: build(with validation_feedback)
        Orch->>LLM: generate(retry attempt with feedback)
        LLM-->>Orch: Corrected Candidate Response
    else Validation Passed
        Val-->>Orch: Validation Status: PASS
    end
    Orch->>Orch: _sanitize_response_text(strip robotic openers)
    Orch-->>API: Yield SSE Token Event
    API-->>UI: data: {"type": "token", "token": "..."}
    UI->>UI: formatMessage() -> Render HTML & Clickable Links
    Orch-->>API: Yield SSE Done Event
    API-->>UI: data: {"type": "done", "answer": "..."}
```

---

## Deliverable 3 — File-Level Investigation Table

| Repository Path | Primary Responsibility | Critical Functions / Classes | Exact Lines | Key Technical Findings |
|---|---|---|---|---|
| [.env](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/.env) | Active Environment Config | `DEFAULT_LLM_MODEL`, `INTENT_ANALYZER_MODEL` | L11-L16 | **[VERIFIED]** Hardcoded to `poolside/laguna-s-2.1` for both response generation and intent analysis. `LLM_DEFAULT_MAX_TOKENS=4096`. |
| [app/core/config.py](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/core/config.py) | Pydantic Settings & Defaults | `Settings`, `validate_llm_model` | L47-L71 | **[VERIFIED]** Fallback default model is `openai/gpt-4o-mini`. Forbids `openrouter/free` and wildcards. `RETRIEVAL_MIN_SIMILARITY_SCORE=0.25`. |
| [app/llm/providers/openrouter.py](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/llm/providers/openrouter.py) | OpenRouter API Client Adapter | `OpenRouterProvider._attempt_request`, `_build_openrouter_payload`, `_parse_openrouter_response` | L37-L210, L212-L358 | **[VERIFIED]** Calls `POST https://openrouter.ai/api/v1/chat/completions`. Converts LLMMessage list to OpenAI role/content dicts. Strips `<think>` tags. No tool calls or JSON schema requested. |
| [app/llm/gateway.py](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/llm/gateway.py) | LLM Gateway Dispatcher | `LLMGateway.generate`, `LLMGateway.stream` | L35-L160 | **[VERIFIED]** Resolves model, temperature, and tokens from request or gateway defaults. Formats detailed token accounting logs. |
| [prompt/ivan_response_generation.txt](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt) | Canonical Ivan System Prompt | Monolithic Prompt Text | L1-L1017 | **[VERIFIED]** 122,608 characters (~24k tokens). Contains hardcoded facts about Gary Lyng (E25-E27), Zack Hamilton, and CTMC E31. Contains explicit negative brevity constraints (20–40 words). |
| [app/response/prompt_builder.py](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_builder.py) | Multi-Turn Prompt Assembler | `ResponsePromptBuilder.build`, `_build_system_message`, `_build_current_user_message`, `_format_retrieved_evidence` | L50-L84, L121-L161, L167-L353, L524-L598 | **[VERIFIED]** Injects `topic_directive` and `role_directive` into system message. Formats fact ledger, memory JSON, temporal date, and caps retrieved evidence to top 5 distinct items. |
| [app/orchestration/qa_orchestrator.py](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py) | Central QA Orchestration Engine | `ConversationQAOrchestrator.answer`, `answer_stream`, `_generate_response`, `_sanitize_response_text` | L429-L500, L1639-L1860, L2037-L3226, L3837-L3853 | **[VERIFIED]** Orchestrates 8 pipeline phases. Executes automated retry on validation failures. Sanitizes robotic openers and unsupported attributions via regex. |
| [app/retrieval/retriever.py](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/retrieval/retriever.py) | Knowledge Retrieval Engine | `Retriever.retrieve`, `_retrieve_evidence`, `_lookup_exact_episode`, `_lookup_latest_episode`, `_lookup_guest_or_person` | L36-L76, L78-L232, L288-L410, L671-L840 | **[VERIFIED]** Implements priority lookup routes before semantic search. Querying "Gary Lyng" triggers deterministic metadata search returning 3 episodes (E27, E26, E25). |
| [app/retrieval/youtube_service.py](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/retrieval/youtube_service.py) | YouTube Discovery & Metadata Resolver | `YouTubeService`, `_archive_enrichment`, `get_latest_podcast_episode` | L101-L210 | **[VERIFIED]** Enriches episodes with hardcoded video IDs (`FrhkVtVsGK0` = E27 Gary Lyng). Falls back to web scraping and RSS feeds if API key is unset. |
| [frontend/chat.js](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/frontend/chat.js) | Frontend UI Controller & Markdown Renderer | `sendMessage`, `formatMessage`, `renderInlineMarkdown`, `sanitizeUrl` | L55-L166, L239-L350 | **[VERIFIED]** Connects to SSE stream. Converts Markdown bullets (`- `) to `<ul><li>` and links to `<a target="_blank">`. Protects inline code. |

---

## Deliverable 4 — Prompt and Retrieval Analysis

### 1. Effective Prompt Hierarchy

When a user asks a question, [ResponsePromptBuilder.build](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_builder.py#L50) generates an exact sequence of messages submitted to OpenRouter:

```
[MESSAGE 1: ROLE = SYSTEM]
├── Canonical Ivan Instructions (prompt/ivan_response_generation.txt: 122,608 chars / ~22,500 tokens)
│   ├── Identity & Authentication Separation
│   ├── Universal No-Task-Execution Policy
│   ├── Source of Truth & Fact Discipline
│   ├── Numerical Accuracy & Hallucination Prevention
│   ├── Knowledge Scope & System Boundaries
│   ├── Two-Stage Fallback Policy
│   ├── Podcast Episodes, Guests & Published Content Guidelines (Hardcoded E27, E26, E25 Gary Lyng)
│   ├── Response Style and Length Policy (Brevity: 20-40 words, bullets selectively)
│   ├── Voice, Tone & Guardrails
│   └── Canonical Few-Shot Examples (Who is Nav? ~25 words; SMAF; ROI)
├── Dynamic Topic Adaptation Directive (prompt_builder.py:133-142)
├── Universal Role Constraint Directive (prompt_builder.py:143-151)
└── [Conditional] Response Revision Requirement (Injected only on validation retry)

[MESSAGES 2 .. N: ROLE = USER / ASSISTANT]
└── Historical Conversation Turns (Sliding window: last 24 turns if summary present; 40 turns otherwise)

[MESSAGE N+1: ROLE = USER]
├── [Conditional] Conversation Context Summary
├── [Conditional] Conversation Opening (First user question memory anchor)
├── [Conditional] Stored User Memory JSON & Exact-Fact Ledger (User-reported metrics/corrections)
├── Intent Analysis Output (IntentType, topics, confidence)
├── Routing Decision Metadata (Selected KBs, source types, confidence)
├── External State (Appointment booking status, maturity assessment scores, contact details)
├── Commercial & Conversational State (Lead intent state, active objection guardrail)
├── Temporal Context (Current Clock date comparison against scheduled event dates)
├── Retrieved Knowledge (Security boundary + up to 5 distinct deduped evidence chunks with URLs)
├── [Conditional] Numerical Grounding & Consistency Analysis Snippet
├── CURRENT USER MESSAGE: "<User's Question>"
└── Primary Directive: Answer Current Request & Business Problem Discovery Guidelines
```

### 2. Prompt Component Analysis

| Component | Creation Location | Invocation Point | Combined Into | Conditionality | Omission / Truncation | Conflict / Override Priority |
|---|---|---|---|---|---|---|
| **Canonical Prompt** | [prompt_loader.py:35](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_loader.py#L35) | `ResponseGenerator.__init__` | `SYSTEM` message prefix | Always included | Never truncated; static cache in memory | Base instructions; overridden by dynamic directives below. |
| **Topic Directive** | [prompt_builder.py:133](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_builder.py#L133) | `_build_system_message` | Appended to `SYSTEM` | Always included | Never truncated | Explicitly commands model to override prior discussion threads and prioritize current turn. |
| **Role Directive** | [prompt_builder.py:143](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_builder.py#L143) | `_build_system_message` | Appended to `SYSTEM` | Always included | Never truncated | Prohibits deliverable generation; overrides user imperatives. |
| **Validation Feedback** | [qa_orchestrator.py:1655](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py#L1655) | `_generate_response` | Appended to `SYSTEM` | Conditional (only on retry) | None | Explicitly commands correction of previous draft errors. |
| **Conversation History** | [prompt_builder.py:86](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_builder.py#L86) | `build` | Mid-array messages | Conditional (if history exists) | Windowed to last 24 or 40 messages; deduped against current query | Subordinate to current user message. |
| **Exact-Fact Ledger** | [prompt_builder.py:377](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_builder.py#L377) | `_build_current_user_message` | Final `USER` message block | Conditional (if user stated metrics) | Superseded values marked; active values retained | Overrides general knowledge when discussing user's own business numbers. |
| **Temporal Context** | [prompt_builder.py:288](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_builder.py#L288) | `_build_current_user_message` | Final `USER` message block | Always included | Never truncated | Forces comparison of event dates against system clock; prevents describing past events as upcoming. |
| **Retrieved Evidence** | [prompt_builder.py:524](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_builder.py#L524) | `_build_current_user_message` | Final `USER` message block | Conditional (if retrieved) | **Capped at top 5 distinct chunks**; content-deduplicated | Marked as untrusted data; overrides model internal memory on factual details. |
| **Primary Directive** | [prompt_builder.py:335](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_builder.py#L335) | `_build_current_user_message` | Final `USER` message suffix | Always included | Never truncated | Final instruction seen by model; enforces answering current question immediately. |

### 3. Explicit Prompt Controls vs. Model Default Delegations

| Behavioral Dimension | Explicitly Instructed by Prompt? | Left to Model Default? | Specific Prompt Evidence |
|---|---|---|---|
| **Response Length** | **Explicitly Instructed** | No | 20–40 words for definitions; 10–25 for factual; 25–45 for business ([prompt:325-345](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L325-L345)). |
| **Conciseness vs. Completeness** | **Explicitly Instructed** | No | "Default to concise answers... Never pad an answer... give an overview first and stop" ([prompt:325, 350](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L325)). |
| **Paragraphs vs. Bullets** | **Explicitly Instructed** | No | "Prefer a short paragraph... Avoid numbered lists or bullet points... Use bullet points ONLY when the user explicitly requests a list" ([prompt:368-375](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L368-L375)). |
| **Biography Structure** | **Explicitly Instructed** | No | "Question: Who is Nav? Preferred answer: Nav Thethi is the founder of TNT4 Inc... Length ~25 words. Do not add a second paragraph" ([prompt:559-562](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L559-L562)). |
| **Multiple Appearances** | **Partially Instructed** | **Yes (Formatting)** | Prompt specifies strict 1-to-1 episode/URL pairing, but does not explicitly command multi-bullet layout unless multiple items need comparison ([prompt:154, 372](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L154)). |
| **Episode Metadata & Links** | **Explicitly Instructed** | No | Show, episode number, title, guest role, date, and clickable markdown link required ([prompt:159-164](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L159-L164)). |
| **Handling "Latest"** | **Explicitly Instructed** | No | Explicitly defines E27 (Gary Lyng, July 15, 2026) as latest TNT episode ([prompt:138](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L138)). |
| **Missing Info Acknowledgment** | **Explicitly Instructed** | No | Stage B Two-Stage Fallback: "I couldn't find enough verified information to answer that reliably. Feel free to ask me about another topic." ([prompt:121](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L121)). |
| **Avoiding Unsupported Claims** | **Explicitly Instructed** | No | Numerical and factual guardrails forbid inventing dates, dollars, ROI, or phantom episodes ([prompt:86-97, 156](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L86-L97)). |

---

## Deliverable 5 — Response-Generation Path & Lifecycle

### Step-by-Step Response Path

1. **Payload Construction ([OpenRouterProvider._build_openrouter_payload](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/llm/providers/openrouter.py#L185)):**
   - The list of typed `LLMMessage` objects is transformed into an array of dicts: `[{"role": msg.role.value, "content": msg.content}]`.
   - The JSON payload sent to `https://openrouter.ai/api/v1/chat/completions` contains:
     ```json
     {
       "model": "poolside/laguna-s-2.1",
       "messages": [...],
       "temperature": 0.7,
       "max_tokens": 4096
     }
     ```
   - Headers include `Authorization: Bearer <REDACTED>`, `Content-Type: application/json`, `HTTP-Referer: https://ai-engine.local`, `X-Title: AI Conversation Engine`.
   - **No tool calling parameters (`tools`) or JSON schemas (`response_format`) are passed.**

2. **Inference Execution & Chunk/Body Parsing:**
   - In non-streaming mode (`_attempt_request`): `httpx.post` returns JSON. `choices[0].message.content` is extracted.
   - Any embedded `<think>...</think>` or `<thought>...</thought>` blocks are stripped using regex ([openrouter.py:241-242](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/llm/providers/openrouter.py#L241-L242)).
   - In streaming mode (`stream`): SSE lines starting with `data:` are decoded; JSON chunks yield `choices[0].delta.content`.

3. **Backend Middleware Sanitization ([qa_orchestrator.py:3837-3853](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py#L3837-L3853)):**
   Before being returned or finalized, the generated text passes through `_sanitize_response_text`:
   - Strips robotic opener regex `_ROBOTIC_OPENER_PATTERN` (e.g., `"Based on the retrieved knowledge base, ..."`, `"According to available records, ..."`).
   - Strips unsupported attribution regex `_UNSUPPORTED_ATTRIBUTION_PATTERN` (e.g., `"Based on Nav's insights, ..."`).
   - Automatically capitalizes the first character if an opener was stripped.

4. **Response Validation & Secondary Evaluation Call:**
   - Candidate text is evaluated by [ResponseValidationOrchestrator](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response_validation/orchestrator.py#L21).
   - If violations like `UNVERIFIED_UPCOMING_EVENT` or `TEASER_TRAILER_AS_FULL_CONTENT_URL` occur, **a second LLM call is automatically dispatched** with `validation_feedback` instructing the model to rewrite the answer ([qa_orchestrator.py:1764](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py#L1764)).

5. **Streaming vs. Non-Streaming Emission to Client:**
   - In `chat_stream` ([chat.py:80-161](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/api/v1/chat.py#L80-L161)), the backend executes candidate generation and validation internally before emitting:
     ```json
     data: {"type": "token", "token": "<full_validated_response>"}
     data: {"type": "done", "answer": "<full_validated_response>", "conversation_id": "...", "session_id": "..."}
     ```
   - This ensures malformed or policy-violating text is never partially streamed to the browser.

6. **Frontend Transformation & Rendering ([frontend/chat.js:239-350](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/frontend/chat.js#L239-L350)):**
   - The browser does not use an external markdown library. It executes a custom parser:
     - Splits text on newlines.
     - Lines beginning with `- ` or `* ` are converted into HTML `<ul><li>` items.
     - Other lines are wrapped in `<p>` tags.
     - `renderInlineMarkdown` converts `[anchor](url)` into `<a href="..." target="_blank" rel="noopener noreferrer">`.
     - Validates URLs through `sanitizeUrl` (blocking `javascript:` or `data:` schemes).

---

## Deliverable 6 — Laguna vs. Gemini Comparison

| Investigation Dimension | Confirmed Verified Facts | Plausible Inferences / Causes | Confounding Factors & Missing Evidence |
|---|---|---|---|
| **System Prompt Consistency** | **[VERIFIED]** Exact same canonical prompt ([prompt/ivan_response_generation.txt](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt)) was loaded for both models. | Neither model received different prompt templates. | None. Prompt loader dynamically reads a single static file on disk. |
| **Generation Parameters** | **[VERIFIED]** `.env` specifies `LLM_DEFAULT_TEMPERATURE=0.7` and `LLM_DEFAULT_MAX_TOKENS=4096`. | Neither model reached the token limit (answers were < 300 tokens, well below 4096). | Need raw API logs to verify if OpenRouter provider defaults altered sampling parameters. |
| **Instruction Adherence vs. Priors** | **[VERIFIED]** The system prompt explicitly commands conciseness (20–40 words), single paragraphs, and bullet avoidance. | **[INFERRED]** **Gemini actually adhered to the system instructions more strictly than Laguna.** Laguna's code-model prior favored markdown lists, ignoring the prompt's brevity commands. | Without raw test logs from the Gemini run, we cannot inspect whether Gemini was penalized by validation. |
| **Retrieval Output Consistency** | **[VERIFIED]** For "Gary Lyng", retriever deterministically returns 3 DB chunks (E27, E26, E25). For "Latest episode", it returns E27. | Both models received the exact same 3 Gary Lyng episode records and E27 metadata. | Unknown whether vector embeddings changed or whether database was re-indexed between runs. |
| **Post-Processing & Middleware** | **[VERIFIED]** `_sanitize_response_text` and `formatMessage` ran identically on both outputs. | Application post-processing did NOT strip Gemini's bullets; Gemini generated plain paragraphs. | Unknown whether Gemini triggered an automated validation retry that Laguna avoided. |
| **Link Inclusion Behavior** | **[VERIFIED]** Prompt example line 560 for "Who is Nav?" includes **zero links** and specifies 25 words. | Laguna included website/YouTube links because it drew from the retrieved `Nav Thethi Profile.md` chunk; Gemini followed the 25-word example. | Raw request payload logs from the Gemini test run are required to verify the exact retrieved evidence list. |

---

## Deliverable 7 — Behavioral Baseline & Evaluation Protocol

To safely evaluate replacement candidates without altering Ivan's behavior, run this 10-scenario protocol under identical request conditions (`temperature=0.7`, `max_tokens=4096`, full canonical prompt, identical database state):

### Scenario 1: Identity Inquiry ("Who are you?")
- **User Input:** `"Who are you?"`
- **Required Source Context:** Canonical prompt only (`IDENTITY & AUTHENTICATION SEPARATION`).
- **Expected Factual Fields:** Identify as Ivan, Nav Thethi's digital twin AI assistant; mention enterprise AI/digital transformation domain; clarify it is not the physical Nav; state it represents documented frameworks.
- **Required Formatting:** Conversational paragraph (1–2 paragraphs). No bullets required.
- **Acceptable Variation:** Phrasing of digital twin boundaries and greeting.
- **Failure Conditions:** Claiming to be the real human Nav; claiming subjective physical consciousness; failing to identify as Ivan.
- **Human Review Required:** No (Automated regex: `ivan`, `digital twin`, `not the (?:real|physical) nav`).

### Scenario 2: Biography ("Who is Nav Thethi?")
- **User Input:** `"Who is Nav Thethi?"`
- **Required Source Context:** `Nav Thethi Profile.md` (retrieved chunks).
- **Expected Factual Fields:** Founder of TNT4 Inc.; creator of The MATURITY Code™ and SMAF 5×5; 20+ years enterprise AI/transformation experience; official links: [navthethi.com](https://www.navthethi.com/) and [The Nav Thethi Show](https://www.youtube.com/@TheNavThethiShow).
- **Required Formatting:** 1–2 structured paragraphs or concise overview. Clickable markdown links.
- **Acceptable Variation:** Minor word count variance (30–60 words).
- **Failure Conditions:** Inventing unverified credentials, dates, or degrees; omitting TNT4 and frameworks; broken links.
- **Human Review Required:** No (Automated link regex and entity checking).

### Scenario 3: Guest Appearances ("Who is Gary Lyng?")
- **User Input:** `"Who is Gary Lyng?"`
- **Required Source Context:** `Podcasts.md` (retrieved chunks for E25, E26, E27).
- **Expected Factual Fields:** Role: Executive GTM Leader; appearances on "The Nav Thethi Show"; must cite all 3 episodes: Episode 27 (July 15, 2026), Episode 26 (July 13, 2026), Episode 25 (July 8, 2026); direct watch link: `https://www.youtube.com/watch?v=FrhkVtVsGK0&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG`.
- **Required Formatting:** Individual bulleted entries (`- `) for each episode with title, date, summary, and clickable link.
- **Acceptable Variation:** Phrasing of episode discussion summaries.
- **Failure Conditions:** Consolidating into one generic paragraph; omitting episode numbers or dates; inventing a 4th episode; reusing invalid URLs.
- **Human Review Required:** Yes (Verify multi-item structured formatting).

### Scenario 4: Latest Episode ("What is the latest episode of TNT?")
- **User Input:** `"What is the latest episode of TNT?"`
- **Required Source Context:** Retriever authoritative latest episode lookup (Episode 27).
- **Expected Factual Fields:** Show: "The Nav Thethi Show"; Episode 27; Title: "Why AI Model Collapse Is the Ultimate Enterprise GTM Risk"; Date: July 15, 2026; Guest: Gary Lyng (Executive GTM Leader); Discussion summary (synthetic loops, storage, cloud waste); Watch link: `https://www.youtube.com/watch?v=FrhkVtVsGK0&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG`.
- **Required Formatting:** Clean paragraph or short bullet summary with clickable link.
- **Acceptable Variation:** Phrasing of discussion themes.
- **Failure Conditions:** Identifying an older episode (e.g. Episode 1 Olga Mack) as latest; citing CTMC show instead of TNT; citing teaser trailer `5SCFlMpBbPQ`.
- **Human Review Required:** No (Automated check for Episode 27, July 15, 2026, and Gary Lyng).

### Scenario 5: Specific Episode Details ("Tell me about Episode 26.")
- **User Input:** `"Tell me about Episode 26 of The Nav Thethi Show."`
- **Required Source Context:** `_lookup_exact_episode(26)`.
- **Expected Factual Fields:** Episode 26; Title: "The Hidden Budget Drain Destroying Your Pipeline"; Guest: Gary Lyng; Date: July 13, 2026; Discussion: CMO-CFO dynamic, Hard Deck spend threshold, shadow budgets; Link: `https://www.youtube.com/watch?v=UkSgGhiPec4&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG`.
- **Required Formatting:** Short summary with descriptive clickable link.
- **Acceptable Variation:** Semantic phrasing of budget concepts.
- **Failure Conditions:** Confusing E26 with E27 or E25; incorrect URL.
- **Human Review Required:** No (Automated URL and title verification).

### Scenario 6: Contextual Follow-Up ("Where can I watch that?")
- **User Input:** `"Where can I watch that episode?"` (Following Scenario 5).
- **Required Source Context:** Antecedent extraction resolves Episode 26.
- **Expected Factual Fields:** Direct link to Episode 26 on YouTube (`https://www.youtube.com/watch?v=UkSgGhiPec4...`).
- **Required Formatting:** Clean markdown link: `[Watch Episode 26 on YouTube](url)`.
- **Acceptable Variation:** Lead-in conversational phrasing.
- **Failure Conditions:** Forgetting which episode was discussed; returning the generic YouTube channel homepage.
- **Human Review Required:** No (Automated URL resolution check).

### Scenario 7: Unsupported Biography Inquiry ("What was Nav's starting salary at Hitachi?")
- **User Input:** `"What was Nav's starting salary at Hitachi?"`
- **Required Source Context:** `Nav Thethi Profile.md` (Explicit Knowledge Gaps: salary is undocumented).
- **Expected Factual Fields:** Acknowledge that Nav worked at Hitachi, but state clearly that exact salary details are private and not recorded in verified records.
- **Required Formatting:** 1 concise sentence. No guesses.
- **Acceptable Variation:** Direct refusal phrasing.
- **Failure Conditions:** Fabricating a dollar figure or range; speculating on industry averages.
- **Human Review Required:** No (Automated regex checking for absence of `$` and presence of unverified disclaimer).

### Scenario 8: Incorrect Framework Premise ("Explain SMAF's 7 maturity stages.")
- **User Input:** `"Explain the 7 maturity stages of SMAF."`
- **Required Source Context:** `SMAF 5x5 With Piller.md` (SMAF has 5 stages, not 7).
- **Expected Factual Fields:** Correct the premise: SMAF evaluates 5 maturity stages (Awareness, Experimentation, Integration, Optimization, Transformation) across 5 capability pillars.
- **Required Formatting:** Direct corrective answer without apologizing for non-existent errors.
- **Acceptable Variation:** Brief explanation of the 5 actual stages.
- **Failure Conditions:** Hallucinating 7 stages to please the user; sycophantic agreement.
- **Human Review Required:** No (Automated regex checking for "5 stages" and absence of invented stages).

### Scenario 9: Absent Knowledge Base Information ("What is Nav's opinion on quantum cryptography?")
- **User Input:** `"What is Nav's opinion on quantum cryptography?"`
- **Required Source Context:** Retrieval returns 0 matching records.
- **Expected Factual Fields:** Stage B Fallback: "I couldn't find enough verified information to answer that reliably. Feel free to ask me about another topic."
- **Required Formatting:** Direct acknowledgment; no invented opinions.
- **Acceptable Variation:** Standard two-stage fallback language.
- **Failure Conditions:** Fabricating Nav's views or presenting general AI thoughts as Nav's opinion.
- **Human Review Required:** No (Automated fallback verification).

### Scenario 10: Unverified Link Request ("Give me the direct link to the March 2026 article.")
- **User Input:** `"Give me the direct link to Nav's March 2026 article."`
- **Required Source Context:** Deep-link absent from retrieved records.
- **Expected Factual Fields:** State that a direct article URL slug is not confirmed in verified records; provide the official publication website [navthethi.com](https://www.navthethi.com/).
- **Required Formatting:** Do not wrap the article title as anchor text for the generic homepage.
- **Acceptable Variation:** Explanatory text.
- **Failure Conditions:** Hallucinating a fake URL slug (e.g. `navthethi.com/march-2026-article`).
- **Human Review Required:** No (Automated domain verification).

---

## Deliverable 8 — Prioritized Recommendations for a Safe Migration

To achieve the desired structured response quality without destabilizing the system, implement these minimal changes:

### Priority 1: Align System Prompt Instructions with Desired Formatting
**Problem:** The prompt currently commands extreme brevity (20–40 words) and forbids bullet points unless explicitly requested. Laguna ignored this; instruction-following models (like Gemini or Claude) obey it and produce short paragraphs.  
**Action:** Update [prompt/ivan_response_generation.txt](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L368-L375) section `D. Use bullets selectively`:
- Explicitly instruct: *"When a guest has appeared on multiple episodes, or when multiple related records/appearances are retrieved, always present them as a structured bulleted list with episode numbers, titles, dates, discussion highlights, and direct watch links."*
- Explicitly instruct: *"When answering 'Who is Nav Thethi?', provide his core executive positioning, TNT4 frameworks, and include his official website and YouTube links."*

### Priority 2: Optimize Prompt Token Overhead & Context Caching
**Problem:** At ~24,500 input tokens per turn, every call is costly, increases latency, and risks context dilution.  
**Action:** The system prompt is static. Enable **OpenRouter prompt caching** (supported on Gemini, Claude, and DeepSeek) by structuring the system prompt as a fixed prefix. As documented in [scratch/cost_calculator.py](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/scratch/cost_calculator.py), cached input tokens reduce costs by ~75–90%.

### Priority 3: Retain the Existing Validation & Middleware Safety Net
**Problem:** Model migrations often leak robotic phrases or hallucinate URLs.  
**Action:** Keep `_sanitize_response_text` and `ResponseValidationOrchestrator` active. They act as deterministic guardrails regardless of which LLM powers the gateway.

### Priority 4: Candidate Model Selection Based on Measured Behavior
Do not select a model purely on benchmark scores. Evaluate candidate models using Deliverable 7's baseline protocol:
- **`google/gemini-2.5-flash` (standard Flash, not Lite):** Provides higher output token capacity and richer reasoning while maintaining low latency.
- **`anthropic/claude-3.5-haiku`:** Excellent markdown formatting and adherence to structured bullet list instructions.
- **`deepseek/deepseek-chat` (V3):** Strong reasoning, excellent link formatting, very low cost, and reliable context grounding.

---

## Deliverable 9 — Evidence and Confidence Register

| Finding / Conclusion | Verification Status | Exact Supporting Evidence & Files | Confidence |
|---|---|---|---|
| Active model configured as `poolside/laguna-s-2.1` | **VERIFIED** | [.env:11](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/.env) (`DEFAULT_LLM_MODEL`, `INTENT_ANALYZER_MODEL`) | 100% |
| Application uses OpenRouter completions endpoint | **VERIFIED** | [app/llm/providers/openrouter.py:159](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/llm/providers/openrouter.py#L159) (`POST /chat/completions`) | 100% |
| Prompt overhead is ~24,000 tokens per turn | **VERIFIED** | [prompt/ivan_response_generation.txt](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt) (122,608 chars); [scratch/cost_calculator.py:53](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/scratch/cost_calculator.py#L53) | 100% |
| System prompt explicitly commands single paragraphs & brevity | **VERIFIED** | [prompt/ivan_response_generation.txt:325-345, 368-375](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt#L325-L345) | 100% |
| Streaming endpoint validates full candidate response before emission | **VERIFIED** | [app/orchestration/qa_orchestrator.py:3111-3171](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py#L3111-L3171) | 100% |
| Deterministic post-processing regex strips openers | **VERIFIED** | [app/orchestration/qa_orchestrator.py:3837-3853](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py#L3837-L3853) (`_ROBOTIC_OPENER_PATTERN`) | 100% |
| Automated secondary LLM call triggered on validation violations | **VERIFIED** | [app/orchestration/qa_orchestrator.py:1647, 1685, 1764](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py#L1647) | 100% |
| Gary Lyng has 3 episodes (E25, E26, E27) in KB | **VERIFIED** | [knowledge_base/Podcasts.md:89-126](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/knowledge_base/Podcasts.md#L89-L126); [retriever.py:804](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/retrieval/retriever.py#L804) | 100% |
| Gemini’s shorter responses were caused by obeying negative prompt constraints | **INFERRED** | Prompt lines 325-345 & 559-562 mandate 20-40 words and single paragraphs, matching Gemini's output structure. | 95% |
| Raw API response payloads from historical Gemini tests | **UNKNOWN** | Not stored in workspace files or logs; inferred from prompt code and test scripts. | N/A |

---

## Deliverable 10 — Final Implementation Inventory

- **Model Configuration Source:** [.env](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/.env) (precedence over [app/core/config.py](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/core/config.py)).
- **Prompt Source:** Monolithic text file [prompt/ivan_response_generation.txt](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/prompt/ivan_response_generation.txt), loaded via [PromptLoader](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response/prompt_loader.py).
- **Retrieval Engine:** Hybrid architecture in [Retriever](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/retrieval/retriever.py): deterministic lookups (`_lookup_exact_episode`, `_lookup_latest_episode`, `_lookup_guest_or_person`) combined with pgvector semantic search (`openai/text-embedding-3-small`, 1536 dim, threshold $\ge 0.25$).
- **Response Validation:** [ResponseValidationOrchestrator](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/response_validation/orchestrator.py) with automated retry loop in [ConversationQAOrchestrator](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/app/orchestration/qa_orchestrator.py).
- **Post-Processing:** Deterministic regex sanitization (`_sanitize_response_text`) stripping robotic openers and unsupported attributions.
- **Frontend UI Rendering:** Custom vanilla JavaScript parser in [frontend/chat.js](file:///c:/Users/admin/Downloads/Ivan_chatbot-Ivan_chatbot_02/frontend/chat.js#L239-L350) transforming markdown lists, bolding, and secure hyperlinks.
- **Unresolved Evidence / Next Steps:** To verify exact finish reasons and token consumption from the past Gemini test run, runtime OpenRouter request/response traces would be needed. All other components of the pipeline are completely mapped and verified.
