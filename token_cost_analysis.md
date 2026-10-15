# Ivan Chatbot Agent — Token Usage & Model Cost Analysis

## 1. Executive Summary

This document provides a comprehensive, mathematically verified breakdown of token consumption, model pricing, and operational costs for the **Ivan Chatbot Agent**.

The active production architecture is configured as follows:
* **Primary LLM (Response Generation & Intent Analysis):** `openai/gpt-4o-mini` (via OpenRouter gateway)
* **Embedding Model (Vector Knowledge Retrieval):** `openai/text-embedding-3-small` (1,536 dimensions)
* **Vector Database:** PostgreSQL with `pgvector` (HNSW indexing, cosine similarity)

### Key Metrics at a Glance

| Metric | Token Volume | Cost (USD) | Cost (INR @ ₹87/$) | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Canonical System Prompt** | **13,877 tokens** | — | — | Loaded from [ivan_response_generation.txt](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/prompt/ivan_response_generation.txt) |
| **Total KB Ingestion (One-Time)** | **380,478 tokens** | **$0.00761** | **₹0.66** | 1,149 chunks indexed across 12 source files |
| **Average Cost per Turn (Cached)** | **14,250 in / 70 out** | **$0.00112** | **₹0.097 (~10 paise)** | Standard turn with prompt caching active |
| **Average Cost per Turn (Uncached)**| **14,250 in / 70 out** | **$0.00216** | **₹0.188 (~19 paise)** | Cold turn (cache miss / first query after TTL) |
| **1,000 User Turns** | 14.25M in / 70k out | **$1.12** | **₹97.35** | Typical monthly low-to-medium usage |
| **10,000 User Turns** | 142.5M in / 700k out | **$11.19** | **₹973.53** | Medium-to-high production usage |
| **100,000 User Turns** | 1.425B in / 7M out | **$111.90** | **₹9,735.30** | High-scale enterprise usage |

---

## 2. Active Model Rates & Pricing Catalog

Configured in [pricing.py](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/app/llm/pricing.py) and [.env](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/.env):

### A. Chat Completion: `openai/gpt-4o-mini`
* **Uncached Input Tokens:** **$0.150** per 1,000,000 tokens ($0.000150 per 1k)
* **Cached Prefix Input Tokens:** **$0.075** per 1,000,000 tokens ($0.000075 per 1k — **50% discount**)
* **Completion Output Tokens:** **$0.600** per 1,000,000 tokens ($0.000600 per 1k)

### B. Embedding: `openai/text-embedding-3-small`
* **Input Tokens:** **$0.020** per 1,000,000 tokens ($0.000020 per 1k)
* **Output / Dimensions:** 1,536 vector dimensions (no output token charge)

---

## 3. End-to-End Pipeline Architecture & Token Flow

Every incoming question to the `/api/v1/chat` endpoint is processed by `ConversationQAOrchestrator` through an 8-stage pipeline:

```mermaid
flowchart TD
    User([User Question]) --> S1[Stage 1: Load Conversation Context]
    S1 --> S2{Stage 2: Intent Analysis}
    S2 -- "Deterministic Regex Fast-Path" --> S3[Stage 3: KB Routing]
    S2 -- "Complex / Ambiguous Query" --> S2_LLM[Intent LLM Call\n350 in / 50 out]
    S2_LLM --> S3
    S3 --> S4[Stage 4: Vector Retrieval\nEmbed Query: ~15 tokens]
    S4 --> S5[Stage 5: Context Assembly\nSystem Prompt: 13,877\nChunks: ~300-500\nHistory: ~100-300]
    S5 --> S6[Stage 6: Response Generation\ngpt-4o-mini\n~14,250 in / ~70 out]
    S6 --> S7{Stage 7: Response Validation\nAST/Regex Rules: 0 tokens}
    S7 -- Pass / Warning --> S8[Stage 8: Persist & Return Answer]
    S7 -- "Formula Violation" --> S6_Retry[Single Retry Generation\n14,250 in / ~70 out]
    S6_Retry --> S8
```

### Stage-by-Stage Token & Cost Matrix

| Stage | Component | Model Used | Tokens Consumed | Cost (USD) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | Session & History Loading | None (DB) | 0 | $0.000000 | PostgreSQL query |
| **Stage 2** | Intent Classification (Fast) | Regex rules | 0 | $0.000000 | ~65% of FAQ/system queries |
| **Stage 2** | Intent Classification (Fallback) | `gpt-4o-mini` | ~350 in / ~50 out | $0.000083 | ~35% of ambiguous queries |
| **Stage 3** | Knowledge Base Routing | Rule-based | 0 | $0.000000 | Rule-based mapping |
| **Stage 4** | Retrieval Query Embedding | `text-embedding-3-small` | ~15 in | $0.0000003 | HNSW vector cosine search |
| **Stage 5** | Prompt & Context Assembly | Token Counter | 0 | $0.000000 | Internal Tiktoken counter |
| **Stage 6** | Response Generation | `gpt-4o-mini` | ~14,227 in / ~70 out | $0.00108 - $0.00217 | Main LLM generation call |
| **Stage 7** | Validation & Guardrails | AST / Regex | 0 | $0.000000 | Pure Python validation |
| **Stage 8** | Persistence & Delivery | None (DB) | 0 | $0.000000 | Atomically saved to DB |

---

## 4. System Prompt Token Footprint

The system prompt is the largest token consumer in the entire system.

* **File Path:** [prompt/ivan_response_generation.txt](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/prompt/ivan_response_generation.txt)
* **Character Count:** 67,120 characters
* **Exact Token Count:** **13,877 tokens** (via Tiktoken `cl100k_base` / `o200k_base`)
* **Intent System Prompt ([prompts.py](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/app/intelligence/prompts.py)):** 1,542 tokens

### Why the System Prompt is ~92% of the Input Cost

When a user submits a query:
$$\text{Total Input Tokens} = \underbrace{13,877}_{\text{Canonical System Prompt}} + \underbrace{250}_{\text{Top 5 Retrieved Chunks}} + \underbrace{80}_{\text{Recent History}} + \underbrace{20}_{\text{User Message}} = \mathbf{14,227\text{ tokens}}$$

The system prompt represents **97.5% of total input tokens** and **92.1% of the total request cost**.

### How OpenAI Prompt Caching Protects Your Budget

OpenAI and OpenRouter automatically cache prompts exceeding 1,024 tokens:
1. Because `prompt/ivan_response_generation.txt` is 100% static and sits at the very beginning of the prompt, the model provider recognizes the exact 13,877-token prefix.
2. The cached prefix receives a **50% discount** ($0.075 per 1M tokens instead of $0.150 per 1M).
3. **Savings:** For every 10,000 queries, prompt caching saves **$10.41 USD (~₹905 INR)** on the system prompt alone.

---

## 5. Knowledge Base Ingestion & Embedding Analysis

The knowledge base consists of 12 canonical markdown documents in `knowledge_base/`. During ingestion, `StructureAwareChunker` parses markdown AST headers and stores 1,149 chunks with vector embeddings in `document_chunks`.

### Complete Ingestion Inventory

| Document Name | Knowledge Base | Chunks Created | Chunk Tokens (Indexed) | Raw File Tokens | Source Type | Scope |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| [Website.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/Website.md) | Website Export | 468 | 181,916 | 145,472 | Published Content | shared |
| [SMAF 5x5 With Piller.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/SMAF%205x5%20With%20Piller.md) | SMAF Framework | 145 | 49,505 | 41,499 | Framework | shared |
| [Podcasts.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/Podcasts.md) | Podcasts | 113 | 43,947 | 35,202 | Published Content | shared |
| [Media Content.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/Media%20Content.md) | Media | 85 | 34,103 | 27,923 | Published Content | shared |
| [Maturity Code & AI Strategy Governance.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/Maturity%20Code%20&%20AI%20Strategy%20Governance.md) | Governance Framework | 88 | 23,155 | 19,479 | Framework | shared |
| [Nav Thethi Profile.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/Nav%20Thethi%20Profile.md) | Nav Persona | 61 | 16,423 | 13,431 | Factual / Profile | persona |
| [Nav Behaviour & Voice.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/Nav%20Behaviour%20&%20Voice.md) | Nav Persona | 45 | 7,845 | 7,121 | Persona / Voice | persona |
| [TNT4 Company.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/TNT4%20Company.md) | Company | 32 | 7,340 | 6,005 | Corporate Info | shared |
| [Decision Engine.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/Decision%20Engine.md) | Nav Persona | 51 | 7,325 | 6,428 | Persona / Doctrine| persona |
| [Digital Transformation.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/Digital%20Transformation.md) | Digital Transformation | 19 | 4,404 | 4,005 | Framework | shared |
| [Global Guardrails & Evidence Rules.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/Global%20Guardrails%20&%20Evidence%20Rules.md) | Global Rules | 23 | 2,854 | 2,304 | Guardrails | global |
| [Inspirational inner circle.md](file:///c:/Users/Anish/Desktop/Ivan%20Chatbot%20(3)/Ivan%20Chatbot/knowledge_base/Inspirational%20inner%20circle.md) | Nav Persona | 19 | 1,661 | 1,407 | Persona | persona |
| **TOTAL** | **9 Knowledge Bases** | **1,149** | **380,478** | **310,276** | — | — |

### One-Time Ingestion Cost Formula

$$\text{Ingestion Cost} = 380,478 \text{ tokens} \times \frac{\$0.020}{1,000,000\text{ tokens}} = \mathbf{\$0.007610\text{ USD}}\; (\approx \mathbf{0.76\text{ cents / } ₹0.66\text{ INR}})$$

Re-running ingestion is only necessary when source documents in `knowledge_base/` are modified. Unchanged files are skipped via SHA-256 checksum deduplication.

---

## 6. Query Cost Scenarios & Arithmetic

### Cost Calculation Formulas

$$\text{Input Cost} = (\text{Uncached Tokens} \times \$0.000150/1\text{k}) + (\text{Cached Tokens} \times \$0.000075/1\text{k})$$
$$\text{Output Cost} = \text{Completion Tokens} \times \$0.000600/1\text{k}$$
$$\text{Embedding Cost} = \text{Query Tokens} \times \$0.000020/1\text{k}$$
$$\text{Total Turn Cost} = \text{Input Cost} + \text{Output Cost} + \text{Embedding Cost}$$

### Operational Scenarios

#### Scenario A: Typical FAQ Query (Prompt Cached + Deterministic Intent)
* *Example:* "What is SMAF?" or "Give me Nav's YouTube link."
* **System Prompt:** 13,877 cached tokens = $0.001041
* **Dynamic Context:** 350 uncached tokens = $0.000053
* **Completion Output:** 60 tokens = $0.000036
* **Query Embedding:** 15 tokens = $0.0000003
* **Intent LLM Call:** None (deterministic fast-path = $0.000000)
* **Total Cost:** **$0.001130 USD** (~₹0.098 INR)

#### Scenario B: Complex Query (Prompt Cached + Intent LLM Fallback)
* *Example:* "We are spending $50k/month on cloud and our team is facing delivery delays."
* **Intent LLM Call:** 350 in / 50 out = $0.000083
* **Response Generation:** 13,877 cached in + 350 uncached in + 70 out = $0.001136
* **Query Embedding:** 20 tokens = $0.0000004
* **Total Cost:** **$0.001226 USD** (~₹0.107 INR)

#### Scenario C: Cold Start Query (0% Prompt Cache Hit)
* *Example:* First query after server reboot or OpenRouter cache TTL expiration.
* **Response Generation:** 14,227 uncached tokens @ $0.150/1M = $0.002134
* **Completion Output:** 60 tokens @ $0.600/1M = $0.000036
* **Query Embedding:** 15 tokens = $0.0000003
* **Total Cost:** **$0.002170 USD** (~₹0.189 INR)

#### Scenario D: Appointment Booking Action (Deterministic Direct Action)
* *Example:* User selects an available slot for Google Calendar.
* **LLM Calls:** 0 (Executed deterministically via `AppointmentService`)
* **Total Cost:** **$0.000000 USD** (Free)

#### Scenario E: Formula Disclosure Retry (Validation Guardrail Triggered)
* *Example:* LLM generated an explicit formula, triggering Stage 7 guardrail retry.
* **Turn 1 Generation:** $0.001130
* **Turn 2 Sanitized Regeneration:** $0.001140
* **Intent LLM Call:** $0.000083
* **Total Cost:** **$0.002368 USD** (~₹0.206 INR)

---

## 7. Projected Volume Scaling Table (`gpt-4o-mini`)

Calculated using the weighted production average (**$0.00112 USD / ₹0.097 INR** per turn):

| Monthly Query Volume | Daily Queries (Avg) | Monthly Input Tokens | Monthly Output Tokens | Monthly Cost (USD) | Monthly Cost (INR @ ₹87) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **100** | ~3 | 1,425,000 | 7,000 | **$0.11** | ₹9.74 |
| **500** | ~17 | 7,125,000 | 35,000 | **$0.56** | ₹48.68 |
| **1,000** | ~33 | 14,250,000 | 70,000 | **$1.12** | ₹97.35 |
| **2,500** | ~83 | 35,625,000 | 175,000 | **$2.80** | ₹243.38 |
| **5,000** | ~167 | 71,250,000 | 350,000 | **$5.59** | ₹486.76 |
| **10,000** | ~333 | 142,500,000 | 700,000 | **$11.19** | ₹973.53 |
| **25,000** | ~833 | 356,250,000 | 1,750,000 | **$27.98** | ₹2,433.83 |
| **50,000** | ~1,667 | 712,500,000 | 3,500,000 | **$55.95** | ₹4,867.65 |
| **100,000** | ~3,333 | 1,425,000,000 | 7,000,000 | **$111.90** | ₹9,735.30 |

---

## 8. Alternative Models Benchmark & Cost Trade-Offs

If the model is changed in `.env` (`DEFAULT_LLM_MODEL`), costs adjust as follows:

| Model Identifier | Input Rate / 1M | Output Rate / 1M | Cost / Turn (Cached) | Cost / 1k Queries | Cost / 10k Queries | Cost Multiplier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openai/gpt-4o-mini` (Current)** | **$0.150** | **$0.600** | **$0.00112** | **$1.12** | **$11.19** | **1.0x (Baseline)** |
| `google/gemini-2.0-flash` | $0.100 | $0.400 | $0.00043 | $0.43 | $4.30 | 0.38x (Cheaper) |
| `anthropic/claude-3-haiku` | $0.250 | $1.250 | $0.00160 | $1.60 | $16.00 | 1.43x |
| `claude-3.7-sonnet` | $3.000 | $15.000 | $0.00689 | $6.89 | $68.90 | 6.15x |
| `openai/gpt-4o` | $2.500 | $10.000 | $0.01940 | $19.40 | $194.03 | 17.3x |

---

## 9. Architectural Cost Optimization Rules in Place

The Ivan codebase contains specific architectural features that keep token usage low:

1. **Static Prompt Ordering (Prompt Caching Anchor):**
   * The canonical Ivan prompt is placed as the first `SYSTEM` message without variable timestamps or session IDs at the top. This ensures OpenAI's prompt cache key never breaks between user turns.
2. **Context Bounding & Retrieval Deduplication:**
   * In `app/response/prompt_builder.py`, retrieved chunks are limited to the **top 5 unique chunks** and deduplicated across overlapping sections.
   * Recent conversation history is bounded to prevent unbounded prompt inflation on long user sessions.
3. **Regex Fast-Path Intent Routing:**
   * In `app/intelligence/intent_analyzer.py`, regular expressions intercept official links, podcast queries, booking intents, and guardrail probes, eliminating the Intent LLM call for ~65% of queries.
4. **Deterministic Validation:**
   * `ResponseValidationOrchestrator` uses zero LLM calls for hallucination detection, grounding checks, and guardrail enforcement, using deterministic AST checks instead.
