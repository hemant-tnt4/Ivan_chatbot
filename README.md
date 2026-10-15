# Ivan — Executive AI Conversation Engine

<div align="center">

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.142-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

**Ivan is a production-grade, GoHighLevel-class AI Conversation Engine built for enterprise strategy, lead qualification, and automated sales & support — powered by RAG, vector search, and a multi-channel multi-bot architecture.**

[Quick Start](#-quick-start) · [API Reference](#-api-reference) · [Features](#-features) · [Architecture](#-architecture)

</div>

---

## Table of Contents

1. [Overview](#overview)
2. [Features](#-features)
3. [Tech Stack](#-tech-stack)
4. [Project Structure](#-project-structure)
5. [Quick Start](#-quick-start)
6. [Configuration](#-configuration)
7. [API Reference](#-api-reference)
8. [Web Crawler & Knowledge Base](#-web-crawler--knowledge-base)
9. [GHL Conversation AI Suite](#-ghl-conversation-ai-suite)
10. [Running Tests](#-running-tests)
11. [Deployment](#-deployment)

---

## Overview

Ivan is an **enterprise-grade AI conversational assistant** designed around the principles of Nav Thethi's AI Strategy, SMAF 5x5 Framework, and Digital Transformation Governance. It operates as a complete GHL Conversation AI-compatible system with:

- **Retrieval-Augmented Generation (RAG)** — all answers grounded in a verified knowledge base
- **Multi-channel messaging** — Webchat, SMS, WhatsApp, Email, Instagram, Facebook
- **Lead capture & BANT qualification** — real-time contact extraction and scoring
- **Appointment booking & calendar management** — natural language scheduling
- **Conversation flows with conditional logic** — guided sales & support journeys
- **Human agent handoff** — automatic sentiment escalation
- **Web crawler** — ingest any website into the knowledge base on demand

---

## ✨ Features

### 🤖 Conversational AI Core
| Feature | Description |
|:---|:---|
| **24/7 AI-Powered Conversations** | Always-on AI responds instantly, day or night, across all channels |
| **Auto-Pilot Mode** | AI sends replies directly without human intervention |
| **Suggestive Mode** | AI generates draft responses for human agent review and approval before sending |
| **Response Timing Controls** | Configurable simulated typing delays (0–10 seconds) for natural interaction feel |
| **Business Hours Controls** | Configurable operating hours with automated out-of-hours message |
| **Fallback Messages** | Graceful responses when confidence is low or topic is outside KB scope |

---

### 📡 Multi-Channel Messaging
| Feature | Description |
|:---|:---|
| **Webchat** | Standard API and browser embedded chat |
| **SMS (Twilio)** | Adapted messaging with length limits, no markdown |
| **WhatsApp** | WhatsApp-compliant formatting (`*bold*`, `_italic_`) |
| **Email** | Full-text professional formatted replies |
| **Facebook Messenger** | Stripped-down mobile optimized replies |
| **Instagram DM** | Concise social-media friendly messages |
| **API / Webhook** | Generic inbound webhook receiver compatible with Zapier, GHL, Make |

---

### 🎯 Lead Qualification & Data Collection
| Feature | Description |
|:---|:---|
| **Automated Lead Responses** | Immediately acknowledges and engages every inbound lead |
| **BANT Qualification** | Scores leads 0-100 on Budget, Authority, Need, and Timeline |
| **NLP Data Extraction** | Extracts Name, Email, Phone, Company, Budget, and Timeline from free-text messages |
| **Custom Fields** | Attach any structured business data to leads (CRM Stage, Tech Stack, etc.) |
| **Qualification Status** | Automatically progresses lead: `Unqualified → Prospect → Warm → Hot → Qualified` |
| **Lead Tagging** | Supports custom CRM-style tag assignment |

---

### 📅 Appointment Booking & Calendar
| Feature | Description |
|:---|:---|
| **Appointment Booking** | Books calls from natural language ("tomorrow at 3pm", "Friday at 10am") |
| **Appointment Rescheduling** | Customer can request new time; old slot is automatically freed |
| **Appointment Cancellation** | Instantly cancels and frees calendar slot |
| **Slot Availability** | Returns next available 5-day rolling calendar |
| **Calendar Integration** | Named calendar support with conflict prevention |
| **Automated Confirmation** | Sends formatted confirmation message upon booking |

---

### 🔄 Conversation Flow Builder
| Feature | Description |
|:---|:---|
| **Visual-Style Node Graph** | Define steps: Greeting → Qualification → FAQ → Booking → Follow-Up |
| **Conditional Branching** | Route leads to different steps based on qualification score, budget, or custom fields |
| **Step Types** | Greeting, Question, Qualification, FAQ, Booking, Handoff, Follow-up, Custom |
| **Per-Lead State Tracking** | Each conversation independently tracks its current flow position |
| **Workflow Integration** | Events dispatched via webhooks on each key transition |

---

### 👥 Human Agent Handoff
| Feature | Description |
|:---|:---|
| **Sentiment Detection** | Detects frustration keywords and escalates proactively |
| **Trigger Phrases** | Configurable list: "speak to a human", "real person", "manager", "complaint" |
| **AI Pause** | Silences AI replies immediately when handoff is triggered |
| **Agent Resume API** | Human agents can unlock AI responses via `POST /api/v1/ghl/handoff/resume` |
| **Handoff Status Tracking** | States: `none`, `requested`, `pending_agent`, `resolved` |

---

### 🤖 Multiple AI Bot Configurations
| Bot | Voice | Purpose |
|:---|:---|:---|
| **Ivan Executive AI** (`default`) | Consultative | Enterprise Strategy & Governance |
| **Apex Sales AI** (`sales_bot`) | Authoritative | Lead Qualification & High-Ticket Booking |
| **Resolution Support AI** (`support_bot`) | Empathetic | 24/7 Customer Support & FAQ Resolution |
| **Custom Bot** | Any Tone | Configure any name, instructions, and channel mix |

---

### 🎨 Custom AI Instructions & Brand Voice
| Voice Tone | Style |
|:---|:---|
| `consultative` | Strategic, insightful, diagnostic — asks powerful questions |
| `professional` | Clear, efficient, factual — business-focused |
| `friendly` | Warm, engaging, enthusiastic — approachable |
| `casual` | Modern, natural, concise — no corporate jargon |
| `authoritative` | High-conviction, expert-led, assertive |
| `empathetic` | Supportive, patient, validating |
| `witty` | Sharp, clever, memorable |

---

### 🌐 Web Crawler & Knowledge Base Training
| Feature | Description |
|:---|:---|
| **Website Content Training** | Crawl any website and ingest content into the knowledge base |
| **Recursive Link Discovery** | Configurable depth: crawl seed URLs only or follow internal links |
| **Smart HTML Cleaning** | Removes ads, navbars, cookie banners, popups, scripts, footers |
| **Semantic Markdown Conversion** | Converts headings, lists, tables, blockquotes, and code to clean Markdown |
| **Duplicate Prevention** | Appending mode detects and skips already-ingested URLs |
| **Knowledge Base Formats** | Writes canonical Markdown entries compatible with RAG ingestion pipeline |
| **Auto Vector Ingestion** | Optionally chunks, embeds, and stores content in pgvector automatically |
| **Batch URL Support** | Crawl URLs from command line or `.txt` file |

---

### 📚 Knowledge Base & RAG
| Feature | Description |
|:---|:---|
| **Multi-Source Knowledge** | Strategy Frameworks, Company Content, Podcasts, Website, Governance Docs |
| **Vector Similarity Search** | OpenAI `text-embedding-3-small` embeddings stored in pgvector |
| **Scoped Retrieval** | Global (rules), Shared (public content), Persona (Ivan/Nav-specific) |
| **Idempotent Ingestion** | SHA-256 checksum prevents duplicate re-processing |
| **Structure-Aware Chunking** | Heading lineage prepended to each chunk for rich contextual retrieval |
| **Source Type Classification** | GLOBAL_RULES, BEHAVIOR, FACTUAL, FRAMEWORK, PUBLISHED_CONTENT, SPECIAL_CONTEXT |

---

### 🔗 Workflow Integration & Follow-Ups
| Feature | Description |
|:---|:---|
| **Outbound Webhooks** | Fire webhook events to GHL, Zapier, Make, n8n on key conversation events |
| **Events Supported** | `appointment_booked`, `appointment_rescheduled`, `appointment_cancelled`, `handoff_triggered` |
| **Automated Lead Follow-Ups** | Personalized follow-up message templates for warm, hot, and cold leads |
| **Workflow Scheduling** | Enqueue follow-up actions for silent or inactive leads |

---

### 🎙️ Multimodal Understanding
| Feature | Description |
|:---|:---|
| **Voice/Audio Messages** | Base64-encoded audio transcribed to text before AI processing |
| **Image Understanding** | Image URL attachments converted to vision-compatible multimodal context (GPT-4o / OpenRouter) |

---

### 📊 Analytics, Summaries & Audit Logs
| Feature | Description |
|:---|:---|
| **AI Activity Logs** | Timestamp, channel, intent, tokens, latency, handoff flag per message |
| **Conversation Summaries** | Structured CRM summaries: key points, sentiment, action items, lead score |
| **Sentiment Analysis** | Positive/Neutral/Negative detection per conversation |
| **Dashboard Metrics** | Total messages, unique senders, channel distribution, average latency |
| **Bot Activity History** | Per-bot message tracking with flow step audit trail |

---

### 🧪 Bot Testing Sandbox
| Feature | Description |
|:---|:---|
| **Pre-Launch Testing** | `POST /api/v1/ghl/test-bot` simulates full bot behavior before going live |
| **Isolated Sandbox Sessions** | Test without affecting real lead data or production conversations |
| **Multi-Bot Testing** | Switch `bot_id` to test any configured bot persona |

---

### 🔒 Security & Quality Controls
| Feature | Description |
|:---|:---|
| **Response Validation** | Multi-layer validation pipeline rejects hallucinated or policy-violating responses |
| **Global Guardrails** | Configurable global rules enforced on all bot responses |
| **Evidence-Based Answers** | Responses grounded in retrieved knowledge base chunks |
| **Execution Policy Metadata** | Every response includes intent, routing, and evidence count metadata |

---

## 🔧 Tech Stack

| Layer | Technology |
|:---|:---|
| **Runtime** | Python 3.13 |
| **API Framework** | FastAPI 0.142 + Uvicorn |
| **Database** | PostgreSQL 16 + pgvector (vector similarity search) |
| **ORM** | SQLAlchemy 2.1 (async) + Alembic (migrations) |
| **LLM Provider** | OpenRouter (`openai/gpt-4o-mini`, `openrouter/free`, etc.) |
| **Embeddings** | OpenAI `text-embedding-3-small` (1536 dimensions) |
| **Web Scraping** | httpx + BeautifulSoup4 |
| **Markdown Parsing** | Mistune v3 (AST parser) |
| **Tokenizer** | tiktoken |
| **Validation** | Pydantic v2 + pydantic-settings |
| **Testing** | pytest + pytest-asyncio |
| **Containerization** | Docker + Docker Compose |

---

## 🗂️ Project Structure

```
Ivan Chatbot/
├── app/                                # Core FastAPI application
│   ├── api/v1/
│   │   ├── chat.py                     # QA Chat endpoint  POST /api/v1/chat
│   │   ├── crawl.py                    # Web crawler endpoint  POST /api/v1/crawl
│   │   ├── appointments.py             # Authenticated Google Calendar booking API
│   │   └── health.py                   # Health check  GET /api/v1/health
│   │
│   ├── booking/                        # Persistent appointments and Google Calendar adapter
│   │   ├── service.py                  # Booking state, availability, confirmation
│   │   ├── calendar.py                 # Google Calendar OAuth integration
│   │   └── schemas.py                  # Appointment API models
│   │
│   ├── conversation_ai/                # ⭐ GHL Conversation AI Suite
│   │   ├── orchestrator.py             # Master AI pipeline controller
│   │   ├── bot_manager.py              # Multi-bot configs, tone & instructions
│   │   ├── lead_service.py             # BANT qualification & NLP data extraction
│   │   ├── flow_engine.py              # Conversation flow & conditional logic
│   │   ├── handoff_service.py          # Human agent escalation
│   │   ├── channel_handler.py          # Multi-channel message formatting
│   │   ├── multimodal_service.py       # Audio & image understanding
│   │   ├── workflow_service.py         # Webhooks & automated follow-ups
│   │   ├── analytics_service.py        # Summaries, logs & metrics
│   │   ├── router.py                   # All /api/v1/ghl/* endpoints
│   │   └── schemas.py                  # Pydantic data models
│   │
│   ├── core/                           # Config, logging, exceptions, token counter
│   ├── db/                             # SQLAlchemy models, repos, session
│   ├── intelligence/                   # Intent analysis, KB routing
│   ├── context/                        # Context assembly & budget management
│   ├── conversation/                   # Conversation history & context service
│   ├── llm/                            # LLM gateway, OpenRouter provider
│   ├── orchestration/                  # QA orchestrator pipeline
│   ├── response/                       # Ivan response generator
│   ├── response_validation/            # Multi-layer response validation
│   └── retrieval/                      # Vector embedding & similarity search
│
├── ingestion/                          # Knowledge base data pipeline
│   ├── crawler.py                      # ⭐ Web crawler & KB writer (CLI + API)
│   ├── loader.py                       # KB file scanner & classification
│   ├── parser.py                       # Markdown AST parser (mistune v3)
│   ├── chunker.py                      # Structure-aware text chunker
│   ├── runner.py                       # Full ingestion pipeline orchestrator
│   └── schemas.py                      # Ingestion data models
│
├── knowledge_base/                     # Canonical Markdown knowledge files
│   ├── Global Guardrails & Evidence Rules.md
│   ├── SMAF 5x5 With Piller.md
│   ├── Maturity Code & AI Strategy Governance.md
│   ├── Decision Engine.md
│   ├── Nav Behaviour & Voice.md
│   ├── Nav Thethi Profile.md
│   ├── TNT4 Company.md
│   ├── Digital Transformation.md
│   ├── Media Content.md
│   ├── Podcasts.md
│   └── Website.md
│
├── tests/                              # Test suite
│   ├── test_conversation_ai.py         # GHL Conversation AI tests (9 tests)
│   ├── test_crawl_api.py               # Web crawler API tests
│   ├── test_chat.py                    # QA Chat endpoint tests
│   ├── unit/ingestion/                 # Ingestion pipeline unit tests
│   └── integration/                    # End-to-end integration tests
│
├── alembic/                            # Database migration scripts
├── docker/                             # Dockerfiles
├── docker-compose.yml                  # Full stack: FastAPI + PostgreSQL
├── pyproject.toml                      # Project metadata & dependencies
├── .env                                # Environment configuration
└── urls.example.txt                    # Example URLs file for batch crawling
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11–3.13
- PostgreSQL 16 with pgvector extension
- OpenRouter API Key (get one at [openrouter.ai](https://openrouter.ai))

---

### Step 1 — Clone & Navigate

```powershell
cd "C:\Users\rolit\Downloads\Ivan Chatbot\Ivan Chatbot"
```

---

### Step 2 — Activate Virtual Environment

```powershell
# Windows PowerShell (set policy if needed)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Activate outer .venv
& "C:\Users\rolit\Downloads\Ivan Chatbot\.venv\Scripts\Activate.ps1"
```

---

### Step 3 — Install Dependencies

```powershell
pip install -e .
```

---

### Step 4 — Configure Environment

Copy `.env.example` to `.env` and fill in your settings:

```env
# Database
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_password
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=ai_engine_db
DATABASE_URL=postgresql+asyncpg://postgres:your_password@localhost:5432/ai_engine_db

# LLM
OPENROUTER_API_KEY=sk-or-v1-your-key-here
DEFAULT_LLM_MODEL=openai/gpt-4o-mini

# Embeddings
EMBEDDING_MODEL=openai/text-embedding-3-small
EMBEDDING_DIMENSION=1536
```

---

### Step 5 — Database Setup

```powershell
# Run migrations
alembic upgrade head
```

---

### Step 6 — Ingest Knowledge Base

```powershell
python -m ingestion.runner
```

---

### Step 7 — Start the Server

```powershell
uvicorn app.main:app --reload
```

The API is now live at **`http://127.0.0.1:8000`**

📖 Interactive API Docs: **`http://127.0.0.1:8000/docs`**

---

### Step 8 — Docker (Optional)

```powershell
docker-compose up --build
```

---

## ⚙️ Configuration

All settings are managed via `.env` and loaded through `app/core/config.py`:

| Variable | Default | Description |
|:---|:---|:---|
| `ENVIRONMENT` | `development` | `development`, `staging`, `production` |
| `DATABASE_URL` | PostgreSQL asyncpg | Full DB connection string |
| `OPENROUTER_API_KEY` | — | Your OpenRouter API key |
| `DEFAULT_LLM_MODEL` | `openai/gpt-4o-mini` | LLM model name via OpenRouter |
| `LLM_TIMEOUT_SECONDS` | `30.0` | Request timeout |
| `LLM_MAX_RETRIES` | `3` | Auto-retry count |
| `LLM_DEFAULT_TEMPERATURE` | `0.7` | Response creativity |
| `LLM_DEFAULT_MAX_TOKENS` | `4096` | Max output tokens |
| `IVAN_API_KEY` | — | Expected `X-Ivan-API-Key` header value for authenticated API requests |
| `IVAN_AUTH_DISABLED` | `false` | Disable API-key authentication only for local development |
| `GOOGLE_CLIENT_ID` | — | OAuth client ID for Nav's Google Calendar |
| `GOOGLE_CLIENT_SECRET` | — | OAuth client secret |
| `GOOGLE_REFRESH_TOKEN` | — | Refresh token authorized for Calendar free/busy and event management |
| `GOOGLE_CALENDAR_ID` | — | Calendar ID used for availability and booking |
| `APPOINTMENT_DAYS_AHEAD` | `10` | Maximum scheduling horizon for appointment availability |
| `APPOINTMENT_WORKDAY_START_HOUR` | `9` | Local calendar working-day start hour |
| `APPOINTMENT_WORKDAY_END_HOUR` | `17` | Local calendar working-day end hour |
| `APPOINTMENT_SLOT_DURATION_MINUTES` | `30` | Appointment length |
| `EMBEDDING_MODEL` | `openai/text-embedding-3-small` | Embedding model |
| `EMBEDDING_DIMENSION` | `1536` | Vector dimensions |
| `TOKENIZER_BACKEND` | `tiktoken` | `tiktoken` or `approximate` |
| `RETRIEVAL_MIN_SIMILARITY_SCORE` | `0.35` | Minimum cosine similarity for evidence; calibrate against representative queries before production |

The chat and crawl endpoints require `X-Ivan-API-Key` to match `IVAN_API_KEY`.
Authentication can only be disabled when `ENVIRONMENT=development`; production
and staging startup require a configured key and reject the bypass setting.
The GHL chat and Ivan appointment endpoints also require this header.

### Google Calendar booking setup

Set the OAuth client ID, secret, refresh token, and calendar ID above for Nav's
authorized Google Calendar. The refresh token must have the
`calendar.freebusy` and `calendar.events` scopes. The calendar's own IANA
timezone is read at runtime; availability uses weekdays, the configured
workday hours, and the configured slot duration. No fake availability is
returned if the calendar is missing or unavailable.

Apply the appointment table migration before deploying the updated app:

```powershell
python -m alembic upgrade head
```

Appointment booking is an Ivan backend workflow, independent of GHL. It uses
the existing PostgreSQL database and calls Google Calendar directly. Legacy
`/api/v1/ghl/appointments/*` URLs return HTTP 410; use `/api/v1/appointments/*`.
Appointment API calls require `X-Ivan-API-Key`; never expose this key in a
browser bundle or public client.

This migration uses Ivan's configured PostgreSQL database (`DATABASE_URL` /
the existing Compose `postgres` service). It does not create or use SQLite or
a separate booking database. If an `appointments` table already exists, the
migration checks its required columns and reconciles its constraints/indexes
without dropping the table or its rows.

#### Google OAuth configuration steps

1. In Google Cloud Console, select or create the project that will own Nav's
   Calendar integration. Enable **Google Calendar API**.
2. Configure the OAuth consent screen. Add the Google account that owns the
   calendar as a test user while testing. For a durable production refresh
   token, publish/configure the consent screen for production and complete any
   Google verification it requires; refresh tokens issued to an external app
   left in Testing commonly expire after seven days.
3. Create an OAuth client ID of type **Desktop app**, then download its JSON
   file. Keep that file outside the repository.
4. From the repository root, run the local OAuth command below. It opens the
   Google sign-in/consent flow in a browser, starts a temporary localhost
   callback, and writes the client ID, client secret, refresh token, and
   calendar ID directly into the Git-ignored `.env`. It does not print secrets:

   ```powershell
   python -m app.booking.oauth_setup --client-secrets "C:\path\outside\repo\client_secret.json" --calendar-id primary
   ```

   The exact requested scopes are
   `https://www.googleapis.com/auth/calendar.freebusy` and
   `https://www.googleapis.com/auth/calendar.events`. The helper requests
   offline access and consent to obtain a refresh token. `primary` selects
   Nav's authenticated primary calendar; for another calendar, use its ID from
   Google Calendar **Settings → Integrate calendar**.
5. Rebuild/restart the API so Compose loads the new `.env` values:
   `docker compose up -d --build app`. Refresh tokens for an external OAuth
   app left in Testing commonly expire after seven days; configure consent and
   verification appropriately for durable production use.

The OAuth helper writes exactly `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`,
`GOOGLE_REFRESH_TOKEN`, and `GOOGLE_CALENDAR_ID` to `.env`. Keep `.env` and
the downloaded OAuth client JSON private; do not send credentials or refresh
tokens through chat or commit them.

---

## 📡 API Reference

### Base URL
```
http://127.0.0.1:8000/api/v1
```

---

### ✅ Health Check

```http
GET /api/v1/health
```

---

### 💬 Standard QA Chat (RAG)

Answers questions using retrieved knowledge base chunks:

```http
POST /api/v1/chat
Content-Type: application/json

{
  "question": "What is the SMAF 5x5 framework?",
  "conversation_id": "optional-session-id",
  "request_id": "req-abc123"
}
```

**Response:**
```json
{
  "answer": "The SMAF 5x5 framework is a Strategic Maturity Alignment Framework...",
  "status": "success",
  "conversation_id": "abc-123",
  "validation_status": "pass"
}
```

---

### 🌐 Web Crawler & KB Ingestion

Crawl websites and train the knowledge base:

```http
POST /api/v1/crawl
Content-Type: application/json

{
  "urls": ["https://www.navthethi.com"],
  "max_depth": 2,
  "max_pages": 15,
  "target_filename": "Scraped_Nav.md",
  "auto_ingest": true
}
```

**CLI Alternative:**
```powershell
# Crawl specific URLs
python -m ingestion.crawler --urls https://www.navthethi.com/about --output Website.md --append

# Crawl from a URLs text file
python -m ingestion.crawler --file urls.txt --max-depth 2 --max-pages 20
```

---

### 🤖 GHL Conversation AI

All GHL Conversation AI endpoints are under `/api/v1/ghl/`:

#### Send a Message (Multi-Channel)
```http
POST /api/v1/ghl/chat
X-Ivan-API-Key: <IVAN_API_KEY>

{
  "message": "Hi, I'm Sarah from Cyberdyne. Budget is $75k. Book a call tomorrow at 3pm.",
  "channel": "whatsapp",
  "sender_id": "+15551234567",
  "bot_id": "default"
}
```

#### Bot Testing Sandbox
```http
POST /api/v1/ghl/test-bot

{
  "message": "What is AI Governance?",
  "bot_id": "sales_bot",
  "sender_id": "sandbox_tester"
}
```

#### Bot Management
```http
GET  /api/v1/ghl/bots                    # List all bots
GET  /api/v1/ghl/bots/{bot_id}           # Get bot details
POST /api/v1/ghl/bots                    # Create/update bot config
```

#### Lead Management
```http
GET  /api/v1/ghl/leads                   # List all leads
GET  /api/v1/ghl/leads/{lead_id}         # Get lead profile
POST /api/v1/ghl/leads/{lead_id}/custom-fields  # Update custom fields
```

#### Ivan Appointment Booking (independent of GHL)

All requests below go to Ivan directly; no GHL endpoint or GHL service
participates. Replace `<IVAN_API_KEY>` with the local key configured in `.env`.
Start a booking request using Ivan's existing PostgreSQL database:

```powershell
curl.exe -X POST "http://localhost:8001/api/v1/appointments/start" `
  -H "X-Ivan-API-Key: <IVAN_API_KEY>" `
  -H "Content-Type: application/json" `
  --data-raw '{
  "name": "Anish Example",
  "email": "anish@example.com",
  "phone": "+14155552671",
  "company_name": "Example Organization",
  "issue": "AI strategy discussion"
}'
```

The response contains `booking_id`, `conversation_id`, and `session_id`. Keep
the session token private and reuse the three values for availability and
booking:

```powershell
curl.exe -X POST "http://localhost:8001/api/v1/appointments/availability" `
  -H "X-Ivan-API-Key: <IVAN_API_KEY>" `
  -H "Content-Type: application/json" `
  --data-raw '{
  "booking_id": "<booking_id>",
  "conversation_id": "<conversation_id>",
  "session_id": "<session_id>",
  "date": "2026-06-24"
}'
```

The availability result contains the calendar `timezone` and actual `slots`.
Choose one returned `start` value (including its UTC offset) and confirm that
exact slot:

```powershell
curl.exe -X POST "http://localhost:8001/api/v1/appointments/book" `
  -H "X-Ivan-API-Key: <IVAN_API_KEY>" `
  -H "Content-Type: application/json" `
  --data-raw '{
  "booking_id": "<booking_id>",
  "conversation_id": "<conversation_id>",
  "session_id": "<session_id>",
  "start_time": "2026-06-24T10:00:00+05:30",
  "timezone": "Asia/Kolkata"
}'
```

Use a slot actually returned by availability; the date/time above are
illustrative. Reschedule or cancel with the same IDs:

```powershell
curl.exe -X POST "http://localhost:8001/api/v1/appointments/reschedule" `
  -H "X-Ivan-API-Key: <IVAN_API_KEY>" `
  -H "Content-Type: application/json" `
  --data-raw '{
  "booking_id": "<booking_id>",
  "conversation_id": "<conversation_id>",
  "session_id": "<session_id>",
  "start_time": "2026-06-25T10:00:00+05:30"
}'
```

```powershell
curl.exe -X POST "http://localhost:8001/api/v1/appointments/cancel" `
  -H "X-Ivan-API-Key: <IVAN_API_KEY>" `
  -H "Content-Type: application/json" `
  --data-raw '{
  "booking_id": "<booking_id>",
  "conversation_id": "<conversation_id>",
  "session_id": "<session_id>"
}'
```

A successful booking response includes `status: "confirmed"` and a
`calendar_event_id`. To verify the real event, sign in to Google Calendar as
the same Google account authorized by OAuth, open the configured calendar
(`primary` means that account's primary calendar), and check the confirmed
date/time. The event title is the requester's name; the description contains
the issue and contact details. The API also returns the persisted PostgreSQL
appointment record.

If a slot is taken after availability was read, the API returns HTTP 409 with
refreshed availability. Missing OAuth configuration and Google provider errors
return HTTP 503. A booking/conversation/session ownership mismatch returns
HTTP 404. Treat the session token as an ownership credential; do not log or
share it publicly.

#### Human Handoff
```http
POST /api/v1/ghl/handoff/resume          # Resume AI after agent handoff
```

#### Analytics & Logs
```http
GET /api/v1/ghl/analytics               # Dashboard metrics
GET /api/v1/ghl/logs?limit=50           # AI activity audit logs
```

#### Conversation Flows
```http
GET /api/v1/ghl/flows                   # View configured conversation flows
```

#### Inbound Webhook (Twilio / GHL)
```http
POST /api/v1/ghl/webhooks/incoming?channel=sms
```

---

## 🌐 Web Crawler & Knowledge Base

### Web Crawler — Supported Input Modes

| Mode | Command |
|:---|:---|
| **Single URL** | `python -m ingestion.crawler --urls https://example.com` |
| **Multiple URLs** | `python -m ingestion.crawler --urls https://a.com https://b.com` |
| **Text File** | `python -m ingestion.crawler --file urls.txt` |
| **Deep Crawl** | `python -m ingestion.crawler --urls https://site.com --max-depth 3 --max-pages 50` |
| **Append to existing file** | `python -m ingestion.crawler --urls https://site.com/blog --output Website.md --append` |
| **Save without DB ingestion** | `python -m ingestion.crawler --urls https://site.com --no-ingest` |

### URLs Text File Format (`urls.txt`)

```text
# Lines starting with # are ignored
https://www.navthethi.com/about
https://www.navthethi.com/services
https://www.navthethi.com/blog
https://tnt4solutions.com/
```

### Knowledge Base Classification

| File | Category | Scope |
|:---|:---|:---|
| `Global Guardrails & Evidence Rules.md` | `GLOBAL_RULES` | Global |
| `Nav Behaviour & Voice.md` | `BEHAVIOR` | Persona (nav) |
| `Decision Engine.md` | `REASONING` | Persona (nav) |
| `Nav Thethi Profile.md` | `FACTUAL` | Persona (nav) |
| `SMAF 5x5 With Piller.md` | `FRAMEWORK` | Shared |
| `Maturity Code & AI Strategy Governance.md` | `FRAMEWORK` | Shared |
| `TNT4 Company.md` | `FACTUAL` | Shared |
| `Digital Transformation.md` | `FACTUAL` | Shared |
| `Website.md` | `PUBLISHED_CONTENT` | Shared |
| `Scraped_*.md` (crawler output) | `PUBLISHED_CONTENT` | Shared |

---

## 🧪 Running Tests

```powershell
# Activate venv first
& "C:\Users\rolit\Downloads\Ivan Chatbot\.venv\Scripts\Activate.ps1"
cd "Ivan Chatbot"

# Run all tests
python -m pytest tests/ -v

# Run GHL Conversation AI tests only
python -m pytest tests/test_conversation_ai.py -v

# Run crawler tests
python -m pytest tests/test_crawl_api.py tests/unit/ingestion/test_crawler.py -v

# Run ingestion unit tests
python -m pytest tests/unit/ingestion/ -v
```

### Test Coverage Summary

| Test File | Tests | Coverage |
|:---|:---|:---|
| `test_conversation_ai.py` | 9 | GHL Bots, Leads, Appointments, Flows, Handoff, Channels, API |
| `test_crawl_api.py` | 2 | Crawl endpoint success & validation |
| `unit/ingestion/test_crawler.py` | 4 | HTML extraction, KB writing, config |
| `unit/ingestion/test_parser.py` | 1 | AST Markdown parsing |
| `unit/ingestion/test_loader.py` | 2 | KB scanning & classification |
| `unit/ingestion/test_chunker.py` | 1 | Structural chunking |
| `unit/ingestion/test_schemas.py` | 4 | Scope/persona validation |

---

## 🐳 Deployment

### Docker Compose (Recommended)

```yaml
# docker-compose.yml already configured
docker-compose up --build
```

Starts:
- `app` — FastAPI on port `8000`
- `db` — PostgreSQL 16 with pgvector on port `5432`

### Environment Variables for Production

```env
ENVIRONMENT=production
LOG_LEVEL=WARNING
DATABASE_URL=postgresql+asyncpg://user:pass@db-host:5432/ai_engine_db
OPENROUTER_API_KEY=sk-or-v1-your-production-key
```

### Health Endpoint

```
GET http://your-host/api/v1/health
```

---

## 📋 GHL Feature Parity Matrix

| GHL Feature | Status | API Endpoint |
|:---|:---|:---|
| 24/7 AI-powered conversations | ✅ | `POST /api/v1/ghl/chat` |
| Multi-channel messaging | ✅ | `channel` field (webchat, sms, whatsapp, email, fb, ig) |
| Automated lead responses | ✅ | Auto-triggered on every message |
| Lead qualification (BANT) | ✅ | `GET /api/v1/ghl/leads` |
| Lead information collection | ✅ | NLP extraction per message |
| Appointment booking | ✅ | `POST /api/v1/appointments/start` + `/book` |
| Appointment rescheduling | ✅ | `POST /api/v1/appointments/reschedule` |
| Appointment cancellation | ✅ | `POST /api/v1/appointments/cancel` |
| AI-powered FAQ responses | ✅ | RAG via `POST /api/v1/ghl/chat` |
| Knowledge base training | ✅ | `python -m ingestion.runner` |
| Website content training | ✅ | `POST /api/v1/crawl` |
| Custom AI instructions | ✅ | `POST /api/v1/ghl/bots` |
| Custom brand voice and tone | ✅ | `voice_tone` field |
| Automated lead follow-ups | ✅ | `workflow_service.generate_follow_up_message()` |
| Human agent handoff | ✅ | Auto-triggered + `POST /api/v1/ghl/handoff/resume` |
| Suggestive AI mode | ✅ | `"mode": "suggestive"` in bot config |
| Auto-pilot AI mode | ✅ | `"mode": "auto-pilot"` in bot config |
| Conversation flow builder | ✅ | `GET /api/v1/ghl/flows` |
| Conditional conversation logic | ✅ | Branching in `flow_engine.py` |
| Workflow integration | ✅ | Outbound webhooks via `workflow_service.py` |
| Conversation history & context | ✅ | Full history in PostgreSQL |
| Voice/audio message understanding | ✅ | `audio_base64` field in message request |
| Image understanding | ✅ | `image_url` field in message request |
| Conversation summaries | ✅ | Returned in every chat response |
| AI response timing controls | ✅ | `response_delay_seconds` in bot config |
| Bot testing before launch | ✅ | `POST /api/v1/ghl/test-bot` |
| AI activity logs and analytics | ✅ | `GET /api/v1/ghl/logs` + `/analytics` |
| Multiple AI bot configurations | ✅ | `GET /api/v1/ghl/bots` |
| Custom fields and data collection | ✅ | `POST /api/v1/ghl/leads/{id}/custom-fields` |
| Calendar integration | ✅ | Ivan Google Calendar API under `/api/v1/appointments` |
| Public API integration | ✅ | Full REST API + Swagger docs |
| Automated sales & support conversations | ✅ | Sales + Support pre-built bots |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Run tests: `python -m pytest tests/ -v`
4. Commit your changes: `git commit -m "feat: add my feature"`
5. Push and open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built for enterprise AI transformation.**  
Powered by [Nav Thethi](https://www.navthethi.com) · [TNT4 Solutions](https://tnt4solutions.com)

</div>
