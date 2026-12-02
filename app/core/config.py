from typing import List, Literal, Optional, Union

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    PROJECT_NAME: str = "AI Conversation Engine"
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    LOG_LEVEL: str = "INFO"
    DEBUG_RETRIEVAL_EVIDENCE: bool = False

    # Database
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres_password"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "ai_engine_db"
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres_password@localhost:5432/ai_engine_db"

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def assemble_database_url(cls, v: Optional[str]) -> str:
        if not v or not isinstance(v, str):
            return v
        v = v.strip()
        if v.startswith("postgres://"):
            v = v.replace("postgres://", "postgresql+asyncpg://", 1)
        elif v.startswith("postgresql://") and not v.startswith("postgresql+asyncpg://"):
            v = v.replace("postgresql://", "postgresql+asyncpg://", 1)
        if "sslmode=" in v:
            v = v.replace("sslmode=require", "ssl=require")
            v = v.replace("sslmode=prefer", "ssl=prefer")
            v = v.replace("sslmode=disable", "ssl=disable")
            v = v.replace("sslmode=no-verify", "ssl=prefer")
        return v

    # LLM Gateway
    OPENROUTER_API_KEY: SecretStr = SecretStr("")
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    DEFAULT_LLM_MODEL: str = "google/gemini-2.5-flash-lite"
    INTENT_ANALYZER_MODEL: str = "google/gemini-2.5-flash-lite"

    @field_validator('DEFAULT_LLM_MODEL', 'INTENT_ANALYZER_MODEL')
    @classmethod
    def validate_llm_model(cls, v):
        if v == "openrouter/free" or "*" in v:
            raise ValueError(f"LLM model cannot be 'openrouter/free' or contain a wildcard. Received: {v}")
        return v

    LLM_TIMEOUT_SECONDS: float = 30.0
    LLM_MAX_RETRIES: int = 3
    LLM_DEFAULT_TEMPERATURE: float = 0.7
    LLM_DEFAULT_MAX_TOKENS: Optional[int] = 400

    # Ivan Availability Monitoring
    IVAN_AVAILABILITY_ENABLED: bool = True
    IVAN_HANDSHAKE_INTERVAL_SECONDS: int = Field(default=900, gt=0)
    IVAN_HANDSHAKE_TIMEOUT_SECONDS: float = Field(default=15.0, gt=0.0)
    IVAN_CANARY_MAX_TOKENS: int = Field(default=1, ge=1)
    IVAN_RECOVERY_INTERVALS: List[Union[int, float]] = Field(default=[5, 10, 20, 40, 60])
    IVAN_MAINTENANCE_INTERVAL_SECONDS: int = Field(default=900, gt=0)

    @field_validator("IVAN_RECOVERY_INTERVALS", mode="before")
    @classmethod
    def validate_recovery_intervals(cls, v):
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("[") and v.endswith("]"):
                import json
                try:
                    v = json.loads(v)
                except Exception:
                    v = [x.strip() for x in v[1:-1].split(",") if x.strip()]
            else:
                v = [x.strip() for x in v.split(",") if x.strip()]
        if isinstance(v, (list, tuple)):
            parsed = []
            for x in v:
                fx = float(x)
                if fx <= 0:
                    raise ValueError("IVAN_RECOVERY_INTERVALS entries must be greater than 0")
                parsed.append(int(fx) if fx.is_integer() else fx)
            if not parsed:
                raise ValueError("IVAN_RECOVERY_INTERVALS must not be empty")
            return parsed
        return v

    # Embedding Configuration
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSION: int = 1536

    # Tokenizer Configuration
    TOKENIZER_BACKEND: Literal["tiktoken", "approximate"] = "tiktoken"

    # Retrieval relevance floor; calibrate against a representative query set.
    # Lowered from 0.29 to 0.25 to catch published content watch links (similarity ~0.28) and relevant episode chunks
    RETRIEVAL_MIN_SIMILARITY_SCORE: float = Field(default=0.25, ge=0.0, le=1.0)

    # Reply format layer (bullet points + bold main point)
    # "1" = LLM advisor with rule fallback, "code" = rules only, "0" = off
    IVAN_REPLY_FORMAT: str = "1"
    IVAN_REPLY_FORMAT_MODEL: str = "openrouter/google/gemini-2.5-flash-lite"
    IVAN_REPLY_FORMAT_TIMEOUT: float = Field(default=2.5, gt=0.0, le=10.0)

    # Hybrid Search (PostgreSQL pgvector + tsvector FTS + Reciprocal Rank Fusion)
    HYBRID_SEARCH_ENABLED: bool = False
    HYBRID_RRF_K: int = Field(default=60, ge=1, le=200)
    HYBRID_VECTOR_WEIGHT: float = Field(default=1.0, ge=0.0, le=5.0)
    HYBRID_LEXICAL_WEIGHT: float = Field(default=1.0, ge=0.0, le=5.0)
    HYBRID_CANDIDATE_POOL_MULTIPLIER: int = Field(default=4, ge=1, le=10)
    HYBRID_MIN_CANDIDATES: int = Field(default=20, ge=5, le=100)

    # Assessment API Configuration
    ASSESSMENT_API_BASE_URL: str = "http://localhost:5000/dm-assessment/v1"
    ASSESSMENT_API_SECRET: SecretStr = SecretStr("")

    # Web Crawler Seed URLs
    CRAWLER_DEFAULT_SEEDS: List[str] = [
        "https://www.navthethi.com",
        "https://go.navthethi.com",
        "https://www.youtube.com/@TheNavThethiShow"
    ]

    # YouTube Channel & Podcast Integration
    YOUTUBE_API_KEY: SecretStr = SecretStr("")
    YOUTUBE_CHANNEL_HANDLE: str = "@TheNavThethiShow"
    YOUTUBE_CHANNEL_ID: str = "UC096iJatjqhDG0JQrjtEK2Q"
    YOUTUBE_NAV_SHOW_CHANNEL_ID: str = ""
    YOUTUBE_SECONDARY_CHANNEL_HANDLE: str = "@MaturityCode"
    YOUTUBE_SECONDARY_CHANNEL_ID: str = ""
    YOUTUBE_CTMC_CHANNEL_ID: str = ""
    YOUTUBE_CACHE_TTL_SECONDS: int = Field(default=300, ge=10, le=86400)
    YOUTUBE_MAX_VIDEOS: int = Field(default=128, ge=1, le=500)
    YOUTUBE_TIMEOUT_SECONDS: float = Field(default=8.0, ge=1.0, le=60.0)
    YOUTUBE_EPISODE_PLAYLIST_ID: Optional[str] = "PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG"

    # ------------------------------------------------------------------ #
    # Ivan API Key authentication                                          #
    # ------------------------------------------------------------------ #
    # Required in non-development environments.  In development only,     #
    # IVAN_AUTH_DISABLED=true may be set to bypass authentication (emits  #
    # a WARNING on startup).  Never set in production.                    #
    # ------------------------------------------------------------------ #
    IVAN_API_KEY: SecretStr = SecretStr("")
    ADMIN_JWT_SECRET: SecretStr = SecretStr("")

    # When true AND ENVIRONMENT == "development": skip X-Ivan-API-Key check.
    IVAN_AUTH_DISABLED: bool = False

    IVAN_GUEST_SESSION_TTL_DAYS: int = 30

    # Google Calendar appointment booking.
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: SecretStr = SecretStr("")
    GOOGLE_REFRESH_TOKEN: SecretStr = SecretStr("")
    GOOGLE_CALENDAR_ID: str = ""
    CALENDAR_ORGANIZER_EMAIL: str = "ivan@tnt4.us"
    CALENDAR_ORGANIZER_NAME: str = "Ivan - Nav's Digi-twin"
    APPOINTMENT_DEFAULT_TIMEZONE: Optional[str] = "America/Los_Angeles"
    APPOINTMENT_DAYS_AHEAD: int = Field(default=10, ge=1, le=60)
    APPOINTMENT_WORKDAY_START_HOUR: int = Field(default=9, ge=0, le=23)
    APPOINTMENT_WORKDAY_END_HOUR: int = Field(default=17, ge=1, le=24)
    APPOINTMENT_SLOT_DURATION_MINUTES: int = Field(default=30, ge=15, le=120)
    APPOINTMENT_PHONE_REGION: Optional[str] = None
    # When the deterministic meeting-reason extraction fails, propose a topic
    # with a cheap LLM call; the result is always re-validated deterministically.
    APPOINTMENT_TOPIC_LLM_FALLBACK: bool = True
    # Allow an LLM intent classification (already computed per turn) to satisfy
    # the positive appointment-escalation qualification when the deterministic
    # regexes miss the phrasing. Regex vetoes (objections, contact-info,
    # assessment, informational) still take precedence over this signal.
    APPOINTMENT_ROUTING_LLM_FALLBACK: bool = True
    UNIFIED_ANSWER_PATH: bool = False
    BOOKING_TURN_GATE_ENABLED: bool = False

    # Atomic slot reservations (double-booking protection). A reservation is
    # created the moment a user selects a slot and is held while email
    # verification runs; it is finalized on success and released on failure,
    # expiry, or abandonment. Postgres enforces exclusivity via an EXCLUDE
    # constraint on slot_reservations — application checks are advisory.
    APPOINTMENT_SLOT_RESERVATION_ENABLED: bool = True
    APPOINTMENT_RESERVATION_EXPIRY_SECONDS: int = Field(default=300, ge=30, le=3600)

    # Transactional email and appointment email verification.
    EMAIL_PROVIDER: str = "brevo"
    BREVO_API_KEY: SecretStr = SecretStr("")
    EMAIL_FROM_ADDRESS: str = ""
    EMAIL_FROM_NAME: str = "Ivan (AI Digi Twin) for Nav Thethi"
    EMAIL_LOGO_URL: str = "https://drive.tnt4.us/d/s/1AZeFmDu0iiWKMyxodToqidIORAXGCUx/Nq6k-ZUvM09I9f2S-qeQv3eDgvbHB0QF-7rbA36Jgog0"
    EMAIL_AVATAR_URL: str = ""
    EMAIL_OTP_EXPIRY_SECONDS: int = Field(default=300, ge=60, le=3600)
    EMAIL_OTP_LENGTH: int = Field(default=6, ge=6, le=6)
    EMAIL_OTP_MAX_ATTEMPTS: int = Field(default=5, ge=1, le=20)
    EMAIL_OTP_RESEND_COOLDOWN: int = Field(default=60, ge=1, le=3600)
    APP_BASE_URL: str = Field(default="http://localhost:8000")

    # ------------------------------------------------------------------ #
    # Rate limiting                                                        #
    # ------------------------------------------------------------------ #
    # In-memory per-IP and per-contact_id limits for POST /api/v1/chat.  #
    # Note: in-memory only; does not survive restarts and is not shared   #
    # across multiple container replicas.                                 #
    # ------------------------------------------------------------------ #
    IVAN_RATE_LIMIT_IP_PER_MINUTE: int = 20
    IVAN_RATE_LIMIT_CONTACT_PER_MINUTE: int = 10

    @field_validator("IVAN_GUEST_SESSION_TTL_DAYS")
    @classmethod
    def validate_guest_session_ttl(cls, value: int) -> int:
        if value < 1:
            raise ValueError("IVAN_GUEST_SESSION_TTL_DAYS must be at least 1.")
        return value

    # ------------------------------------------------------------------ #
    # Proxy / client-IP configuration                                     #
    # ------------------------------------------------------------------ #
    # When false (default), use direct TCP peer address.                  #
    # When true, trust X-Forwarded-For to determine originating IP.       #
    # Only enable if a trusted reverse proxy sets this header.            #
    # ------------------------------------------------------------------ #
    TRUST_PROXY_HEADERS: bool = False
    
    DEFAULT_LLM_MODEL: str = "google/gemini-2.5-flash-lite"
    INTENT_ANALYZER_MODEL: str = "google/gemini-2.5-flash-lite"
    MEETING_PROBLEM_SUMMARY_MODEL: str = "openrouter/openai/gpt-6-luna"
    MEETING_PROBLEM_SUMMARY_TIMEOUT_SECONDS: float = 8.0
    # ------------------------------------------------------------------ #
    # CORS                                                                 #
    # ------------------------------------------------------------------ #
    # Comma-separated list of allowed origins.                            #
    # Empty/unset = no origins allowed.  Wildcards are NOT permitted.     #
    # Example: ALLOWED_ORIGINS=https://example.com,https://www.example.com
    # ------------------------------------------------------------------ #
    ALLOWED_ORIGINS: str = ""

    @property
    def allowed_origins_list(self) -> List[str]:
        """Return parsed, non-empty origins."""
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]

    # ------------------------------------------------------------------ #
    # Startup validation                                                   #
    # ------------------------------------------------------------------ #
    @field_validator('IVAN_API_KEY', mode='after')
    @classmethod
    def validate_ivan_api_key(cls, v: SecretStr) -> SecretStr:
        # Deferred to lifespan so we can read ENVIRONMENT + IVAN_AUTH_DISABLED together.
        return v

settings = Settings()
