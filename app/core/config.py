import logging
from typing import Literal, Optional
from pydantic import SecretStr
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

    # Database
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres_password"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "ai_engine_db"
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres_password@localhost:5432/ai_engine_db"

    # LLM Gateway
    OPENROUTER_API_KEY: SecretStr = SecretStr("")
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    DEFAULT_LLM_MODEL: str = "openai/gpt-4o-mini"
    LLM_TIMEOUT_SECONDS: float = 30.0
    LLM_MAX_RETRIES: int = 3
    LLM_DEFAULT_TEMPERATURE: float = 0.7
    LLM_DEFAULT_MAX_TOKENS: Optional[int] = None

    # Embedding Configuration
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSION: int = 1536

    # Tokenizer Configuration
    TOKENIZER_BACKEND: Literal["tiktoken", "approximate"] = "tiktoken"

<<<<<<< Updated upstream
=======
    # Assessment API Configuration
    ASSESSMENT_API_BASE_URL: str = "http://localhost:5000/dm-assessment/v1"
    ASSESSMENT_API_SECRET: SecretStr = SecretStr("")

    # ------------------------------------------------------------------ #
    # Ivan API Key authentication                                          #
    # ------------------------------------------------------------------ #
    # Required in non-development environments.  In development only,     #
    # IVAN_AUTH_DISABLED=true may be set to bypass authentication (emits  #
    # a WARNING on startup).  Never set in production.                    #
    # ------------------------------------------------------------------ #
    IVAN_API_KEY: SecretStr = SecretStr("")

    # When true AND ENVIRONMENT == "development": skip X-Ivan-API-Key check.
    IVAN_AUTH_DISABLED: bool = False

    IVAN_GUEST_SESSION_TTL_DAYS: int = 30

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

>>>>>>> Stashed changes

settings = Settings()
