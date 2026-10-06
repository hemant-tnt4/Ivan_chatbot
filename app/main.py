from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.logging import setup_logging, logger
from app.core.exceptions import AIEngineException
from app.api.v1.health import router as health_router
from app.api.v1.chat import router as chat_router
from app.api.v1.crawl import router as crawl_router
from app.conversation_ai.router import router as ghl_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown hooks."""
    setup_logging()
    logger.info(f"Starting {settings.PROJECT_NAME} in environment: {settings.ENVIRONMENT}")

    # ------------------------------------------------------------------ #
    # Startup security checks                                              #
    # ------------------------------------------------------------------ #

    # Warn loudly if auth is disabled (development only).
    if settings.IVAN_AUTH_DISABLED:
        if settings.ENVIRONMENT != "development":
            raise RuntimeError(
                "IVAN_AUTH_DISABLED=true is not permitted outside of development. "
                "Set IVAN_AUTH_DISABLED=false or remove the variable."
            )
        logger.warning(
            "⚠️  IVAN_AUTH_DISABLED=true — API key authentication is DISABLED. "
            "This is only acceptable in development."
        )

    # In non-development environments IVAN_API_KEY must be set.
    if settings.ENVIRONMENT != "development" and not settings.IVAN_AUTH_DISABLED:
        if not settings.IVAN_API_KEY.get_secret_value():
            raise RuntimeError(
                f"IVAN_API_KEY must be set in {settings.ENVIRONMENT} environment. "
                "Application startup aborted."
            )

    # Log CORS origins (counts only — never log secrets).
    origins = settings.allowed_origins_list
    if origins:
        logger.info(f"CORS: {len(origins)} allowed origin(s) configured.")
    else:
        logger.info("CORS: No allowed origins configured (ALLOWED_ORIGINS is empty).")

    yield
    logger.info("Shutting down application...")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# ------------------------------------------------------------------ #
# CORS middleware                                                       #
# No wildcard origins.  Empty ALLOWED_ORIGINS → no origins allowed.   #
# Allowed methods: POST, OPTIONS only.                                 #
# Allowed headers: Content-Type, X-Ivan-API-Key.                      #
# CORS is NOT authentication — the API key remains required.           #
# ------------------------------------------------------------------ #
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=False,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Ivan-API-Key"],
)


# Global Exception Handler
@app.exception_handler(AIEngineException)
async def ai_engine_exception_handler(request: Request, exc: AIEngineException):
    logger.error(f"Domain Exception on {request.url.path}: {exc.message} | Details: {exc.details}")
    return JSONResponse(
        status_code=400,
        content={
            "error": exc.__class__.__name__,
            "message": exc.message,
            "details": exc.details
        }
    )

# Include Routers
app.include_router(health_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(crawl_router, prefix="/api/v1")
app.include_router(ghl_router, prefix="/api/v1")
