import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.chat import process_chat_request, router as chat_router
from app.api.v1.crawl import router as crawl_router
from app.api.v1.appointments import router as appointments_router
from app.api.v1.verification import router as verification_router
from app.api.v1.dependencies import validate_auth_configuration
from app.api.v1.health import router as health_router
from app.api.v1.status import router as status_router
from app.conversation_ai.router import router as ghl_router
from app.admin.router import router as admin_router
from app.core.config import settings
from app.core.exceptions import AIEngineException
from app.core.logging import logger, setup_logging
from app.db.session import get_db_session
from app.orchestration.schemas import QARequest


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown hooks."""
    setup_logging()
    validate_auth_configuration()
    logger.info(f"Starting {settings.PROJECT_NAME} in environment: {settings.ENVIRONMENT}")
    from app.db.init_db import initialize_database_and_seed
    await initialize_database_and_seed()

    # Availability monitoring startup
    _monitor_task = None
    if settings.IVAN_AVAILABILITY_ENABLED:
        from app.services.availability import availability_manager
        try:
            logger.info("Running initial Ivan availability handshake...")
            await availability_manager.run_handshake()
        except Exception:
            logger.exception("Initial Ivan availability handshake failed; Ivan starts UNAVAILABLE")
        try:
            _monitor_task = asyncio.create_task(
                availability_manager.run_periodic_monitor(),
                name="ivan_availability_monitor"
            )
            logger.info("Ivan availability monitor started (interval=%ss)", settings.IVAN_HANDSHAKE_INTERVAL_SECONDS)
        except Exception:
            logger.exception("Failed to start Ivan availability monitor task")

    yield

    # Availability monitoring shutdown
    logger.info("Shutting down application...")
    if settings.IVAN_AVAILABILITY_ENABLED:
        from app.services.availability import availability_manager
        try:
            await availability_manager.stop()
        except Exception:
            logger.exception("Error stopping availability manager")
        if _monitor_task is not None and not _monitor_task.done():
            _monitor_task.cancel()
            try:
                await _monitor_task
            except (asyncio.CancelledError, Exception):
                pass


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    is_production = settings.ENVIRONMENT == "production"
    return FastAPI(
        title=settings.PROJECT_NAME,
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if is_production else "/docs",
        redoc_url=None if is_production else "/redoc",
        openapi_url=None if is_production else "/openapi.json"
    )


app = create_app()

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list if settings.allowed_origins_list else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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
app.include_router(status_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(crawl_router, prefix="/api/v1")
app.include_router(appointments_router, prefix="/api/v1")
app.include_router(verification_router, prefix="/api/v1")
app.include_router(ghl_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/v1")

# Serve static frontend files
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="frontend")

    @app.get("/")
    async def serve_frontend():
        return FileResponse(
            str(frontend_path / "index.html"),
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            }
        )

# Serve admin panel static files
admin_panel_path = Path(__file__).parent.parent / "admin_panel"
if admin_panel_path.exists():
    app.mount("/admin-panel/static", StaticFiles(directory=str(admin_panel_path)), name="admin_panel_static")

    @app.get("/admin-panel")
    @app.get("/admin-panel/")
    async def serve_admin_panel():
        return FileResponse(
            str(admin_panel_path / "index.html"),
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            }
        )


@app.middleware("http")
async def add_static_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if (
        request.url.path.startswith("/static/")
        or request.url.path == "/"
        or request.url.path.startswith("/admin-panel")
    ):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# Same-origin frontend entry point for chat; dispatches directly to the shared pipeline.
@app.post("/api/v1/chat/proxy")
async def chat_proxy(request: Request, db: AsyncSession = Depends(get_db_session)):
    """
    Preserve the frontend endpoint while avoiding a network request back to this app.
    """
    try:
        # Get the request body
        body = await request.json()

        chat_request = QARequest.model_validate(body)
        return await process_chat_request(chat_request, db)

    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors()) from e

    except Exception as e:
        if isinstance(e, HTTPException):
            raise
        logger.error(f"Chat proxy error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")
