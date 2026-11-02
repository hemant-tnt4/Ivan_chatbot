from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx

from app.api.v1.chat import router as chat_router
from app.api.v1.crawl import router as crawl_router
from app.api.v1.appointments import router as appointments_router
from app.api.v1.verification import router as verification_router
from app.api.v1.dependencies import validate_auth_configuration
from app.api.v1.health import router as health_router
from app.conversation_ai.router import router as ghl_router
from app.admin.router import router as admin_router
from app.core.config import settings
from app.core.exceptions import AIEngineException
from app.core.logging import logger, setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown hooks."""
    setup_logging()
    validate_auth_configuration()
    logger.info(f"Starting {settings.PROJECT_NAME} in environment: {settings.ENVIRONMENT}")
    from app.db.init_db import initialize_database_and_seed
    await initialize_database_and_seed()
    yield
    logger.info("Shutting down application...")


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


# Proxy endpoint for frontend chat requests (adds API key server-side)
@app.post("/api/v1/chat/proxy")
async def chat_proxy(request: Request):
    """
    Proxy endpoint for frontend chat requests.
    Adds the API key server-side to avoid exposing it in the browser.
    """
    try:
        # Get the request body
        body = await request.json()

        # Add API key to headers
        api_key = settings.IVAN_API_KEY.get_secret_value()
        headers = {
            "Content-Type": "application/json",
            "X-Ivan-API-Key": api_key
        }

        # Make internal request to the actual chat endpoint
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "http://localhost:8000/api/v1/chat",
                json=body,
                headers=headers,
                timeout=60.0
            )

        # Return the response
        return JSONResponse(
            content=response.json(),
            status_code=response.status_code
        )

    except Exception as e:
        logger.error(f"Chat proxy error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")
