from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.chat import router as chat_router
from app.api.v1.crawl import router as crawl_router
from app.api.v1.appointments import router as appointments_router
from app.api.v1.dependencies import validate_auth_configuration
from app.api.v1.health import router as health_router
from app.conversation_ai.router import router as ghl_router
from app.conversation.guest_sessions import ConversationAccessError
from app.core.config import settings
from app.core.exceptions import AIEngineException
from app.core.logging import logger, setup_logging
from app.db.session import get_db_session
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown hooks."""
    setup_logging()
    validate_auth_configuration()
    logger.info(f"Starting {settings.PROJECT_NAME} in environment: {settings.ENVIRONMENT}")
    yield
    logger.info("Shutting down application...")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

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
app.include_router(ghl_router, prefix="/api/v1")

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


@app.middleware("http")
async def add_static_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# Proxy endpoint for frontend chat requests (executes QA pipeline in-process)
@app.post("/api/v1/chat/proxy", response_model=QAResponse)
async def chat_proxy(
    request: QARequest,
    db: AsyncSession = Depends(get_db_session)
):
    """
    Proxy endpoint for frontend chat requests.
    Executes the QA pipeline directly in-process without exposing internal API keys in the browser.
    """
    logger.info(f"Received frontend chat request: question={request.question[:50]}..., conversation_id={request.conversation_id}")
    try:
        orchestrator = ConversationQAOrchestrator(session=db)
        result = await orchestrator.answer(request)
        logger.info(f"Frontend chat request completed: status={result.status.value}, request_id={result.request_id}")
        return result
    except ConversationAccessError as e:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "message": "Conversation not accessible",
                "session_id": e.session_id
            }
        ) from e
    except Exception as e:
        logger.error(f"Chat proxy error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "Chat processing failed",
                "message": "An error occurred while processing your question"
            }
        )
