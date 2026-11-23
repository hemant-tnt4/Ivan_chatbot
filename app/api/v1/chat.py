"""Chat API endpoint for QA orchestration."""

import hmac
import json
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Security, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.dependencies import require_api_key
from app.booking.email_otp import redact_otp_codes
from app.conversation.guest_sessions import ConversationAccessError
from app.core.config import settings
from app.core.logging import logger
from app.db.session import get_db_session
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAResponse
from app.response.punctuation_sanitizer import sanitize_em_dashes

router = APIRouter(tags=["Chat"])


async def process_chat_request(request: QARequest, db: AsyncSession) -> QAResponse:
    """Run the non-streaming chat pipeline for API and same-process callers."""
    logger.info(
        f"Received chat request: question={redact_otp_codes(request.question[:50])}..., "
        f"conversation_id={request.conversation_id}"
    )

    try:
        orchestrator = ConversationQAOrchestrator(session=db)
        result = await orchestrator.answer(request)
        logger.info(f"Chat request completed: status={result.status.value}, request_id={result.request_id}")
        return result.to_public_response()
    except ConversationAccessError as e:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "message": "Conversation not accessible",
                "session_id": e.session_id
            }
        ) from e
    except Exception as e:
        logger.error(f"Chat request failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "Chat processing failed",
                "message": "An error occurred while processing your question"
            }
        ) from e


@router.post("/chat", response_model=QAResponse)
async def chat(
    request: QARequest,
    _: None = Security(require_api_key),
    db: AsyncSession = Depends(get_db_session)
):
    """
    Answer a user question through the complete QA pipeline.

    Pipeline:
    1. Load conversation context (if conversation_id provided)
    2. Intent analysis
    3. KB routing
    4. Knowledge retrieval
    5. Context assembly
    6. Ivan response generation
    7. Response validation
    8. Return final answer

    Args:
        request: QA request with question and optional conversation_id
        db: Database session for retrieval and conversation services

    Returns:
        QAResponse with answer and orchestration metadata
    """
    return await process_chat_request(request, db)


@router.get("/chat/stream")
async def chat_stream(
    request: Request,
    question: str = Query(..., min_length=1, max_length=2000, description="User question"),
    conversation_id: Optional[str] = Query(None, description="Optional conversation UUID"),
    session_id: Optional[str] = Query(None, description="Optional guest session ID"),
    contact_id: Optional[str] = Query(None, description="Optional CRM contact ID"),
    api_key: Optional[str] = Query(None, description="Optional API key via query parameter"),
    x_ivan_api_key: Optional[str] = Header(None, alias="X-Ivan-API-Key", description="Optional API key via header"),
    db: AsyncSession = Depends(get_db_session)
):
    """
    Stream QA tokens dynamically via Server-Sent Events (SSE).

    Reduces perceived latency by returning token deltas as they are generated
    by the underlying LLM provider.
    """
    # Authenticate if configured
    if not (settings.IVAN_AUTH_DISABLED and settings.ENVIRONMENT == "development"):
        expected_key = settings.IVAN_API_KEY.get_secret_value().strip()
        if expected_key:
            provided_key = x_ivan_api_key or api_key
            is_valid = provided_key is not None and hmac.compare_digest(provided_key, expected_key)
            if not is_valid:
                # Allow browser direct requests from same origin or local development
                referer = request.headers.get("referer", "")
                host = request.headers.get("host", "")
                sec_fetch_site = request.headers.get("sec-fetch-site", "")
                client_host = request.client.host if request.client else ""
                is_browser_local = (
                    sec_fetch_site in ("same-origin", "same-site")
                    or (host and host in referer)
                    or client_host in ("127.0.0.1", "localhost", "::1")
                )
                if not is_browser_local:
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Unauthorized",
                        headers={"WWW-Authenticate": "ApiKey"}
                    )

    clean_conversation_id = conversation_id.strip() if conversation_id and conversation_id.strip() else None
    clean_session_id = session_id.strip() if session_id and session_id.strip() else None
    clean_contact_id = contact_id.strip() if contact_id and contact_id.strip() else None

    try:
        qa_request = QARequest(
            question=question,
            conversation_id=clean_conversation_id,
            session_id=clean_session_id,
            contact_id=clean_contact_id
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc)
        )

    logger.info(
        f"Received streaming chat request: question={redact_otp_codes(question[:50])}..., "
        f"conversation_id={clean_conversation_id}, session_id={clean_session_id}"
    )

    orchestrator = ConversationQAOrchestrator(session=db)

    async def event_generator():
        try:
            async for event in orchestrator.answer_stream(qa_request):
                if isinstance(event, dict):
                    if "token" in event and isinstance(event["token"], str):
                        event["token"] = sanitize_em_dashes(event["token"])
                    if "answer" in event and isinstance(event["answer"], str):
                        event["answer"] = sanitize_em_dashes(event["answer"])
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            logger.exception(f"Error in chat_stream event_generator: {e}")
            yield f"data: {json.dumps({'type': 'error', 'message': 'An error occurred while streaming the response.'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

