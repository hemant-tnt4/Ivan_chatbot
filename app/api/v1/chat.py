"""Chat API endpoint for QA orchestration."""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAResponse
from app.api.v1.dependencies import require_api_key
from app.api.v1.rate_limiter import check_rate_limits
from app.core.logging import logger

router = APIRouter(tags=["Chat"])


def _mask_contact_id(contact_id: str | None) -> str:
    """Return a masked contact ID safe for logging.

    Format: first4****last4  e.g. TXBg****lmhE
    If the id is too short to mask, return '*****'.
    """
    if not contact_id:
        return "(none)"
    if len(contact_id) >= 8:
        return contact_id[:4] + "****" + contact_id[-4:]
    return "*****"


@router.post("/chat", response_model=QAResponse)
async def chat(
    request: Request,
    body: QARequest,
    db: AsyncSession = Depends(get_db_session),
    _auth: None = Depends(require_api_key),
):
    """
    Answer a user question through the complete QA pipeline.

    Requires X-Ivan-API-Key header.

    Pipeline:
    1. API key authentication
    2. Rate limiting (IP + contact_id)
    3. Load conversation context (if conversation_id provided)
    4. Intent analysis
    5. KB routing
    6. Knowledge retrieval
    7. Context assembly
    8. Ivan response generation
    9. Response validation
    10. Return final answer

    Args:
        request: Raw FastAPI request (for IP extraction)
        body: QA request with question and optional conversation_id
        db: Database session for retrieval and conversation services
        _auth: API key dependency (enforced, result unused)

    Returns:
        QAResponse with answer and orchestration metadata
    """
    # ------------------------------------------------------------------ #
    # Rate limiting                                                        #
    # ------------------------------------------------------------------ #
    rate_response = check_rate_limits(request, body.contact_id)
    if rate_response is not None:
        return rate_response

    masked = _mask_contact_id(body.contact_id)
    logger.info(
        f"Received chat request: question={body.question[:50]}..., "
        f"contact_id={masked}, conversation_id={body.conversation_id}"
    )

    try:
        orchestrator = ConversationQAOrchestrator(session=db)
        result = await orchestrator.answer(body)

        logger.info(
            f"Chat request completed: status={result.status.value}, "
            f"request_id={result.request_id}, contact_id={masked}"
        )

        return result

    except Exception as e:
        logger.exception(f"Chat request failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "Chat processing failed",
                "message": "An error occurred while processing your question",
            },
        )
