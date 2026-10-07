"""Chat API endpoint for QA orchestration."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAResponse
<<<<<<< Updated upstream
=======
from app.api.v1.dependencies import require_api_key
from app.api.v1.rate_limiter import check_rate_limits
from app.conversation.guest_sessions import ConversationAccessError
>>>>>>> Stashed changes
from app.core.logging import logger

router = APIRouter(tags=["Chat"])


@router.post("/chat", response_model=QAResponse)
async def chat(
    request: QARequest,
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
    logger.info(f"Received chat request: question={request.question[:50]}..., conversation_id={request.conversation_id}")

    try:
        # Instantiate orchestrator with database session
        orchestrator = ConversationQAOrchestrator(session=db)

        # Call orchestrator
        result = await orchestrator.answer(request)

        logger.info(f"Chat request completed: status={result.status.value}, request_id={result.request_id}")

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
        logger.error(f"Chat request failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "Chat processing failed",
                "message": "An error occurred while processing your question"
            }
        )
