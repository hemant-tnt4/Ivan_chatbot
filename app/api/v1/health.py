from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel

from app.db.session import get_db_session
from app.core.config import settings

router = APIRouter(tags=["Health"])


class HealthStatus(BaseModel):
    status: str
    environment: str
    database: str
    pgvector: str


@router.get("/health", response_model=HealthStatus)
async def health_check(db: AsyncSession = Depends(get_db_session)):
    """Health check verifying FastAPI, PostgreSQL async connection, and pgvector extension readiness."""
    db_status = "unavailable"
    pgvector_status = "unavailable"

    try:
        # Check standard postgres connectivity
        res = await db.execute(text("SELECT 1;"))
        if res.scalar() == 1:
            db_status = "healthy"

        # Check pgvector extension functionality
        vec_res = await db.execute(text("SELECT '[1.0, 2.0, 3.0]'::vector;"))
        if vec_res.scalar() is not None:
            pgvector_status = "healthy"

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "unhealthy",
                "database_error": str(e),
                "environment": settings.ENVIRONMENT
            }
        )

    return HealthStatus(
        status="healthy",
        environment=settings.ENVIRONMENT,
        database=db_status,
        pgvector=pgvector_status,
    )
