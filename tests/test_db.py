import pytest
from sqlalchemy import text


@pytest.mark.asyncio
async def test_db_session_lifecycle(db_session):
    """Verify async database session creation and query execution."""
    result = await db_session.execute(text("SELECT 1;"))
    assert result.scalar() == 1


@pytest.mark.asyncio
async def test_db_transaction_rollback(db_session):
    """Verify transaction rollback behavior on database exceptions."""
    try:
        await db_session.execute(text("SELECT * FROM non_existent_table;"))
    except Exception:
        await db_session.rollback()
    
    # Verify connection remains usable after rollback
    res = await db_session.execute(text("SELECT 1;"))
    assert res.scalar() == 1
