"""State-gated booking tool entry point. No user-facing prose is returned."""
import json
from dataclasses import dataclass
from typing import Any, Optional
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession
from app.booking.state_machine import Tool, allowed_tools
from app.booking.tool_contracts import ToolResult, Reason
from app.booking.schemas import BookingState
@dataclass(frozen=True)
class BookingToolContext:
    session: AsyncSession
    service: Any
    conversation_id: Any
    session_id: str
    contact_id: Optional[str] = None
    offer_pending: bool = False
async def execute_booking_tool(name: str, arguments: Any, ctx: BookingToolContext, booking: Any = None) -> ToolResult:
    state = BookingState(booking.state) if booking is not None else None
    try: tool = Tool(name)
    except ValueError:
        return ToolResult(ok=False, state=state or BookingState.BOOKING_REQUESTED, reason=Reason.NOT_ALLOWED_IN_STATE)
    if tool not in allowed_tools(state, offer_pending=ctx.offer_pending):
        return ToolResult(ok=False, state=state or BookingState.BOOKING_REQUESTED, reason=Reason.NOT_ALLOWED_IN_STATE)
    raw = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
    handler = getattr(ctx.service, f"tool_{tool.value}", None)
    if handler is None:
        return ToolResult(ok=False, state=state or BookingState.BOOKING_REQUESTED, reason=Reason.UNKNOWN, data={"missing_adapter": tool.value})
    try:
        result = await handler(conversation_id=ctx.conversation_id, session_id=ctx.session_id, contact_id=ctx.contact_id, **raw)
        return result if isinstance(result, ToolResult) else ToolResult.model_validate(result)
    except Exception as exc:
        await ctx.session.rollback()
        return ToolResult(ok=False, state=state or BookingState.BOOKING_REQUESTED, reason=Reason.UNKNOWN, data={"error_type": type(exc).__name__})
