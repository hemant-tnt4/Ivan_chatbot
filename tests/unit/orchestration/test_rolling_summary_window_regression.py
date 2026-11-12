from datetime import datetime, timezone
from types import SimpleNamespace
import uuid

import pytest

from app.conversation.rolling_summary import RollingSummaryService
from app.conversation.schemas import Message, MessageRole


class _Result:
    def __init__(self, row=None, rows=None):
        self.row = row
        self.rows = rows or []

    def scalar_one_or_none(self):
        return self.row

    def scalars(self):
        return SimpleNamespace(all=lambda: self.rows)


class _Session:
    def __init__(self, conversation_id):
        self.conversations = {conversation_id: SimpleNamespace(id=uuid.UUID(conversation_id), conv_metadata={}, summary=None)}
        self.history = []

    async def execute(self, statement):
        query = str(statement).lower()
        if "from conversations" in query:
            return _Result(self.conversations[next(iter(self.conversations))])
        return _Result(rows=self.history)

    async def flush(self):
        pass


def _message(cid, role, text):
    return Message(
        id=str(uuid.uuid4()), conversation_id=cid, role=MessageRole(role), content=text,
        metadata={}, created_at=datetime.now(timezone.utc),
    )


@pytest.mark.asyncio
async def test_summary_cursor_advances_beyond_25_message_window_without_duplicates_or_leaks():
    cid_a, cid_b = str(uuid.uuid4()), str(uuid.uuid4())
    session = _Session(cid_a)
    service = RollingSummaryService(session)
    first = [_message(cid_a, "user" if i % 2 == 0 else "assistant", f"Discussion turn {i}.") for i in range(25)]
    first[0] = _message(cid_a, "user", "Our goal is to improve customer support operations.")
    session.history.extend(first)
    await service.update_summary_if_needed(cid_a, first)
    cursor = session.conversations[cid_a].conv_metadata["summary_last_covered_message_id"]
    assert cursor == first[-1].id

    added = [_message(cid_a, "user", "Correction: our target is to reduce support costs by 20%.")]
    added.extend(_message(cid_a, "assistant", f"Follow-up turn {i}.") for i in range(11))
    session.history.extend(added)
    window = (first + added)[-25:]
    summary = await service.update_summary_if_needed(cid_a, window)
    assert "20%" in summary
    assert "reduce support costs by 20%" in summary
    assert session.conversations[cid_a].conv_metadata["summary_last_covered_message_id"] == added[-1].id

    repeated = await service.update_summary_if_needed(cid_a, window)
    assert repeated == summary
    assert summary.count("reduce support costs by 20%") == 1

    # Separate conversation state stays independent.
    other = _Session(cid_b)
    other.history = [_message(cid_b, "user", "Our objective is to launch a new product line.")]
    await RollingSummaryService(other).update_summary_if_needed(cid_b, other.history, force=True)
    assert "customer support" not in other.conversations[cid_b].summary
