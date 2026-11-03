"""Scratch diagnostic - DELETE ME."""
from unittest.mock import patch

import pytest

from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus
from app.retrieval.schemas import RetrievalResult


@pytest.mark.asyncio
async def test_diag_conversation_type(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    guest_session = await orchestrator.guest_session_service.resolve(None)
    with (
        patch.object(orchestrator, "_retrieve", return_value=RetrievalResult(query="frameworks", evidence=[], total_found=0)),
        patch.object(orchestrator, "_generate_response") as mock_gen,
        patch.object(orchestrator, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)),
    ):
        mock_gen.return_value = ResponseGenerationResult(
            response="okay", model="m", finish_reason="stop"
        )
        start = await orchestrator.answer(QARequest(
            question=(
                "Yes, please book a meeting with Nav to discuss AI strategy. "
                "My name is Alex Example, email is alex@example.com, "
                "company is Example Corp, phone is +14155552671."
            ),
            session_id=guest_session.session_id,
        ))
        print("TURN1 ANSWER:", start.answer)
        import app.db.models as dbm
        from uuid import UUID
        conv_model = await db_session.get(dbm.ConversationModel, UUID(str(start.conversation_id)))
        print("CONV MODEL TYPE:", type(conv_model))
        print("HAS conv_metadata:", hasattr(conv_model, "conv_metadata"))
        code_turn = await orchestrator.answer(QARequest(
            question="123456",
            conversation_id=start.conversation_id,
            session_id=guest_session.session_id,
        ))
        print("TURN2 ANSWER:", code_turn.answer)
        print("TURN2 META:", code_turn.metadata.get("error_message"))

    # Scenario 9 reproduction
    import traceback
    import asyncio
    orig_hct = __import__("app.booking.service", fromlist=["AppointmentBookingService"]).AppointmentBookingService.handle_chat_turn
    async def spy(self, *a, **kw):
        st = traceback.extract_stack()
        frames = [f"{f.filename.split('Ivan_chatbot')[-1]}:{f.lineno}" for f in st[-6:-1]]
        print("HCT CALLED FROM:", frames)
        return await orig_hct(self, *a, **kw)
    __import__("app.booking.service", fromlist=["AppointmentBookingService"]).AppointmentBookingService.handle_chat_turn = spy
    orch = orchestrator
    sess2 = await orch.guest_session_service.resolve(None)
    r1 = await orch.answer(QARequest(
        session_id=sess2.session_id,
        question="I'd like to book an appointment with Nav to discuss AI operations."
    ))
    print("S9 R1:", r1.answer)
    with patch.object(orch, "_generate_response") as mock_gen, \
         patch.object(orch, "_validate_response", return_value=ValidationResult(status=ValidationStatus.PASS)):
        mock_gen.return_value = ResponseGenerationResult(
            response="Setting up an AI center of excellence helps de-risk adoption and standardize tooling.",
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        r2 = await orch.answer(QARequest(
            conversation_id=r1.conversation_id,
            session_id=sess2.session_id,
            question="Before we finalize any meeting, what is the best way to structure an AI center of excellence?"
        ))
    print("S9 R2:", r2.answer)
    print("S9 R2 routing:", r2.metadata.get("pipeline_metadata", {}).get("routing_decision"))
    print("S9 R2 appt:", r2.metadata.get("appointment_booking"))

