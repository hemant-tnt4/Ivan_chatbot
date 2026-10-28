from unittest.mock import patch
import pytest

from app.booking.schemas import BookingState, BookingStatus
from app.db.models import ConversationModel, AppointmentModel
from app.intelligence.schemas import IntentType, LeadIntentState
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.response.schemas import ResponseGenerationResult
from app.response_validation.schemas import ValidationResult, ValidationStatus


@pytest.mark.asyncio
async def test_reproduce_exact_deployed_failure(db_session):
    orchestrator = ConversationQAOrchestrator(db_session)
    session_res = await orchestrator.guest_session_service.resolve(None)
    sess_id = session_res.session_id

    print("\n--- Step 1: User requests a meeting with Nav ---")
    r1 = await orchestrator.answer(QARequest(session_id=sess_id, question="I want to schedule a meeting with Nav"))
    print(f"Step 1 Response: {r1.answer}")
    print(f"Step 1 Metadata: {r1.metadata.get('appointment_booking')}")
    conv_id = r1.conversation_id

    # If confirmation requested or details collecting
    if "Would you like me to help you book" in r1.answer:
        r1b = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="yes"))
        print(f"Step 1b Response: {r1b.answer}")

    print("\n--- Step 2a: Ivan collects meeting reason ---")
    r2a = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="AI integration in CX"))
    print(f"Step 2a Response: {r2a.answer}")
    print(f"Step 2a Metadata: {r2a.metadata.get('appointment_booking')}")

    print("\n--- Step 2b: Ivan collects name ---")
    r2b = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Hemant Kumar Sah"))
    print(f"Step 2b Response: {r2b.answer}")
    print(f"Step 2b Metadata: {r2b.metadata.get('appointment_booking')}")

    print("\n--- Step 3 & 4: User declines to share email address ---")
    r3 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="I prefer not to share my email address"))
    print(f"Step 3/4 Response: {r3.answer}")
    print(f"Step 3/4 Metadata: {r3.metadata.get('appointment_booking')}")

    print("\n--- Step 5: User asks unrelated question about integrating AI into CX ---")
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = ResponseGenerationResult(
            response="Integrating AI into CX typically involves deploying conversational AI...",
            model="google/gemini-2.5-flash-lite",
            finish_reason="stop"
        )
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])

        r5 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="How can AI be integrated into CX?"))
        print(f"Step 5 Response: {r5.answer[:80]}...")
        print(f"Step 5 Workflow: {r5.metadata.get('pipeline_metadata', {}).get('routing_decision')}")

    print("\n--- Step 6: User asks what business problem they previously mentioned ---")
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = ResponseGenerationResult(
            response="Earlier you mentioned AI integration in CX.",
            model="google/gemini-2.5-flash-lite",
            finish_reason="stop"
        )
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])

        r6 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="What business problem did I mention earlier?"))
        print(f"Step 6 Response: {r6.answer[:80]}...")
        print(f"Step 6 Workflow: {r6.metadata.get('pipeline_metadata', {}).get('routing_decision')}")

    print("\n--- Step 7: User says: 'Now I want to connect with Nav.' ---")
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = ResponseGenerationResult(
            response="Nav Thethi is the founder of TNT4...",
            model="google/gemini-2.5-flash-lite",
            finish_reason="stop"
        )
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])

        r7 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Now I want to connect with Nav."))
        print(f"Step 7 Response: {r7.answer}")
        print(f"Step 7 Workflow: {r7.metadata.get('pipeline_metadata', {}).get('routing_decision')}")
        print(f"Step 7 Appt Metadata: {r7.metadata.get('appointment_booking')}")

    print("\n--- Step 9: User repeats: 'Now I want to connect with Nav.' ---")
    with patch.object(orchestrator, "_generate_response") as mock_gen, \
         patch.object(orchestrator, "_validate_response") as mock_val:
        mock_gen.return_value = ResponseGenerationResult(
            response="Nav Thethi is the founder of TNT4...",
            model="google/gemini-2.5-flash-lite",
            finish_reason="stop"
        )
        mock_val.return_value = ValidationResult(status=ValidationStatus.PASS, violations=[], warnings=[])

        r9 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="Now I want to connect with Nav."))
        print(f"Step 9 Response: {r9.answer}")
        print(f"Step 9 Workflow: {r9.metadata.get('pipeline_metadata', {}).get('routing_decision')}")

    print("\n--- Step 11: User says: 'I want to schedule a meeting with Nav to discuss AI integration in CX.' ---")
    r11 = await orchestrator.answer(QARequest(conversation_id=conv_id, session_id=sess_id, question="I want to schedule a meeting with Nav to discuss AI integration in CX."))
    print(f"Step 11 Response: {r11.answer}")
    print(f"Step 11 Workflow: {r11.metadata.get('pipeline_metadata', {}).get('routing_decision')}")
    print(f"Step 11 Appt Metadata: {r11.metadata.get('appointment_booking')}")
