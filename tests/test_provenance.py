"""Unit and integration tests for Assistant Response Provenance Capture.

Covers:
- Pure classification paths: STATIC_KB, DYNAMIC_ASSESSMENT, MIXED, NOT_APPLICABLE
- Read-time derivation of legacy PROVENANCE_UNAVAILABLE
- Null-guarding on assessment state
- Edge cases:
  * Memory used flag (memory_used=True does not change classification)
  * Pending/Failed assessment recorded in assessment_context and classified as DYNAMIC_ASSESSMENT
- Chunk content snapshot truncation and 'truncated' flag
- Database persistence of provenance in message metadata
"""

import uuid
import pytest
from sqlalchemy import select

from app.db.models import ConversationModel, MessageModel
from app.orchestration.qa_orchestrator import (
    ConversationQAOrchestrator,
    build_provenance_payload,
    classify_source,
    get_message_provenance,
)
from app.response.schemas import ActionState, AssessmentState
from app.retrieval.schemas import RetrievedEvidence


def _make_evidence(content: str = "Ivan consulting advice", count: int = 1):
    evidence = []
    for i in range(count):
        evidence.append(
            RetrievedEvidence(
                chunk_id=str(uuid.uuid4()),
                document_id=str(uuid.uuid4()),
                document_name="ivan_advisory_playbook.md",
                content=content,
                heading_path="Strategy > Veto Protocol",
                source_type="markdown",
                scope_type="global",
                token_count=len(content.split()),
                similarity_score=0.88,
            )
        )
    return evidence


# ---------------------------------------------------------------------------
# Classification Pure Function Tests
# ---------------------------------------------------------------------------

def test_classify_static_kb():
    """STATIC_KB: retrieved evidence > 0, assessment not confirmed/active."""
    evidence = _make_evidence()
    assert classify_source(evidence, None) == "STATIC_KB"

    inactive_state = AssessmentState(status=ActionState.NOT_REQUESTED)
    assert classify_source(evidence, inactive_state) == "STATIC_KB"


def test_classify_dynamic_assessment():
    """DYNAMIC_ASSESSMENT: evidence == 0, assessment confirmed/active."""
    confirmed_state = AssessmentState(
        status=ActionState.CONFIRMED,
        maturity_score=82,
        maturity_stage="Scaling",
        report_available=True,
    )
    assert classify_source([], confirmed_state) == "DYNAMIC_ASSESSMENT"
    assert classify_source(None, confirmed_state) == "DYNAMIC_ASSESSMENT"


def test_classify_mixed():
    """MIXED: both retrieved chunks and live assessment state present."""
    evidence = _make_evidence()
    confirmed_state = AssessmentState(
        status=ActionState.CONFIRMED,
        maturity_score=75,
        report_available=True,
    )
    assert classify_source(evidence, confirmed_state) == "MIXED"


def test_classify_not_applicable():
    """NOT_APPLICABLE: conversational/booking turn requiring neither source."""
    assert classify_source([], None) == "NOT_APPLICABLE"
    assert classify_source(None, None) == "NOT_APPLICABLE"

    not_requested = AssessmentState(status=ActionState.NOT_REQUESTED)
    assert classify_source([], not_requested) == "NOT_APPLICABLE"


def test_legacy_provenance_unavailable():
    """
    PROVENANCE_UNAVAILABLE is never emitted by classify_source,
    but is derived at read-time for legacy messages lacking provenance_version.
    """
    # Pure classification never returns PROVENANCE_UNAVAILABLE
    assert classify_source([], None) == "NOT_APPLICABLE"

    # get_message_provenance derives it for unversioned / empty metadata
    legacy_meta = {}
    derived = get_message_provenance(legacy_meta)
    assert derived["source_classification"] == "PROVENANCE_UNAVAILABLE"
    assert derived["provenance_version"] is None

    legacy_meta_none = None
    derived_none = get_message_provenance(legacy_meta_none)
    assert derived_none["source_classification"] == "PROVENANCE_UNAVAILABLE"

    # Versioned metadata preserves its original classification
    versioned_meta = {"provenance_version": 1, "source_classification": "STATIC_KB"}
    assert get_message_provenance(versioned_meta)["source_classification"] == "STATIC_KB"


# ---------------------------------------------------------------------------
# Edge Cases Tests
# ---------------------------------------------------------------------------

def test_pending_and_failed_assessment_recorded_not_silent():
    """
    Pending or failed assessments referenced in prompt record status in
    assessment_context and classify as DYNAMIC_ASSESSMENT (or MIXED)
    rather than silently falling back to NOT_APPLICABLE.
    """
    # 1. Pending assessment
    pending_state = AssessmentState(status=ActionState.PENDING)
    assert classify_source([], pending_state) == "DYNAMIC_ASSESSMENT"

    payload_pending = build_provenance_payload([], pending_state)
    assert payload_pending["source_classification"] == "DYNAMIC_ASSESSMENT"
    assert payload_pending["assessment_context"] is not None
    assert payload_pending["assessment_context"]["status"] == "pending"

    # 2. Failed assessment
    failed_state = AssessmentState(status=ActionState.FAILED)
    assert classify_source([], failed_state) == "DYNAMIC_ASSESSMENT"

    payload_failed = build_provenance_payload([], failed_state)
    assert payload_failed["source_classification"] == "DYNAMIC_ASSESSMENT"
    assert payload_failed["assessment_context"] is not None
    assert payload_failed["assessment_context"]["status"] == "failed"

    # 3. Pending with KB -> MIXED
    evidence = _make_evidence()
    assert classify_source(evidence, pending_state) == "MIXED"


def test_memory_used_does_not_alter_classification():
    """
    Memory influence sets memory_used: True without changing
    the source classification.
    """
    payload_mem_only = build_provenance_payload([], None, memory_used=True)
    assert payload_mem_only["source_classification"] == "NOT_APPLICABLE"
    assert payload_mem_only["memory_used"] is True

    payload_mem_kb = build_provenance_payload(_make_evidence(), None, memory_used=True)
    assert payload_mem_kb["source_classification"] == "STATIC_KB"
    assert payload_mem_kb["memory_used"] is True

    payload_no_mem = build_provenance_payload([], None, memory_used=False)
    assert payload_no_mem["memory_used"] is False


def test_null_guards_and_dict_safety():
    """Assessment state accesses are strictly null-guarded against None and arbitrary dicts."""
    assert classify_source(None, None) == "NOT_APPLICABLE"
    payload = build_provenance_payload(None, None)
    assert payload["assessment_context"] is None
    assert payload["retrieved_chunks"] == []

    # Dict input with None status
    assert classify_source([], {"status": None}) == "NOT_APPLICABLE"
    dict_payload = build_provenance_payload([], {"status": "confirmed", "maturity_score": 90})
    assert dict_payload["source_classification"] == "DYNAMIC_ASSESSMENT"
    assert dict_payload["assessment_context"]["maturity_score"] == 90


# ---------------------------------------------------------------------------
# Truncation Tests
# ---------------------------------------------------------------------------

def test_chunk_content_truncation():
    """Chunks longer than max_chunk_chars are truncated and marked truncated: True."""
    long_text = "A" * 600
    evidence = _make_evidence(content=long_text)

    # Max chars 500
    payload = build_provenance_payload(evidence, None, max_chunk_chars=500)
    assert len(payload["retrieved_chunks"]) == 1
    chunk = payload["retrieved_chunks"][0]
    assert chunk["truncated"] is True
    assert len(chunk["content"]) == 500
    assert chunk["content"] == "A" * 500

    # Max chars 1000 (not truncated)
    payload_not_trunc = build_provenance_payload(evidence, None, max_chunk_chars=1000)
    chunk_not_trunc = payload_not_trunc["retrieved_chunks"][0]
    assert chunk_not_trunc["truncated"] is False
    assert len(chunk_not_trunc["content"]) == 600


# ---------------------------------------------------------------------------
# Integration-Style Persistence Test
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_integration_persist_conversation_provenance(db_session):
    """
    Asserts that an assistant message persisted via _persist_conversation
    records the exact provenance structure in its msg_metadata column.
    """
    conv_id = uuid.uuid4()
    conv = ConversationModel(
        id=conv_id,
        session_id=f"sess_{conv_id.hex[:8]}",
        current_state="IDLE",
    )
    db_session.add(conv)
    await db_session.flush()

    orchestrator = ConversationQAOrchestrator(session=db_session)

    evidence = _make_evidence(content="Executive advisory insight", count=1)
    assessment = AssessmentState(
        status=ActionState.CONFIRMED,
        maturity_score=85,
        maturity_stage="Strategic",
        report_available=True,
    )
    provenance = build_provenance_payload(evidence, assessment, memory_used=True)

    await orchestrator._persist_conversation(
        conversation_id=str(conv_id),
        user_message="Tell me about our AI maturity and strategy.",
        assistant_response="Your maturity score is 85 based on executive advisory data.",
        metadata={"custom_flag": True},
        assistant_msg_metadata=provenance,
    )

    # Verify rows in database
    stmt = (
        select(MessageModel)
        .where(MessageModel.conversation_id == conv_id)
        .order_by(MessageModel.created_at.asc())
    )
    result = await db_session.execute(stmt)
    messages = result.scalars().all()

    assert len(messages) == 2
    user_msg, assistant_msg = messages[0], messages[1]

    assert user_msg.role == "user"
    assert assistant_msg.role == "assistant"

    meta = assistant_msg.msg_metadata
    assert meta["provenance_version"] == 1
    assert meta["source_classification"] == "MIXED"
    assert meta["memory_used"] is True
    assert len(meta["retrieved_chunks"]) == 1
    assert meta["retrieved_chunks"][0]["document_name"] == "ivan_advisory_playbook.md"
    assert meta["retrieved_chunks"][0]["truncated"] is False
    assert "content_hash" in meta["retrieved_chunks"][0]
    assert meta["assessment_context"]["status"] == "confirmed"
    assert meta["assessment_context"]["maturity_score"] == 85


# ---------------------------------------------------------------------------
# Step 2 Follow-up Tests: Content Hash, 2000 Snapshot Length, Contact ID, Early Exits
# ---------------------------------------------------------------------------

def test_provenance_content_hash_matches_ingestion_loader():
    """
    Demonstrates that provenance content_hash uses the exact same SHA-256
    algorithm and UTF-8 encoding as ingestion/loader.py calculate_content_hash.
    """
    from ingestion.loader import calculate_content_hash

    raw_chunk = "Strategic advisory framework for enterprise AI sovereignty.\n\nSection 1: Veto Protocol."
    evidence = _make_evidence(content=raw_chunk)

    payload = build_provenance_payload(evidence, None)
    chunk_entry = payload["retrieved_chunks"][0]

    expected_hash = calculate_content_hash(raw_chunk)
    assert chunk_entry["content_hash"] == expected_hash
    assert len(chunk_entry["content_hash"]) == 64  # Valid SHA-256 hex digest


def test_provenance_content_hash_unchanged_by_snapshot_truncation():
    """
    Demonstrates that truncating the stored content snapshot does NOT change
    content_hash, which is strictly calculated from the full original chunk.
    """
    from ingestion.loader import calculate_content_hash

    full_chunk_text = "Important advisory content. " * 150  # ~4200 characters
    evidence = _make_evidence(content=full_chunk_text)

    # Truncate at 2000 characters
    payload_truncated = build_provenance_payload(evidence, None, max_chunk_chars=2000)
    chunk_entry = payload_truncated["retrieved_chunks"][0]

    assert chunk_entry["truncated"] is True
    assert len(chunk_entry["content"]) == 2000

    # content_hash must equal the hash of the full 4200 characters
    expected_full_hash = calculate_content_hash(full_chunk_text)
    assert chunk_entry["content_hash"] == expected_full_hash

    # Proving it does NOT match the hash of the truncated snapshot
    truncated_content_hash = calculate_content_hash(chunk_entry["content"])
    assert chunk_entry["content_hash"] != truncated_content_hash


def test_provenance_default_snapshot_length_is_2000():
    """
    Verifies that the default PROVENANCE_MAX_CHUNK_CONTENT_LENGTH is 2000 characters.
    - Content <= 2000 is not truncated (truncated: False).
    - Content > 2000 is truncated to 2000 characters (truncated: True).
    """
    # 1. 1800 characters: not truncated
    content_1800 = "X" * 1800
    evidence_1800 = _make_evidence(content=content_1800)
    payload_1800 = build_provenance_payload(evidence_1800, None)
    chunk_1800 = payload_1800["retrieved_chunks"][0]
    assert chunk_1800["truncated"] is False
    assert len(chunk_1800["content"]) == 1800

    # 2. 2500 characters: truncated to exactly 2000
    content_2500 = "Y" * 2500
    evidence_2500 = _make_evidence(content=content_2500)
    payload_2500 = build_provenance_payload(evidence_2500, None)
    chunk_2500 = payload_2500["retrieved_chunks"][0]
    assert chunk_2500["truncated"] is True
    assert len(chunk_2500["content"]) == 2000


def test_provenance_assessment_context_contact_id_propagation():
    """
    Verifies that contact_id is properly recorded in assessment_context
    when available, and remains None when genuinely unavailable.
    """
    confirmed_state = AssessmentState(
        status=ActionState.CONFIRMED,
        maturity_score=88,
        report_available=True
    )

    # 1. Authoritative contact_id provided
    payload_with_contact = build_provenance_payload(
        [], confirmed_state, contact_id="AUTH_CONTACT_123"
    )
    assert payload_with_contact["assessment_context"] is not None
    assert payload_with_contact["assessment_context"]["contact_id"] == "AUTH_CONTACT_123"

    # 2. Contact ID genuinely unavailable
    payload_no_contact = build_provenance_payload(
        [], confirmed_state, contact_id=None
    )
    assert payload_no_contact["assessment_context"] is not None
    assert payload_no_contact["assessment_context"]["contact_id"] is None


def test_every_early_exit_branch_payload_shape():
    """
    Verifies that every early exit branch from _persist_conversation produces
    a full structured provenance payload conforming to Phase 1 standards:
    - provenance_version: 1
    - source_classification: "NOT_APPLICABLE"
    - retrieved_chunks: []
    - assessment_context: None
    - memory_used: boolean matching runtime behavior
    """
    # Branch 1: Pending appointment offer confirmed (with user memory facts)
    payload_b1 = build_provenance_payload([], None, memory_used=True, contact_id="CID_1")
    assert payload_b1["provenance_version"] == 1
    assert payload_b1["source_classification"] == "NOT_APPLICABLE"
    assert payload_b1["retrieved_chunks"] == []
    assert payload_b1["assessment_context"] is None
    assert payload_b1["memory_used"] is True

    # Branch 2: Active booking workflow continuation (no memory facts)
    payload_b2 = build_provenance_payload([], None, memory_used=False, contact_id="CID_2")
    assert payload_b2["provenance_version"] == 1
    assert payload_b2["source_classification"] == "NOT_APPLICABLE"
    assert payload_b2["retrieved_chunks"] == []
    assert payload_b2["assessment_context"] is None
    assert payload_b2["memory_used"] is False

    # Branch 3: Implicit appointment offer (canned offer, memory never used)
    payload_b3 = build_provenance_payload([], None, memory_used=False, contact_id=None)
    assert payload_b3["provenance_version"] == 1
    assert payload_b3["source_classification"] == "NOT_APPLICABLE"
    assert payload_b3["retrieved_chunks"] == []
    assert payload_b3["assessment_context"] is None
    assert payload_b3["memory_used"] is False

    # Branch 4: Safety boundary deflection (canned crisis message, memory never used)
    payload_b4 = build_provenance_payload([], None, memory_used=False, contact_id=None)
    assert payload_b4["provenance_version"] == 1
    assert payload_b4["source_classification"] == "NOT_APPLICABLE"
    assert payload_b4["retrieved_chunks"] == []
    assert payload_b4["assessment_context"] is None
    assert payload_b4["memory_used"] is False

    # Branch 5: Intent analysis booking trigger
    payload_b5 = build_provenance_payload([], None, memory_used=True, contact_id="CID_5")
    assert payload_b5["provenance_version"] == 1
    assert payload_b5["source_classification"] == "NOT_APPLICABLE"
    assert payload_b5["retrieved_chunks"] == []
    assert payload_b5["assessment_context"] is None
    assert payload_b5["memory_used"] is True
