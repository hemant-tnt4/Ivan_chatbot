from app.orchestration.qa_orchestrator import ConversationQAOrchestrator


def test_shared_response_finalizer_enforces_assessment_naming_idempotently():
    generated = (
        "Strategic Maturity Assessment establishes a baseline. "
        "The Strategic Maturity Assessment then identifies gaps."
    )

    finalized = ConversationQAOrchestrator._sanitize_response_text(generated)

    assert finalized == (
        "Strategic Maturity Assessment establishes a baseline. "
        "The assessment then identifies gaps."
    )
    assert ConversationQAOrchestrator._sanitize_response_text(finalized) == finalized


def test_shared_response_finalizer_preserves_framework_title_and_urls():
    generated = (
        "Strategic Maturity Assessment Framework (SMAF) is the methodology. "
        "Strategic Maturity Assessment applies it. "
        "Strategic Maturity Assessment details are at https://example.test/Strategic-Maturity-Assessment."
    )

    assert ConversationQAOrchestrator._sanitize_response_text(generated) == (
        "Strategic Maturity Assessment Framework (SMAF) is the methodology. "
        "Strategic Maturity Assessment applies it. "
        "The assessment details are at https://example.test/Strategic-Maturity-Assessment."
    )
