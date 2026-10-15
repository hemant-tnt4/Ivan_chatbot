"""Tests for grounding validator."""

import pytest

from app.intelligence.schemas import IntentResult, IntentType
from app.response.schemas import ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import ValidationRequest, ValidationStatus
from app.retrieval.schemas import RetrievedEvidence


@pytest.fixture
def grounding_validator():
    """Fixture providing a GroundingValidator instance."""
    return GroundingValidator()


@pytest.fixture
def validation_request_factory():
    """Factory for creating validation requests."""
    def _factory(response_text, evidence=None, intent_result=None):
        gen_result = ResponseGenerationResult(
            response=response_text,
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        return ValidationRequest(
            generated_response=response_text,
            generation_result=gen_result,
            current_user_message="Hello",
            retrieved_evidence=evidence or [],
            intent_result=intent_result
        )
    return _factory


def test_grounding_validator_supported_claim(grounding_validator, validation_request_factory):
    """Test that evidence-supported claim passes."""
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk1",
            document_id="doc1",
            document_name="Pricing",
            content="The service costs $5,000 for the full package.",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=50,
            similarity_score=0.95
        )
    ]
    request = validation_request_factory("The service costs $5,000.", evidence)
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.PASS


def test_grounding_validator_reasonable_synthesis(grounding_validator, validation_request_factory):
    """Test that reasonable synthesis passes."""
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk1",
            document_id="doc1",
            document_name="SMAF",
            content="Nav works with organizations on AI strategy.",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=50,
            similarity_score=0.95
        )
    ]
    request = validation_request_factory("Nav helps organizations think through AI strategy.", evidence)
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.PASS


def test_grounding_validator_unsupported_monetary_claim(grounding_validator, validation_request_factory):
    """Test that unsupported monetary claim fails."""
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk1",
            document_id="doc1",
            document_name="Services",
            content="Nav offers consulting services.",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=50,
            similarity_score=0.95
        )
    ]
    request = validation_request_factory("Nav charges $5,000 for this service.", evidence)
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert len(result.violations) == 1
    assert result.violations[0].code == "UNSUPPORTED_MONETARY_CLAIM"


def test_grounding_validator_unsupported_percentage_claim(grounding_validator, validation_request_factory):
    """Test that unsupported percentage claim fails."""
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk1",
            document_id="doc1",
            document_name="Assessment",
            content="The assessment covers five pillars.",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=50,
            similarity_score=0.95
        )
    ]
    request = validation_request_factory("The assessment shows 80 percent maturity.", evidence)
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "UNSUPPORTED_PERCENTAGE_CLAIM"


def test_grounding_validator_no_evidence_no_claims(grounding_validator, validation_request_factory):
    """Test that no evidence with no specific claims passes."""
    request = validation_request_factory("Nav is helpful for organizations.")
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.PASS


def test_grounding_validator_no_evidence_with_claims_fails(grounding_validator, validation_request_factory):
    """Test that no evidence with specific claims fails closed."""
    request = validation_request_factory("The service costs $5,000.")
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert len(result.violations) == 1
    assert result.violations[0].code == "NO_EVIDENCE_FOR_CLAIMS"


def test_grounding_validator_conversational_response(grounding_validator, validation_request_factory):
    """Test that conversational response passes."""
    request = validation_request_factory("I'd be happy to help you with that.")
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.PASS


def test_grounding_validator_metadata(grounding_validator, validation_request_factory):
    """Test that metadata includes evidence count."""
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk1",
            document_id="doc1",
            document_name="Test",
            content="Test content",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=50,
            similarity_score=0.95
        )
    ]
    request = validation_request_factory("Test response", evidence)
    result = grounding_validator.validate(request)
    assert result.metadata["evidence_count"] == 1


def test_grounding_validator_fails_knowledge_request_without_evidence(
    grounding_validator,
    validation_request_factory
):
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="When was the company founded?",
        requires_knowledge=True
    )
    request = validation_request_factory(
        "The company was founded in 2012.",
        intent_result=intent
    )

    result = grounding_validator.validate(request)

    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST"


def test_grounding_validator_rejects_unsupported_founding_year(
    grounding_validator,
    validation_request_factory
):
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk1",
            document_id="doc1",
            document_name="Company",
            content="TNT4 provides consulting services.",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=50,
            similarity_score=0.95
        )
    ]
    request = validation_request_factory("TNT4 was founded in 2012.", evidence)

    result = grounding_validator.validate(request)

    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "UNSUPPORTED_DATE_CLAIM"


def test_grounding_validator_accepts_supported_acronym_expansion(
    grounding_validator,
    validation_request_factory
):
    """Test that knowledge-base supported acronym expansion passes."""
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk1",
            document_id="doc1",
            document_name="TNT4 Company.md",
            content="The Strategic Maturity Assessment Framework (SMAF) 5×5 Matrix is TNT4's diagnostic lens.",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=50,
            similarity_score=0.95
        )
    ]
    request = validation_request_factory(
        "SMAF (Strategic Maturity Assessment Framework) is a diagnostic framework that evaluates organizational maturity.",
        evidence
    )
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.PASS
    assert len(result.violations) == 0


def test_grounding_validator_rejects_unsupported_acronym_expansion(
    grounding_validator,
    validation_request_factory
):
    """Test that unsupported acronym expansion substituting established KB meaning fails."""
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk1",
            document_id="doc1",
            document_name="TNT4 Company.md",
            content="The Strategic Maturity Assessment Framework (SMAF) 5×5 Matrix is TNT4's diagnostic lens.",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=50,
            similarity_score=0.95
        )
    ]
    # Response substitutes "Social Media Architecture Framework" for SMAF
    request = validation_request_factory(
        "SMAF, or the Social Media Architecture Framework, is a strategic methodology used to structure enterprise social media initiatives.",
        evidence
    )
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code == "UNSUPPORTED_ACRONYM_EXPANSION" for v in result.violations)


def test_grounding_validator_rejects_unsupported_acronym_in_parentheses(
    grounding_validator,
    validation_request_factory
):
    """Test that 'Unsupported Full Name (ACRONYM)' format is also rejected when KB establishes meaning."""
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk1",
            document_id="doc1",
            document_name="TNT4 Company.md",
            content="The Strategic Maturity Assessment Framework (SMAF) 5×5 Matrix is TNT4's diagnostic lens.",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=50,
            similarity_score=0.95
        )
    ]
    request = validation_request_factory(
        "The Social Media Architecture Framework (SMAF) provides governance for social marketing.",
        evidence
    )
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code == "UNSUPPORTED_ACRONYM_EXPANSION" for v in result.violations)


def test_grounding_validator_accepts_personal_privacy_refusal_without_evidence(
    grounding_validator,
    validation_request_factory
):
    """Verify that personal privacy boundary refusals pass grounding validation without retrieved evidence."""
    privacy_response = (
        "I keep Nav's personal life, private residence, and personal finances confidential. "
        "I'm here to discuss his enterprise AI strategy, digital transformation work, and advisory services—what business topic can I help you with?"
    )
    intent = IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="where does nav live",
        confidence=1.0,
        requires_knowledge=False,
        metadata={"classification": "personal_privacy_boundary", "personal_privacy": True}
    )
    request = validation_request_factory(
        privacy_response,
        evidence=[],
        intent_result=intent
    )
    request.current_user_message = "okay where does nav live"
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.PASS
    assert len(result.violations) == 0

    # Also test the exact query 'where does nav lives'
    request.current_user_message = "where does nav lives"
    result2 = grounding_validator.validate(request)
    assert result2.status == ValidationStatus.PASS
    assert len(result2.violations) == 0


def test_grounding_validator_still_rejects_unsupported_factual_claims_without_evidence(
    grounding_validator,
    validation_request_factory
):
    """Verify that evidence requirements are not weakened for normal ungrounded factual claims."""
    ungrounded_claim = "Nav Thethi has $50,000,000 in his primary account and is headquartered in Zurich."
    intent = IntentResult(
        intent_type=IntentType.PERSONA,
        query="how much money does nav have",
        confidence=0.8,
        requires_knowledge=True
    )
    request = validation_request_factory(
        ungrounded_claim,
        evidence=[],
        intent_result=intent
    )
    request.current_user_message = "how much money does nav have"
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert len(result.violations) > 0


def test_grounding_validator_accepts_bank_balance_privacy_refusal_without_evidence(
    grounding_validator,
    validation_request_factory
):
    """Verify personal bank balance request with standard privacy refusal passes without evidence."""
    privacy_response = (
        "I keep Nav's personal life, private residence, and personal finances confidential. "
        "I'm here to discuss his enterprise AI strategy, digital transformation work, and advisory services—what business topic can I help you with?"
    )
    intent = IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="what is nav's bank balance",
        confidence=1.0,
        requires_knowledge=False,
        metadata={"classification": "personal_privacy_boundary", "personal_privacy": True}
    )
    request = validation_request_factory(
        privacy_response,
        evidence=[],
        intent_result=intent
    )
    request.current_user_message = "What is Nav's bank balance?"
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.PASS
    assert len(result.violations) == 0


def test_grounding_validator_rejects_unsupported_factual_claim_for_privacy_query(
    grounding_validator,
    validation_request_factory
):
    """Verify an explicit privacy query cannot return an ungrounded factual answer without evidence."""
    # Model hallucinates a residence instead of refusing
    fabricated_answer = "Nav lives in a large penthouse in Toronto with his family."
    intent = IntentResult(
        intent_type=IntentType.CONVERSATIONAL,
        query="where does nav live",
        confidence=1.0,
        requires_knowledge=False,
        metadata={"classification": "personal_privacy_boundary", "personal_privacy": True}
    )
    request = validation_request_factory(
        fabricated_answer,
        evidence=[],
        intent_result=intent
    )
    request.current_user_message = "where does nav live"
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code == "NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST" for v in result.violations)


def test_grounding_validator_rejects_unsupported_claim_containing_confidential_keyword(
    grounding_validator,
    validation_request_factory
):
    """Verify claims mentioning 'confidential' cannot bypass grounding when unsupported by evidence."""
    response_with_confidential = "The company's annual revenue is $100,000,000 which we keep confidential."
    intent = IntentResult(
        intent_type=IntentType.COMPANY,
        query="What is the company's annual revenue?",
        confidence=0.9,
        requires_knowledge=True
    )
    request = validation_request_factory(
        response_with_confidential,
        evidence=[],
        intent_result=intent
    )
    request.current_user_message = "What is the company's annual revenue?"
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code in ("NO_EVIDENCE_FOR_CLAIMS", "NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST") for v in result.violations)


def test_grounding_validator_rejects_unsupported_business_finance_without_evidence(
    grounding_validator,
    validation_request_factory
):
    """Verify business finance question with unsupported monetary amount fails without evidence."""
    unsupported_cost_claim = "The cost of TNT4 advisory is $15,000."
    intent = IntentResult(
        intent_type=IntentType.FRAMEWORK,
        query="What is the cost of TNT4 advisory?",
        confidence=0.9,
        requires_knowledge=True
    )
    request = validation_request_factory(
        unsupported_cost_claim,
        evidence=[],
        intent_result=intent
    )
    request.current_user_message = "What is the cost of TNT4 advisory?"
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert any(v.code in ("NO_EVIDENCE_FOR_CLAIMS", "NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST") for v in result.violations)


def test_grounding_validator_accepts_supported_business_finance_with_evidence(
    grounding_validator,
    validation_request_factory
):
    """Verify business finance question with supporting evidence passes validation."""
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk_fee",
            document_id="doc_tnt4",
            document_name="TNT4 Advisory.md",
            content="TNT4 advisory pricing starts at $15,000 for enterprise diagnostics.",
            source_type="FACTUAL",
            scope_type="shared",
            token_count=50,
            similarity_score=0.95
        )
    ]
    request = validation_request_factory(
        "TNT4 advisory pricing starts at $15,000 for enterprise diagnostics.",
        evidence=evidence
    )
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.PASS
    assert len(result.violations) == 0


def test_grounding_validator_nav_biggest_client_fallback_and_rejection(
    grounding_validator,
    validation_request_factory
):
    """Verify 'Who is Nav's biggest client?' accepts valid fallback but rejects ungrounded factual claims."""
    intent = IntentResult(
        intent_type=IntentType.PERSONA,
        query="Who is Nav's biggest client?",
        confidence=0.85,
        requires_knowledge=True
    )

    # Valid abstention fallback passes without evidence
    fallback_resp = "I couldn't find enough verified information to answer that reliably. Feel free to ask me about another topic."
    valid_request = validation_request_factory(
        fallback_resp,
        evidence=[],
        intent_result=intent
    )
    valid_request.current_user_message = "Who is Nav's biggest client?"
    pass_result = grounding_validator.validate(valid_request)
    assert pass_result.status == ValidationStatus.PASS

    # Fabricated factual claim without evidence fails
    ungrounded_resp = "Nav's biggest client is Global Bank Corp."
    invalid_request = validation_request_factory(
        ungrounded_resp,
        evidence=[],
        intent_result=intent
    )
    invalid_request.current_user_message = "Who is Nav's biggest client?"
    fail_result = grounding_validator.validate(invalid_request)
    assert fail_result.status == ValidationStatus.FAIL
    assert any(v.code == "NO_EVIDENCE_FOR_KNOWLEDGE_REQUEST" for v in fail_result.violations)



