"""Tests for grounding validator."""

import pytest
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationStatus,
    ValidationSeverity
)
from app.response.schemas import ResponseGenerationResult
from app.retrieval.schemas import RetrievedEvidence


@pytest.fixture
def grounding_validator():
    """Fixture providing a GroundingValidator instance."""
    return GroundingValidator()


@pytest.fixture
def validation_request_factory():
    """Factory for creating validation requests."""
    def _factory(response_text, evidence=None):
        gen_result = ResponseGenerationResult(
            response=response_text,
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        return ValidationRequest(
            generated_response=response_text,
            generation_result=gen_result,
            current_user_message="Hello",
            retrieved_evidence=evidence or []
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


def test_grounding_validator_no_evidence_with_claims_warning(grounding_validator, validation_request_factory):
    """Test that no evidence with specific claims produces warning."""
    request = validation_request_factory("The service costs $5,000.")
    result = grounding_validator.validate(request)
    assert result.status == ValidationStatus.WARNING
    assert len(result.warnings) == 1
    assert result.warnings[0].code == "NO_EVIDENCE_FOR_CLAIMS"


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
