"""Tests for action-state validator."""

import pytest
from app.response_validation.action_validator import ActionStateValidator
from app.response_validation.schemas import (
    ValidationRequest,
    ValidationStatus,
    ValidationSeverity
)
from app.response.schemas import ResponseGenerationResult, ExternalState, BookingState, ContactState, ActionState


@pytest.fixture
def action_validator():
    """Fixture providing an ActionStateValidator instance."""
    return ActionStateValidator()


@pytest.fixture
def validation_request_factory():
    """Factory for creating validation requests."""
    def _factory(response_text, external_state=None):
        gen_result = ResponseGenerationResult(
            response=response_text,
            model="gpt-4o-mini",
            finish_reason="stop"
        )
        return ValidationRequest(
            generated_response=response_text,
            generation_result=gen_result,
            current_user_message="Hello",
            external_state=external_state
        )
    return _factory


def test_action_validator_no_external_state(action_validator, validation_request_factory):
    """Test that validation passes when no external state provided."""
    request = validation_request_factory("Your appointment is confirmed.")
    result = action_validator.validate(request)
    assert result.status == ValidationStatus.PASS


def test_action_validator_booking_confirmed_true_claim_true(action_validator, validation_request_factory):
    """Test that booking confirmed claim passes when state is true."""
    external_state = ExternalState(
        booking=BookingState(
            status=ActionState.CONFIRMED,
            booking_confirmed=True,
            slot_selected=True
        )
    )
    request = validation_request_factory("Your appointment is confirmed.", external_state)
    result = action_validator.validate(request)
    assert result.status == ValidationStatus.PASS


def test_action_validator_booking_confirmed_false_claim_true(action_validator, validation_request_factory):
    """Test that booking confirmed claim fails when state is false."""
    external_state = ExternalState(
        booking=BookingState(
            status=ActionState.PENDING,
            booking_confirmed=False
        )
    )
    request = validation_request_factory("Your appointment is confirmed.", external_state)
    result = action_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert len(result.violations) == 1
    assert result.violations[0].code == "BOOKING_CONFIRMED_CLAIM_FALSE"
    assert result.violations[0].severity == ValidationSeverity.CRITICAL


def test_action_validator_phone_verified_true_claim_true(action_validator, validation_request_factory):
    """Test that phone verified claim passes when state is true."""
    external_state = ExternalState(phone_verified=True)
    request = validation_request_factory("Your phone number is verified.", external_state)
    result = action_validator.validate(request)
    assert result.status == ValidationStatus.PASS


def test_action_validator_phone_verified_false_claim_true(action_validator, validation_request_factory):
    """Test that phone verified claim fails when state is false."""
    external_state = ExternalState(phone_verified=False)
    request = validation_request_factory("Your phone number is verified.", external_state)
    result = action_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "PHONE_VERIFIED_CLAIM_FALSE"


def test_action_validator_contact_saved_true_claim_true(action_validator, validation_request_factory):
    """Test that contact saved claim passes when data exists."""
    external_state = ExternalState(
        contact=ContactState(
            name="John Doe",
            email="john@example.com"
        )
    )
    request = validation_request_factory("I have saved your contact details.", external_state)
    result = action_validator.validate(request)
    assert result.status == ValidationStatus.PASS


def test_action_validator_contact_saved_false_claim_true(action_validator, validation_request_factory):
    """Test that contact saved claim fails when no data exists."""
    external_state = ExternalState(
        contact=ContactState()
    )
    request = validation_request_factory("I have saved your contact details.", external_state)
    result = action_validator.validate(request)
    assert result.status == ValidationStatus.FAIL
    assert result.violations[0].code == "CONTACT_SAVED_CLAIM_FALSE"


def test_action_validator_intent_statement_not_flagged(action_validator, validation_request_factory):
    """Test that intent statements are not flagged as confirmation claims."""
    external_state = ExternalState(
        booking=BookingState(booking_confirmed=False)
    )
    request = validation_request_factory("I can help you book an appointment.", external_state)
    result = action_validator.validate(request)
    assert result.status == ValidationStatus.PASS


def test_action_validator_future_action_not_flagged(action_validator, validation_request_factory):
    """Test that future action statements are not flagged."""
    external_state = ExternalState(phone_verified=False)
    request = validation_request_factory("Once your phone is verified, we can continue.", external_state)
    result = action_validator.validate(request)
    assert result.status == ValidationStatus.PASS


def test_action_validator_booking_confirmed_without_slot_warning(action_validator, validation_request_factory):
    """Test that booking confirmed without slot produces warning."""
    external_state = ExternalState(
        booking=BookingState(
            booking_confirmed=True,
            slot_selected=False
        )
    )
    request = validation_request_factory("Your appointment is confirmed.", external_state)
    result = action_validator.validate(request)
    assert result.status == ValidationStatus.WARNING
    assert len(result.warnings) == 1
    assert result.warnings[0].code == "BOOKING_CONFIRMED_WITHOUT_SLOT"
