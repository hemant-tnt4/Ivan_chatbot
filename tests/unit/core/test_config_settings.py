import pytest
from app.core.config import Settings

def test_config_rejects_openrouter_free():
    """Verify that openrouter/free is rejected by Settings."""
    with pytest.raises(ValueError, match="cannot be 'openrouter/free' or contain a wildcard"):
        Settings(DEFAULT_LLM_MODEL="openrouter/free")

def test_config_rejects_wildcard():
    """Verify that wildcard model names are rejected."""
    with pytest.raises(ValueError, match="cannot be 'openrouter/free' or contain a wildcard"):
        Settings(DEFAULT_LLM_MODEL="openrouter/*")

def test_config_accepts_valid_model():
    """Verify that valid models are accepted."""
    settings = Settings(
        DEFAULT_LLM_MODEL="openai/gpt-4o-mini",
        INTENT_ANALYZER_MODEL="openai/gpt-6-luna"
    )
    assert settings.DEFAULT_LLM_MODEL == "openai/gpt-4o-mini"
    assert settings.INTENT_ANALYZER_MODEL == "openai/gpt-6-luna"


def test_config_rejects_invalid_intent_analyzer_model():
    """Verify that wildcard model names are rejected for INTENT_ANALYZER_MODEL."""
    with pytest.raises(ValueError, match="cannot be 'openrouter/free' or contain a wildcard"):
        Settings(INTENT_ANALYZER_MODEL="openrouter/*")
