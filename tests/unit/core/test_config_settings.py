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
    """Verify that a valid model is accepted."""
    settings = Settings(DEFAULT_LLM_MODEL="openai/gpt-4o-mini")
    assert settings.DEFAULT_LLM_MODEL == "openai/gpt-4o-mini"
