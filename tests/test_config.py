import os
from pydantic import SecretStr
from app.core.config import Settings


def test_settings_default_values():
    """Verify settings loads defaults and wraps API keys in SecretStr."""
    settings = Settings()
    assert settings.PROJECT_NAME == "AI Conversation Engine"
    assert settings.EMBEDDING_DIMENSION == 1536
    assert isinstance(settings.OPENROUTER_API_KEY, SecretStr)


def test_settings_env_override(monkeypatch):
    """Verify environment variables override default settings."""
    monkeypatch.setenv("PROJECT_NAME", "Custom Engine")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "768")
    settings = Settings()
    assert settings.PROJECT_NAME == "Custom Engine"
    assert settings.EMBEDDING_DIMENSION == 768
