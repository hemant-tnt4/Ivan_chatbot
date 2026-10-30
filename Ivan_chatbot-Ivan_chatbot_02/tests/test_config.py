import pytest
from pydantic import SecretStr

from app.api.v1.dependencies import validate_auth_configuration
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


def test_auth_configuration_requires_key_outside_development():
    settings = Settings(
        ENVIRONMENT="production",
        IVAN_API_KEY=SecretStr(""),
        IVAN_AUTH_DISABLED=False,
        _env_file=None
    )

    with pytest.raises(RuntimeError, match="IVAN_API_KEY must be configured"):
        validate_auth_configuration(settings)


def test_auth_configuration_rejects_disabled_auth_outside_development():
    settings = Settings(
        ENVIRONMENT="production",
        IVAN_API_KEY=SecretStr("configured-key"),
        IVAN_AUTH_DISABLED=True,
        _env_file=None
    )

    with pytest.raises(RuntimeError, match="only be enabled in development"):
        validate_auth_configuration(settings)
