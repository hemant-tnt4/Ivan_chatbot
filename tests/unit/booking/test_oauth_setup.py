from pathlib import Path

from app.booking import oauth_setup


def test_update_env_file_preserves_other_settings_and_updates_oauth_values(
    tmp_path: Path,
    monkeypatch
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATABASE_URL=postgresql+asyncpg://localhost/ivan\n"
        "GOOGLE_CLIENT_ID=old-client\n"
        "GOOGLE_CLIENT_ID=duplicate-client\n",
        encoding="utf-8"
    )
    monkeypatch.setattr(oauth_setup, "_require_ignored_env_file", lambda _path: None)

    oauth_setup.update_env_file(
        env_file,
        {
            "GOOGLE_CLIENT_ID": "new-client",
            "GOOGLE_CLIENT_SECRET": "test-secret",
            "GOOGLE_REFRESH_TOKEN": "test-refresh-token",
            "GOOGLE_CALENDAR_ID": "primary"
        }
    )

    contents = env_file.read_text(encoding="utf-8")
    assert "DATABASE_URL=postgresql+asyncpg://localhost/ivan" in contents
    assert contents.count("GOOGLE_CLIENT_ID=") == 1
    assert 'GOOGLE_CLIENT_ID="new-client"' in contents
    assert 'GOOGLE_CLIENT_SECRET="test-secret"' in contents
    assert 'GOOGLE_REFRESH_TOKEN="test-refresh-token"' in contents
    assert 'GOOGLE_CALENDAR_ID="primary"' in contents
