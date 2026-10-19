"""Run Google Calendar's local OAuth flow and save credentials to ignored .env."""

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

from app.booking.calendar import GoogleCalendarProvider


def _require_ignored_env_file(env_file: Path) -> None:
    try:
        ignored = subprocess.run(
            ["git", "check-ignore", "--quiet", str(env_file.name)],
            cwd=env_file.parent,
            check=False,
            capture_output=True
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Git is required to verify that .env is ignored.") from exc
    if ignored.returncode != 0:
        raise RuntimeError(
            "Refusing to store OAuth credentials: .env must be ignored by Git."
        )


def update_env_file(env_file: Path, values: dict[str, str]) -> None:
    """Atomically update selected .env values without printing credentials."""
    _require_ignored_env_file(env_file)
    original = env_file.read_text(encoding="utf-8") if env_file.exists() else ""
    newline = "\r\n" if "\r\n" in original else "\n"
    lines = original.splitlines()
    updated_keys: set[str] = set()
    output = []

    for line in lines:
        match = re.match(r"^\s*([A-Z0-9_]+)\s*=", line)
        key = match.group(1) if match else None
        if key not in values:
            output.append(line)
        elif key not in updated_keys:
            escaped = values[key].replace("\\", "\\\\").replace('"', '\\"')
            output.append(f'{key}="{escaped}"')
            updated_keys.add(key)

    for key, value in values.items():
        if key not in updated_keys:
            escaped = value.replace("\\", "\\\\").replace('"', '\\"')
            output.append(f'{key}="{escaped}"')

    content = newline.join(output) + newline
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=env_file.parent,
            prefix=".env.oauth.",
            suffix=".tmp",
            delete=False
        ) as temporary_file:
            temporary_file.write(content)
            temporary_path = Path(temporary_file.name)
        os.replace(temporary_path, env_file)
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Authorize Nav's Google Calendar and store credentials in .env."
    )
    parser.add_argument(
        "--client-secrets",
        required=True,
        type=Path,
        help="Path to the OAuth Desktop app JSON downloaded from Google Cloud."
    )
    parser.add_argument(
        "--calendar-id",
        default="primary",
        help="Calendar ID to configure (default: primary)."
    )
    args = parser.parse_args()

    if not args.client_secrets.is_file():
        parser.error("--client-secrets must point to the downloaded OAuth JSON file.")

    env_file = Path.cwd() / ".env"
    if not env_file.is_file():
        parser.error("Create .env from .env.example before running OAuth setup.")
    _require_ignored_env_file(env_file)

    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:
        raise RuntimeError(
            "OAuth helper dependency missing; install project dependencies first."
        ) from exc

    flow = InstalledAppFlow.from_client_secrets_file(
        str(args.client_secrets.resolve()),
        scopes=list(GoogleCalendarProvider.SCOPES)
    )
    credentials = flow.run_local_server(
        host="localhost",
        port=0,
        open_browser=True,
        authorization_prompt_message="Authorize Google Calendar in your browser: {url}",
        success_message="Google Calendar authorization is complete. You may close this tab.",
        access_type="offline",
        prompt="consent"
    )
    if not credentials.refresh_token:
        raise RuntimeError(
            "Google returned no refresh token. Revoke the previous grant and rerun consent."
        )

    client_config = flow.client_config
    update_env_file(
        env_file,
        {
            "GOOGLE_CLIENT_ID": client_config["client_id"],
            "GOOGLE_CLIENT_SECRET": client_config["client_secret"],
            "GOOGLE_REFRESH_TOKEN": credentials.refresh_token,
            "GOOGLE_CALENDAR_ID": args.calendar_id
        }
    )
    print("Google Calendar credentials saved to the Git-ignored .env file.")
    print("Restart the Ivan API to load the new credentials.")


if __name__ == "__main__":
    main()
