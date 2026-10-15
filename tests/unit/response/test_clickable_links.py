"""Tests for clickable links, safe URLs, and markdown link rendering."""

import re
from urllib.parse import urlparse
import pytest

from app.response.prompt_loader import PromptLoader


def is_safe_url(url: str) -> bool:
    """Validate that a URL uses safe http or https scheme and is well-formed."""
    if not url:
        return False
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def extract_markdown_links(text: str) -> list[tuple[str, str]]:
    """Extract (anchor_text, url) pairs from markdown text."""
    pattern = r"\[([^\]]+)\]\((https?://[^\s\)]+)\)"
    return re.findall(pattern, text)


def test_canonical_prompt_contains_clickable_link_rules():
    """Verify response generation prompt mandates clickable descriptive markdown links."""
    prompt = PromptLoader().load()
    assert "H. Published content, podcasts, interviews, and official links:" in prompt
    assert "Render all URLs as clickable Markdown hyperlinks with descriptive link text" in prompt
    assert "Link directly to the specific episode, video, or article rather than a generic homepage" in prompt
    assert "Preserve the exact verified destination URL" in prompt
    assert "Never invent, modify, truncate, or hallucinate URLs" in prompt


def test_safe_url_validation():
    """Verify safe URL validator allows only http/https and rejects unsafe schemes."""
    assert is_safe_url("https://nav.ac/cmc24") is True
    assert is_safe_url("http://example.com/podcast") is True
    assert is_safe_url("https://www.navthethi.com/blog/2026/05/how-ai-creates-full-stack-customer-experience-from-legacy-systems-to-hyper-personalization.html") is True

    # Dangerous schemes must be rejected
    assert is_safe_url("javascript:alert(1)") is False
    assert is_safe_url("data:text/html;base64,PHNjcmlwdD4=") is False
    assert is_safe_url("vbscript:msgbox(1)") is False
    assert is_safe_url("file:///etc/passwd") is False
    assert is_safe_url("") is False


def test_markdown_link_extraction_and_descriptive_text():
    """Verify markdown link parsing extracts descriptive link text and verified URL."""
    sample_response = (
        "The podcast featuring Rhona Bradshaw focuses on customer experience in digital transformation. "
        "You can [watch the full podcast on YouTube](https://nav.ac/cmc24)."
    )
    links = extract_markdown_links(sample_response)
    assert len(links) == 1
    anchor_text, url = links[0]
    assert anchor_text == "watch the full podcast on YouTube"
    assert url == "https://nav.ac/cmc24"
    assert is_safe_url(url) is True


def test_frontend_format_message_integration():
    """Verify node.js frontend test passes successfully."""
    import subprocess
    result = subprocess.run(
        ["node", "tests/unit/frontend/test_format_message.js"],
        capture_output=True,
        text=True
    )
    assert result.returncode == 0, f"Frontend formatMessage tests failed: {result.stderr}"
    assert "ALL FRONTEND JAVASCRIPT FORMATTING TESTS PASSED" in result.stdout
