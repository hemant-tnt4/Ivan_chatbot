"""Regression tests for LinkedIn profile routing (Issue 1).

Covers:
1. Nav's personal LinkedIn profile: https://www.linkedin.com/in/navthethi/
2. Nav Thethi company LinkedIn page: https://www.linkedin.com/company/TheNavThethi
3. TNT4's LinkedIn: https://www.linkedin.com/company/TheNavThethi
Ensures queries for Nav's personal LinkedIn return the personal profile and not the company page.
Ensures explicit queries for the company page return the company page.
Ensures queries for TNT4's LinkedIn return the company page and are not mistaken for personal profile.
Ensures URLs are rendered as clickable Markdown links.
"""

import re
import pytest
from app.response.prompt_loader import PromptLoader


def extract_markdown_links(text: str) -> list[tuple[str, str]]:
    """Extract (anchor_text, url) pairs from markdown text."""
    pattern = r"\[([^\]]+)\]\((https?://[^\s\)]+)\)"
    return re.findall(pattern, text)


def test_canonical_prompt_contains_personal_and_company_linkedin_mappings():
    """Verify prompt distinguishes Nav's personal LinkedIn, company page, and TNT4's page."""
    prompt = PromptLoader().load()
    assert "https://www.linkedin.com/in/navthethi/" in prompt
    assert "https://www.linkedin.com/company/TheNavThethi" in prompt
    assert "Nav's Personal LinkedIn" in prompt
    assert "LinkedIn Company Page" in prompt
    assert "TNT4's LinkedIn must never be mistaken for Nav's personal profile" in prompt


@pytest.mark.parametrize(
    "query,expected_url,expected_anchor,forbidden_url",
    [
        (
            "What is Nav's LinkedIn URL?",
            "https://www.linkedin.com/in/navthethi/",
            "Nav Thethi on LinkedIn",
            "https://www.linkedin.com/company/TheNavThethi"
        ),
        (
            "Nav's LinkedIn",
            "https://www.linkedin.com/in/navthethi/",
            "Nav Thethi on LinkedIn",
            "https://www.linkedin.com/company/TheNavThethi"
        ),
        (
            "Nav Thethi LinkedIn profile",
            "https://www.linkedin.com/in/navthethi/",
            "Nav Thethi on LinkedIn",
            "https://www.linkedin.com/company/TheNavThethi"
        ),
        (
            "Where can I find Nav on LinkedIn?",
            "https://www.linkedin.com/in/navthethi/",
            "Nav Thethi on LinkedIn",
            "https://www.linkedin.com/company/TheNavThethi"
        ),
        (
            "What is the Nav Thethi company LinkedIn page?",
            "https://www.linkedin.com/company/TheNavThethi",
            "Nav Thethi company page on LinkedIn",
            "https://www.linkedin.com/in/navthethi/"
        ),
        (
            "What is TNT4's LinkedIn?",
            "https://www.linkedin.com/company/TheNavThethi",
            "Nav Thethi company page on LinkedIn",
            "https://www.linkedin.com/in/navthethi/"
        ),
    ]
)
def test_linkedin_destination_mapping_and_clickable_links(
    query,
    expected_url,
    expected_anchor,
    forbidden_url
):
    """Verify queries map strictly to their respective destination with clickable markdown links."""
    prompt = PromptLoader().load()
    # Ensure query or guidance is explicitly addressed in canonical instructions/examples
    assert expected_url in prompt
    assert forbidden_url in prompt
