"""Tests for Phase 8 prompt loader."""

import pytest
from pathlib import Path
from app.response.prompt_loader import PromptLoader


def test_prompt_loader_loads_canonical_prompt():
    """Test that the prompt loader loads the canonical Ivan prompt."""
    loader = PromptLoader()
    prompt = loader.load()

    assert prompt is not None
    assert len(prompt) > 0
    assert "IDENTITY" in prompt
    assert "You are Ivan" in prompt
    assert "SOURCE OF TRUTH" in prompt
    assert "CORE BEHAVIOR" in prompt


def test_prompt_loader_caches_prompt():
    """Test that the prompt loader caches the loaded prompt."""
    loader = PromptLoader()
    prompt1 = loader.load()
    prompt2 = loader.load()

    # Should return the same cached instance
    assert prompt1 is prompt2


def test_prompt_loader_reload():
    """Test that reload forces a fresh load."""
    loader = PromptLoader()
    prompt1 = loader.load()
    prompt2 = loader.reload()

    # Should be different instances after reload
    assert prompt1 is not prompt2
    # But content should be the same
    assert prompt1 == prompt2


def test_prompt_loader_missing_file():
    """Test that missing file raises FileNotFoundError."""
    loader = PromptLoader(prompt_file_path="/nonexistent/path/prompt.txt")

    with pytest.raises(FileNotFoundError) as exc_info:
        loader.load()

    assert "Canonical Ivan prompt file not found" in str(exc_info.value)


def test_prompt_loader_uses_default_path():
    """Test that the prompt loader uses the default relative path."""
    loader = PromptLoader()
    
    # The default path should be project_root/prompt/ivan_response_generation.txt
    assert loader.prompt_file_path.name == "ivan_response_generation.txt"
    assert loader.prompt_file_path.parent.name == "prompt"


def test_prompt_loader_custom_path():
    """Test that a custom path can be provided."""
    custom_path = Path(__file__).parent.parent.parent.parent / "prompt" / "ivan_response_generation.txt"
    loader = PromptLoader(prompt_file_path=str(custom_path))
    
    assert loader.prompt_file_path == custom_path
    prompt = loader.load()
    assert len(prompt) > 0


def test_prompt_content_preserved():
    """Test that the complete prompt content is preserved."""
    loader = PromptLoader()
    prompt = loader.load()

    # Check for key sections from the canonical prompt
    expected_sections = [
        "IDENTITY",
        "SOURCE OF TRUTH",
        "CORE BEHAVIOR",
        "NAV BEHAVIOUR & VOICE",
        "CONVERSATION MEMORY",
        "STORED USER MEMORY",
        "FORMULA-FREE EXPLANATIONS",
        "CONTACT MEMORY",
        "KNOWLEDGE-BASED RESPONSES",
        "OFF-TOPIC & PERSONAL BOUNDARIES",
        "NAV REQUEST FLOW",
        "DIRECT NAV CONTACT",
        "PHONE VERIFICATION",
        "WEBCHAT ASSESSMENT INQUIRIES",
        "STRATEGIC MATURITY ASSESSMENT",
        "ASSESSMENT REPORT DATA",
        "ASSESSMENT BENCHMARKS",
        "ASSESSMENT METHODOLOGY",
        "ASSESSMENT GROUNDING",
        "ASSESSMENT CONFIDENTIALITY",
        "ASSESSMENT STYLE",
        "APPOINTMENT BOOKING",
        "CALENDAR LANGUAGE",
        "GHL SAFEGUARDS",
        "RESPONSE PRIORITY",
        "KNOWLEDGE / CONDUCT"
    ]

    for section in expected_sections:
        assert section in prompt, f"Section '{section}' not found in prompt"


def test_prompt_no_substitution():
    """Test that the prompt is not modified or substituted."""
    loader = PromptLoader()
    prompt = loader.load()

    # The prompt should contain the exact text from the file
    # Check for specific phrases that should be present
    assert "You are Ivan, the digital twin of Nav Thethi/TNT4 Inc." in prompt
    assert "The Knowledge Base (KB) is the sole source of truth." in prompt
    assert "Never invent, guess, or exaggerate facts" in prompt


def test_prompt_explains_assessment_without_disclosing_formulas():
    prompt = PromptLoader().load()

    assert "useful plain-language explanation" in prompt
    assert "Do NOT provide or reconstruct formulas, equations, pseudocode, exact weights" in prompt
    assert "Keep the Strategic Maturity Score (five pillars) distinct from the Veto Protocol Readiness Score" in prompt


def test_prompt_instructs_ivan_to_use_conversation_memory():
    prompt = PromptLoader().load()

    assert "recall details the user shared earlier in this same conversation" in prompt
    assert "do not claim you cannot access the history when it is present" in prompt
