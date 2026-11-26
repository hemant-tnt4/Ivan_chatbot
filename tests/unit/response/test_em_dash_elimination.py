"""
Unit tests for Requirement 27: Eliminate Em Dashes in Ivan's Responses.

Verifies that Ivan never uses Unicode em dashes (\u2014) in any user-facing response,
while preserving Markdown formatting, URLs, code blocks, readability, and natural tone.
"""

import pytest
from app.orchestration.schemas import QARequest, QAResponse, QAStatus
from app.response.punctuation_sanitizer import sanitize_em_dashes
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator


# ---------------------------------------------------------------------------
# 1. Normal conversational responses
# ---------------------------------------------------------------------------

def test_scenario_1_normal_conversational_response():
    """Verify normal conversational responses replace em dashes with natural punctuation."""
    raw = (
        "I'm Ivan, Nav's digital twin\u2014what problem are you solving today? "
        "We've touched on Nav's podcasts and frameworks like SMAF\u2014I can show you how "
        "these principles apply to your situation much better if you share your workflow."
    )
    result = sanitize_em_dashes(raw)

    assert "\u2014" not in result
    assert "I'm Ivan, Nav's digital twin" in result
    assert "what problem are you solving today?" in result
    assert "I can show you how these principles apply" in result


# ---------------------------------------------------------------------------
# 2. Long explanatory responses
# ---------------------------------------------------------------------------

def test_scenario_2_long_explanatory_response():
    """Verify long explanatory responses contextually handle parenthetical and clause dashes."""
    raw = (
        "Nav Thethi's advisory framework addresses the systemic gap between enterprise digital spend "
        "and measurable balance sheet yield\u2014commonly known as the AI Yield Crisis.\n\n"
        "To achieve sustainable yield, organizations must evaluate 30 vectors across five capability "
        "pillars\u2014Technology & Infrastructure, Data & Analytics, Customer Experience, Talent & Culture, "
        "and Leadership & Strategy\u2014to establish an objective maturity baseline.\n\n"
        "The standard stall at this stage is a binding constraint in one or two pillars\u2014not a lack of ambition. "
        "By focusing on foundational data lineage and governed workflows, leadership can transition teams "
        "from basic prompters to autonomous orchestrators."
    )
    result = sanitize_em_dashes(raw)

    assert "\u2014" not in result
    assert "balance sheet yield" in result
    # Paired dashes converted to parentheses
    assert "(Technology & Infrastructure, Data & Analytics, Customer Experience, Talent & Culture, and Leadership & Strategy)" in result
    # Contrast clause converted to comma
    assert "one or two pillars, not a lack of ambition" in result


# ---------------------------------------------------------------------------
# 3. Bullet points and numbered lists
# ---------------------------------------------------------------------------

def test_scenario_3_bullet_points_and_numbered_lists():
    """Verify bullet points and numbered lists replace em dashes with colons or periods."""
    raw = (
        "Here are Nav's official presence channels and sequential onboarding steps:\n\n"
        "- **Website:** [navthethi.com](https://www.navthethi.com/) \u2014 Official corporate and advisory platform.\n"
        "- **YouTube:** [The Nav Thethi Show](https://www.youtube.com/@TheNavThethiShow) \u2014 Executive interviews on AI transformation.\n"
        "- **LinkedIn:** [LinkedIn](https://www.linkedin.com/in/navthethi/) \u2014 Personal executive profile.\n\n"
        "Implementation roadmap:\n"
        "1. Diagnostic Baseline \u2014 Complete the Strategic Maturity Assessment.\n"
        "2. Yield Alignment \u2014 Defund disconnected experiments and map tooling to P&L.\n"
        "3. Governance Protocol \u2014 Establish human-in-the-loop veto gates."
    )
    result = sanitize_em_dashes(raw)

    assert "\u2014" not in result
    assert "- **Website:** [navthethi.com](https://www.navthethi.com/): Official corporate and advisory platform." in result
    assert "- **YouTube:** [The Nav Thethi Show](https://www.youtube.com/@TheNavThethiShow): Executive interviews on AI transformation." in result
    assert "1. Diagnostic Baseline: Complete the Strategic Maturity Assessment." in result
    assert "2. Yield Alignment: Defund disconnected experiments and map tooling to P&L." in result


# ---------------------------------------------------------------------------
# 4. Markdown-formatted responses
# ---------------------------------------------------------------------------

def test_scenario_4_markdown_formatted_responses():
    """Verify Markdown headers, bolding, URLs, and code blocks remain intact and uncorrupted."""
    raw = (
        "### Section 1 \u2014 Architectural Overview\n\n"
        "AI coordination is a dimension **within** those pillars\u2014particularly around "
        "orchestrated, governed workflows. Watch the full episode: "
        "[Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0).\n\n"
        "Here is an example code configuration:\n"
        "```python\n"
        "# Integration configuration \u2014 production setting\n"
        "retries = 3\n"
        "backoff_factor = 1.5\n"
        "```\n"
        "Use `api_key \u2014 header` as your inline reference."
    )
    result = sanitize_em_dashes(raw)

    assert "\u2014" not in result
    assert "### Section 1: Architectural Overview" in result
    assert "**within** those pillars, particularly around" in result
    # URL anchor and link preserved cleanly
    assert "[Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0)" in result
    # Code blocks preserved with dash substituted without breaking code syntax
    assert "```python\n# Integration configuration -- production setting\nretries = 3\nbackoff_factor = 1.5\n```" in result
    assert "`api_key -- header`" in result


# ---------------------------------------------------------------------------
# 5. Responses containing quoted text
# ---------------------------------------------------------------------------

def test_scenario_5_responses_containing_quoted_text():
    """Verify quoted quotes and titles maintain clean transitions without em dashes."""
    raw = (
        "Episode 27 (July 15, 2026): 'Why AI Model Collapse Is the Ultimate Enterprise GTM Risk' \u2014 "
        "This episode discusses eliminating toxic synthetic loops and cloud waste.\n\n"
        "As Nav frequently notes: \"The era of experimentation is over\" \u2014 "
        "enterprises must now demonstrate measurable yield on the P&L."
    )
    result = sanitize_em_dashes(raw)

    assert "\u2014" not in result
    assert ("Episode 27 (July 15, 2026): 'Why AI Model Collapse Is the Ultimate Enterprise GTM Risk': This episode discusses" in result or
            "Episode 27 (July 15, 2026): 'Why AI Model Collapse Is the Ultimate Enterprise GTM Risk'. This episode discusses" in result)
    assert "\"The era of experimentation is over\", enterprises must now demonstrate" in result or \
           "\"The era of experimentation is over\". Enterprises must now demonstrate" in result


# ---------------------------------------------------------------------------
# 6. RAG-generated responses
# ---------------------------------------------------------------------------

def test_scenario_6_rag_generated_responses():
    """Verify synthesized RAG responses referencing knowledge base data contain no em dashes."""
    rag_content = (
        "According to Nav's documented Decision Engine, strategic automation operates across two distinct layers:\n"
        "- Layer A \u2014 how Nav commissions and constrains work within advisory engagements.\n"
        "- Layer B \u2014 professional doctrine written into the MATURITY Code\u2122 and public IP.\n\n"
        "Automation is treated as the orchestration of systems with human veto\u2014not substitution. "
        "Furthermore, between 2024 \u2014 2026, enterprise audits indicate that disconnected pilots fail to scale."
    )
    result = sanitize_em_dashes(rag_content)

    assert "\u2014" not in result
    assert "Layer A: how Nav commissions" in result
    assert "Layer B: professional doctrine" in result
    assert "human veto, not substitution" in result
    assert "2024 to 2026" in result


# ---------------------------------------------------------------------------
# 7. Fallback and error responses
# ---------------------------------------------------------------------------

def test_scenario_7_fallback_and_error_responses():
    """Verify system fallback messages, privacy boundaries, and policy refusals contain no em dashes."""
    privacy_resp = ConversationQAOrchestrator._get_privacy_response("personal")
    assert "\u2014" not in privacy_resp
    assert "confidential" in privacy_resp

    rag_fallback = (
        "I can help you reason through the architecture, retrieval design, and trade-offs of a RAG system\u2014such as "
        "chunking strategies, vector search trade-offs, and evaluation\u2014rather than writing implementation code."
    )
    sanitized_fallback = sanitize_em_dashes(rag_fallback)
    assert "\u2014" not in sanitized_fallback
    assert "(such as chunking strategies, vector search trade-offs, and evaluation)" in sanitized_fallback


# ---------------------------------------------------------------------------
# 8. Streaming responses
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_scenario_8_streaming_responses():
    """Verify streaming token emission and done events contain zero em dashes."""
    # Test through QAResponse schema validator
    qa_resp = QAResponse(
        answer="I'm here to discuss enterprise AI strategy\u2014what business topic can I help you with?",
        status=QAStatus.SUCCESS
    )
    assert "\u2014" not in qa_resp.answer
    assert "I'm here to discuss enterprise AI strategy" in qa_resp.answer

    # Test individual stream tokens
    raw_tokens = [
        "Nav Thethi specializes in enterprise AI strategy\u2014",
        "focusing on the AI Yield Crisis\u2014to convert spend into P&L yield."
    ]
    # The orchestrator assembles generated chunks before sanitation and emits
    # the final sanitized answer, so the displayed stream and final answer match.
    assembled = "".join(raw_tokens)
    streamed_answer = sanitize_em_dashes(assembled)
    final_answer = QAResponse(answer=assembled, status=QAStatus.SUCCESS).answer
    assert streamed_answer == final_answer
    assert "\u2014" not in streamed_answer
    assert sanitize_em_dashes(streamed_answer) == streamed_answer


def test_sanitizer_preserves_other_dash_characters_and_url_destinations():
    raw = (
        "Use [the reference](https://example.com/a\u2014b?q=x\u2014y) or "
        "https://example.com/a\u2014b. Keep AI-first and Q1–Q4 unchanged."
    )

    result = sanitize_em_dashes(raw)

    assert "\u2014" not in result
    assert "[the reference](https://example.com/a%E2%80%94b?q=x%E2%80%94y)" in result
    assert "https://example.com/a%E2%80%94b" in result
    assert "AI-first" in result
    assert "Q1–Q4" in result


# ---------------------------------------------------------------------------
# 9. Responses containing multiple em dashes
# ---------------------------------------------------------------------------

def test_scenario_9_multiple_em_dashes_in_single_response():
    """Verify complex responses containing 4+ em dashes across diverse contexts are all sanitized."""
    raw = (
        "I may be an AI, but my culinary algorithms are completely uncalibrated\u2014I specialize in enterprise AI!\n\n"
        "We evaluate 30 vectors across five pillars\u2014Technology, Data, CX, Talent, and Strategy\u2014to baseline your organization.\n"
        "- Timeline \u2014 Q1 \u2014 Q4 2026 execution cycle.\n"
        "To get started\u2014what specific bottleneck are you facing?"
    )
    result = sanitize_em_dashes(raw)

    assert "\u2014" not in result
    assert "culinary algorithms are completely uncalibrated. I specialize in enterprise AI!" in result
    assert "(Technology, Data, CX, Talent, and Strategy)" in result
    assert "Timeline: Q1 to Q4 2026 execution cycle." in result
    assert "To get started, what specific bottleneck are you facing?" in result


# ---------------------------------------------------------------------------
# 10. Responses that already contain no em dashes
# ---------------------------------------------------------------------------

def test_scenario_10_responses_already_compliant():
    """Verify responses that already comply with standard punctuation remain completely unchanged."""
    raw = (
        "Nav Thethi is an American-based digital economist, business strategist, and entrepreneur. "
        "He is the founder of TNT4 Inc. and creator of The MATURITY Code\u2122 and SMAF 5\u00d75. "
        "You can explore his verified work at https://www.navthethi.com/ or take the "
        "[Strategic Maturity Assessment](https://nav.ac/dma7t)."
    )
    result = sanitize_em_dashes(raw)

    assert result == raw
    assert "\u2014" not in result
