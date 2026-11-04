import pytest
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.retrieval.schemas import RetrievedEvidence


def test_known_youtube_titles_replacement_watch_on_youtube():
    """Verify generic 'Watch on YouTube' anchor text is replaced by the official video title."""
    input_text = "Check out the latest episode: [Watch on YouTube](https://www.youtube.com/watch?v=FrhkVtVsGK0)."
    output = ConversationQAOrchestrator._enrich_youtube_hyperlinks_with_titles(input_text)
    assert "[Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0)" in output
    assert "Watch on YouTube" not in output


def test_known_youtube_titles_replacement_generic_variants():
    """Verify generic 'Watch', 'Click here', and raw URL texts are replaced by the official video title."""
    input_text = (
        "Episode 1: [Watch](https://www.youtube.com/watch?v=UkSgGhiPec4)\n"
        "Episode 2: [https://www.youtube.com/watch?v=FrhkVtVsGK0](https://www.youtube.com/watch?v=FrhkVtVsGK0)"
    )
    output = ConversationQAOrchestrator._enrich_youtube_hyperlinks_with_titles(input_text)
    assert "[The Hidden Budget Drain Destroying Your Pipeline (How to Fix the Broken CMO-CFO Relationship for GTM Growth)](https://www.youtube.com/watch?v=UkSgGhiPec4)" in output
    assert "[Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0)" in output


def test_dynamic_evidence_youtube_title_enrichment():
    """Verify dynamic evidence items with title metadata populate titles for YouTube links."""
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk_test_1",
            document_id="doc_test_1",
            document_name="Test Document",
            content="Title: Enterprise AI Governance Deep Dive\nDirect Watch URL: https://www.youtube.com/watch?v=xyz987abc11",
            source_type="youtube",
            scope_type="public",
            token_count=20,
            similarity_score=0.95,
            metadata={"title": "Enterprise AI Governance Deep Dive", "video_id": "xyz987abc11"}
        )
    ]
    input_text = "Here is the session: [Watch on YouTube](https://www.youtube.com/watch?v=xyz987abc11)"
    output = ConversationQAOrchestrator._enrich_youtube_hyperlinks_with_titles(input_text, evidence=evidence)
    assert "[Enterprise AI Governance Deep Dive](https://www.youtube.com/watch?v=xyz987abc11)" in output


def test_preserve_existing_custom_title():
    """Verify existing specific markdown titles are preserved and not mangled."""
    input_text = "Here is [Nav Thethi's Strategic Keynote](https://www.youtube.com/watch?v=FrhkVtVsGK0) from the conference."
    output = ConversationQAOrchestrator._enrich_youtube_hyperlinks_with_titles(input_text)
    assert "[Nav Thethi's Strategic Keynote](https://www.youtube.com/watch?v=FrhkVtVsGK0)" in output


def test_preserve_non_youtube_links():
    """Verify non-YouTube links like assessments or articles are preserved completely intact."""
    input_text = "Take the [Strategic Maturity Assessment](https://nav.ac/dma7t) to evaluate your current stage."
    output = ConversationQAOrchestrator._enrich_youtube_hyperlinks_with_titles(input_text)
    assert "[Strategic Maturity Assessment](https://nav.ac/dma7t)" in output


def test_sanitize_response_text_end_to_end():
    """Verify _sanitize_response_text executes hyperlink enrichment and robotic phrase stripping."""
    input_text = (
        "Based on the retrieved knowledge base, you can watch the episode here: "
        "[Watch on YouTube](https://www.youtube.com/watch?v=FrhkVtVsGK0)."
    )
    output = ConversationQAOrchestrator._sanitize_response_text(input_text)
    assert not output.startswith("Based on the retrieved knowledge base")
    assert "[Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0)" in output


def test_strip_guest_name_and_episode_number_from_anchor():
    """Verify guest name and episode numbers in anchor text are stripped, leaving only the episode title."""
    input_text = "Here is the episode: [The Hard Cuts Needed for Real Bottom Line Impact | Zack Hamilton | E31](https://www.youtube.com/watch?v=oTXYsN1w9Oc)."
    output = ConversationQAOrchestrator._enrich_youtube_hyperlinks_with_titles(input_text)
    assert "[The Hard Cuts Needed for Real Bottom Line Impact](https://www.youtube.com/watch?v=oTXYsN1w9Oc)" in output
    assert "Zack Hamilton" not in output
    assert "E31" not in output


def test_strip_guest_and_role_from_anchor():
    """Verify complex pipe structures (Title | Role | Guest | Ep) are stripped to core title."""
    input_text = "Watch here: [Why 85% of AI Projects Fail | Founder & Data Analyst | Corinna Zennig | E17](https://www.youtube.com/watch?v=mockId12345)"
    output = ConversationQAOrchestrator._enrich_youtube_hyperlinks_with_titles(input_text)
    assert "[Why 85% of AI Projects Fail](https://www.youtube.com/watch?v=mockId12345)" in output
    assert "Corinna Zennig" not in output


def test_clean_youtube_title_method():
    """Verify _clean_youtube_title strips pipes, episode suffixes, and brackets properly."""
    assert ConversationQAOrchestrator._clean_youtube_title(
        "The Hard Cuts Needed for Real Bottom Line Impact | Zack Hamilton | E31"
    ) == "The Hard Cuts Needed for Real Bottom Line Impact"

    assert ConversationQAOrchestrator._clean_youtube_title(
        "Beyond Productivity: Turning AI into an Economic Asset | Bill Schmarzo | E19"
    ) == "Beyond Productivity: Turning AI into an Economic Asset"

    assert ConversationQAOrchestrator._clean_youtube_title(
        "Why AI Model Collapse Is the Ultimate Enterprise GTM Risk"
    ) == "Why AI Model Collapse Is the Ultimate Enterprise GTM Risk"

    assert ConversationQAOrchestrator._clean_youtube_title(
        "The Real Reason Customers Leave Your Brand - E29"
    ) == "The Real Reason Customers Leave Your Brand"

    assert ConversationQAOrchestrator._clean_youtube_title(
        "Customer Experience as the North Star (Episode 24)"
    ) == "Customer Experience as the North Star"


def test_enrich_shortlinks_shows_shortlink_anchor_and_canonical_backend():
    """
    Verify non-YouTube URLs display the verified shortlink (https://nav.ac/...) as the
    visible hyperlink anchor text while preserving/setting the canonical long URL in the backend href:
        [https://nav.ac/short_code](https://canonical-long-url)
    """
    input_text = (
        "The most recent blog is [Beyond Transformation Theater](https://www.navthethi.com/blog/2026/06/beyond-transformation-theater-exposing-the-silent-profit-and-loss-value-leaks-in-the-post-ai-enterprise.html). "
        "You can take the assessment at https://go.navthethi.com/digital-maturity-assessment."
    )
    output = ConversationQAOrchestrator._enrich_shortlinks(input_text)
    assert "[https://nav.ac/zkqht](https://www.navthethi.com/blog/2026/06/beyond-transformation-theater-exposing-the-silent-profit-and-loss-value-leaks-in-the-post-ai-enterprise.html)" in output
    assert "[https://nav.ac/dma7t](https://go.navthethi.com/digital-maturity-assessment)" in output


def test_enrich_shortlinks_converts_existing_shortlink_targets_to_canonical_backend():
    """Verify when LLM returns shortlink in href or anchor, output is [shortlink](canonical_backend)."""
    input_text = "You can access the assessment here: [Strategic Maturity Assessment](https://nav.ac/dma7t)."
    output = ConversationQAOrchestrator._enrich_shortlinks(input_text, question="can you provide me the link of the SMAF")
    assert "[https://nav.ac/dma7t](https://go.navthethi.com/digital-maturity-assessment)" in output


def test_enrich_shortlinks_excludes_youtube_videos():
    """Verify YouTube videos strictly preserve their video titles and are not changed to shortlinks."""
    input_text = "Watch the episode: [The Hard Cuts Needed for Real Bottom Line Impact](https://www.youtube.com/watch?v=oTXYsN1w9Oc)."
    output = ConversationQAOrchestrator._enrich_shortlinks(input_text)
    assert "[The Hard Cuts Needed for Real Bottom Line Impact](https://www.youtube.com/watch?v=oTXYsN1w9Oc)" in output
    assert "nav.ac" not in output


def test_enrich_shortlinks_dynamic_evidence():
    """Verify dynamic evidence with topic_link and source_url correctly transforms links."""
    evidence = [
        RetrievedEvidence(
            chunk_id="chunk_test_dx",
            document_id="doc_test_dx",
            document_name="Digital Transformation",
            content="Source URL: https://custom-domain.com/dx-guide\nTopic Link: [https://nav.ac/dxguide99](https://nav.ac/dxguide99)",
            source_type="article",
            scope_type="public",
            token_count=30,
            similarity_score=0.92,
            metadata={
                "canonical_url": "https://custom-domain.com/dx-guide",
                "topic_link": "https://nav.ac/dxguide99"
            }
        )
    ]
    input_text = "Read the [Digital Transformation Guide](https://custom-domain.com/dx-guide) for details."
    output = ConversationQAOrchestrator._enrich_shortlinks(input_text, evidence=evidence)
    assert "[https://nav.ac/dxguide99](https://custom-domain.com/dx-guide)" in output


def test_enrich_shortlinks_youtube_channels_and_website():
    """Verify YouTube channels and official website are enriched with their verified short links."""
    input_text = (
        "Check out his channel [The Nav Thethi Show](https://www.youtube.com/@TheNavThethiShow) "
        "and [Maturity Code](https://www.youtube.com/@MaturityCode/). "
        "Visit his official website at [navthethi.com](https://www.navthethi.com/)."
    )
    output = ConversationQAOrchestrator._enrich_shortlinks(input_text)
    assert "[https://nav.ac/ytbch](https://www.youtube.com/@TheNavThethiShow)" in output
    assert "[https://nav.ac/mtrcd](https://www.youtube.com/@MaturityCode/)" in output
    assert "[https://nav.ac/hmred](https://www.navthethi.com/)" in output


def test_sanitize_response_text_scrubs_content_from_evidence_bullet():
    """Verify that internal prompt artifacts like 'Content from Evidence 2 and 5' are deterministically scrubbed."""
    input_text = (
        "Jeffrey Hayzlett is the Founder of C-Suite Network and has appeared as a guest on \"The Nav Thethi Show.\" He was featured in:\n\n"
        "*   **Episode 11 (December 9, 2025):** \"What Problem Are You Solving?\"\n"
        "*   **Content from Evidence 2 and 5** also mentions Jeffrey Hayzlett in the context of \"The Nav Thethi Show\" and its discussions on leadership, AI, and culture."
    )
    output = ConversationQAOrchestrator._sanitize_response_text(input_text)
    assert "Evidence 2 and 5" not in output
    assert "Content from Evidence" not in output
    assert "* Additional records also highlight Jeffrey Hayzlett in the context of \"The Nav Thethi Show\"" in output


def test_sanitize_response_text_scrubs_parenthetical_evidence_citations():
    """Verify parenthetical internal evidence citations like (Evidence 1) and (see Evidence 2) are removed."""
    input_text = "Nav Thethi discusses AI governance (Evidence 1) and the Veto Protocol (see Evidence 2 and 5)."
    output = ConversationQAOrchestrator._sanitize_response_text(input_text)
    assert "Evidence" not in output
    assert output == "Nav Thethi discusses AI governance and the Veto Protocol."


def test_sanitize_response_text_preserves_legitimate_word_evidence():
    """Verify that legitimate business/conversational uses of the word 'evidence' are untouched."""
    input_text = "What evidence supports the ROI of digital transformation?"
    output = ConversationQAOrchestrator._sanitize_response_text(input_text)
    assert output == input_text



