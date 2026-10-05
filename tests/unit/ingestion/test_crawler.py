import os
import pytest
from ingestion.crawler import (
    CrawlConfig,
    HTMLContentExtractor,
    KBWriter,
    ScrapedPage,
    WebCrawlerService
)


SAMPLE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>AI Strategy & Governance - TNT4 Solutions</title>
    <meta property="og:title" content="AI Strategy & Governance Masterclass">
    <meta property="article:published_time" content="2026-03-15T10:00:00Z">
    <meta property="article:section" content="Artificial Intelligence">
    <style>body { font-family: sans-serif; }</style>
    <script>console.log("analytics tracking");</script>
</head>
<body>
    <header class="navbar">
        <nav>
            <a href="/">Home</a>
            <a href="/about">About</a>
        </nav>
    </header>

    <div class="cookie-banner">Accept all cookies</div>

    <main class="post-content">
        <h1>AI Strategy & Governance Framework</h1>
        <p>In modern enterprises, deploying generative AI requires strong guardrails and governance.</p>

        <h2>Key Governance Pillars</h2>
        <ul>
            <li>Model risk management and validation</li>
            <li>Data privacy and PII protection</li>
            <li>Operational safety and continuous monitoring</li>
        </ul>

        <h2>Maturity Comparison</h2>
        <table>
            <tr><th>Level</th><th>Description</th></tr>
            <tr><td>Level 1</td><td>Ad-hoc experimentation</td></tr>
            <tr><td>Level 2</td><td>Standardized governance</td></tr>
        </table>

        <blockquote>
            Governance is not a brake pedal; it is the steering wheel that allows you to drive fast safely.
        </blockquote>

        <pre><code># Sample Policy Check
def evaluate_risk(score):
    return score < 0.5
</code></pre>
    </main>

    <footer class="footer">
        <p>&copy; 2026 TNT4 Solutions. All rights reserved.</p>
    </footer>
</body>
</html>
"""


def test_html_content_extractor_metadata():
    """Verify metadata extraction from HTML (title, date, category)."""
    page = HTMLContentExtractor.clean_html(SAMPLE_HTML, "https://tnt4.example.com/ai-strategy")
    assert page is not None
    assert page.title == "AI Strategy & Governance Masterclass"
    assert page.published_date == "2026-03-15T10:00:00Z"
    assert page.category == "Artificial Intelligence"
    assert page.url == "https://tnt4.example.com/ai-strategy"


def test_html_content_extractor_markdown_elements():
    """Verify semantic markdown conversion (headings, lists, tables, code)."""
    page = HTMLContentExtractor.clean_html(SAMPLE_HTML, "https://tnt4.example.com/ai-strategy")
    assert page is not None
    md = page.content_markdown

    # Headings
    assert "# AI Strategy & Governance Framework" in md
    assert "## Key Governance Pillars" in md
    assert "## Maturity Comparison" in md

    # Lists
    assert "- Model risk management" in md
    assert "- Data privacy" in md

    # Table
    assert "| Level | Description |" in md
    assert "| Level 1 | Ad-hoc experimentation |" in md

    # Blockquote
    assert "> Governance is not a brake pedal" in md

    # Code block
    assert "def evaluate_risk(score):" in md

    # Clutter removal
    assert "console.log" not in md
    assert "Accept all cookies" not in md
    assert "All rights reserved" not in md


def test_kb_writer_format_and_append(tmp_path):
    """Verify KBWriter creates valid canonical markdown and appends cleanly."""
    page1 = ScrapedPage(
        url="https://tnt4.example.com/page-1",
        title="Page One",
        published_date="2026-01-01",
        category="Tech",
        content_markdown="### Detailed info on Page 1.\nSome paragraph here.",
        char_count=50,
        crawled_at="2026-10-05 12:00:00 UTC"
    )

    kb_dir = str(tmp_path / "test_kb")
    filename = "Scraped_Test.md"

    # Write initial page
    saved_path = KBWriter.save_pages([page1], filename, kb_dir=kb_dir, append_mode=False)
    assert os.path.exists(saved_path)

    with open(saved_path, "r", encoding="utf-8") as f:
        content = f.read()

    assert "# Web Knowledge: Test" in content
    assert "source_entry: 1" in content
    assert "source_title: Page One" in content
    assert "retrieval_status: RETRIEVAL_ELIGIBLE" in content
    assert "Source URL: https://tnt4.example.com/page-1" in content

    # Test appending page 2
    page2 = ScrapedPage(
        url="https://tnt4.example.com/page-2",
        title="Page Two",
        published_date="2026-01-02",
        category="Tech",
        content_markdown="### Detailed info on Page 2.\nAnother paragraph.",
        char_count=50,
        crawled_at="2026-10-05 12:05:00 UTC"
    )

    KBWriter.save_pages([page2], filename, kb_dir=kb_dir, append_mode=True)

    with open(saved_path, "r", encoding="utf-8") as f:
        updated_content = f.read()

    assert "source_entry: 1" in updated_content
    assert "source_entry: 2" in updated_content
    assert "Source URL: https://tnt4.example.com/page-2" in updated_content

    # Test duplicate avoidance in append mode
    KBWriter.save_pages([page1, page2], filename, kb_dir=kb_dir, append_mode=True)
    with open(saved_path, "r", encoding="utf-8") as f:
        no_dup_content = f.read()

    assert no_dup_content.count("source_entry: 1") == 1
    assert no_dup_content.count("source_entry: 2") == 1


def test_crawl_config_validation():
    """Verify CrawlConfig validation."""
    cfg = CrawlConfig(
        urls=["https://example.com/path"],
        max_depth=2,
        max_pages=10
    )
    assert cfg.max_depth == 2
    assert cfg.max_pages == 10
    assert cfg.auto_ingest is True
