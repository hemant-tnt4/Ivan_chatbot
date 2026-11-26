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

    # Test duplicate refresh in append mode with and without published_date
    page1_updated = ScrapedPage(
        url="https://tnt4.example.com/page-1",
        title="Page One Updated",
        published_date=None,
        category="Tech",
        content_markdown="### Updated content for Page 1.",
        char_count=60,
        crawled_at="2026-10-05 12:10:00 UTC"
    )
    KBWriter.save_pages([page1_updated, page2], filename, kb_dir=kb_dir, append_mode=True)
    with open(saved_path, "r", encoding="utf-8") as f:
        no_dup_content = f.read()

    assert "source_title: Page One Updated" in no_dup_content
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


def test_default_seeds_in_config():
    """Verify all 3 official seed URLs are included in crawler configuration."""
    from ingestion.crawler import DEFAULT_SEED_URLS, OFFICIAL_SEED_REGISTRY
    assert "https://www.navthethi.com" in DEFAULT_SEED_URLS
    assert "https://go.navthethi.com" in DEFAULT_SEED_URLS
    assert "https://www.youtube.com/@TheNavThethiShow" in DEFAULT_SEED_URLS
    assert len(OFFICIAL_SEED_REGISTRY) >= 3

    # Default CrawlConfig uses the official seeds
    cfg = CrawlConfig()
    assert cfg.urls == DEFAULT_SEED_URLS


def test_sitemap_index_and_nested_sitemap_discovery():
    """Verify sitemap indexes with nested sitemaps are parsed accurately."""
    from ingestion.crawler import AsyncWebCrawler
    crawler = AsyncWebCrawler(CrawlConfig(urls=["https://www.navthethi.com"]))

    sitemap_index_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
        <sitemap>
            <loc>https://www.navthethi.com/post-sitemap.xml</loc>
            <lastmod>2026-10-08T17:07:51+00:00</lastmod>
        </sitemap>
        <sitemap>
            <loc>https://www.navthethi.com/page-sitemap.xml</loc>
            <lastmod>2026-10-08T17:04:36+00:00</lastmod>
        </sitemap>
    </sitemapindex>
    """
    discovered = crawler._extract_xml_urls(sitemap_index_xml, "https://www.navthethi.com/sitemap_index.xml")
    assert "https://www.navthethi.com/post-sitemap.xml" in discovered
    assert "https://www.navthethi.com/page-sitemap.xml" in discovered


def test_rss_atom_feed_discovery():
    """Verify RSS item links and Atom entry links are discovered."""
    from ingestion.crawler import AsyncWebCrawler
    crawler = AsyncWebCrawler(CrawlConfig(urls=["https://www.navthethi.com"]))

    atom_xml = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
        <entry>
            <title>Episode 1</title>
            <link rel="alternate" type="text/html" href="https://www.navthethi.com/blog/2026/05/episode-1.html"/>
            <id>tag:navthethi.com,2026:1</id>
        </entry>
    </feed>
    """
    discovered_atom = crawler._extract_xml_urls(atom_xml, "https://www.navthethi.com/feed")
    assert "https://www.navthethi.com/blog/2026/05/episode-1.html" in discovered_atom

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
        <channel>
            <item>
                <title>Article 2</title>
                <link>https://www.navthethi.com/blog/2026/06/article-2.html</link>
            </item>
        </channel>
    </rss>
    """
    discovered_rss = crawler._extract_xml_urls(rss_xml, "https://www.navthethi.com/rss.xml")
    assert "https://www.navthethi.com/blog/2026/06/article-2.html" in discovered_rss


def test_canonical_url_normalization_and_redirect_unwrap():
    """Verify URL normalization, tracking parameter stripping, and redirect unwrapping."""
    from ingestion.crawler import AsyncWebCrawler
    crawler = AsyncWebCrawler(CrawlConfig(urls=["https://www.navthethi.com"]))

    # Tracking params stripping
    norm1 = crawler._normalize_url("https://www.navthethi.com/about/?utm_source=twitter&utm_medium=social&fbclid=123")
    assert norm1 == "https://www.navthethi.com/about"

    # Fragment removal
    norm2 = crawler._normalize_url("https://www.navthethi.com/solutions/maturity-model#section-1")
    assert norm2 == "https://www.navthethi.com/solutions/maturity-model"

    # YouTube redirect unwrapping
    yt_redir = "https://www.youtube.com/redirect?q=https%3A%2F%2Fwww.navthethi.com%2Fabout&redir_token=abc"
    norm3 = crawler._normalize_url(yt_redir)
    assert norm3 == "https://www.navthethi.com/about"

    # Binary file exclusion
    assert crawler._normalize_url("https://www.navthethi.com/document.pdf") is None
    assert crawler._normalize_url("https://www.navthethi.com/archive.zip") is None


def test_empty_content_handling():
    """Verify empty or insufficient HTML returns None instead of silently succeeding."""
    empty_html = "<html><body><div></div></body></html>"
    page = HTMLContentExtractor.clean_html(empty_html, "https://example.com")
    assert page is None


def test_metadata_fallback_for_spa_pages():
    """Verify metadata and OpenGraph tags are extracted when body text is client-rendered."""
    spa_html = """<!DOCTYPE html>
    <html>
    <head>
        <title>The Nav Thethi Show - YouTube</title>
        <meta property="og:description" content="Where Leadership Meets Reality. Executive conversations on strategy, AI, and maturity.">
        <link rel="canonical" href="https://www.youtube.com/@TheNavThethiShow">
    </head>
    <body>
        <div id="app"></div>
    </body>
    </html>
    """
    page = HTMLContentExtractor.clean_html(spa_html, "https://www.youtube.com/@TheNavThethiShow")
    assert page is not None
    assert "The Nav Thethi Show" in page.title
    assert "Where Leadership Meets Reality" in page.content_markdown
    assert "https://www.youtube.com/@TheNavThethiShow" in page.content_markdown

