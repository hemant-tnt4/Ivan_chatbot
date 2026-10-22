"""
Web Crawler and Knowledge Base Ingestion Engine for Ivan Chatbot.

Crawls target website links, extracts clean semantic content, converts to canonical
Markdown format, stores into knowledge_base/, and optionally triggers embedding
and database ingestion for real-time chatbot retrieval.
"""

import os
import re
import sys
import time
import asyncio
import logging
from typing import List, Optional, Set, Dict, Any, Tuple
from urllib.parse import urlparse, urljoin, urldefrag
from datetime import datetime, timezone

import httpx
try:
    from bs4 import BeautifulSoup, Tag, NavigableString
except ImportError:
    BeautifulSoup, Tag, NavigableString = None, None, None
from pydantic import BaseModel, Field

# Ensure root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.logging import logger
from ingestion.schemas import KnowledgeSourceType, ScopeType


# ============================================================================
# Official Seed Registry and Configuration
# ============================================================================

OFFICIAL_SEED_REGISTRY: List[Dict[str, Any]] = [
    {
        "url": "https://www.navthethi.com",
        "name": "Nav Thethi Main Website",
        "type": "website",
        "target_filename": "Website.md",
        "knowledge_base": "Website Export",
        "max_depth": 2,
        "max_pages": 50,
        "is_seed": True,
    },
    {
        "url": "https://www.navthethi.com/insights",
        "name": "Nav Thethi Insights & Podcast Listing",
        "type": "insights",
        "target_filename": "Website.md",
        "knowledge_base": "Website Export",
        "max_depth": 2,
        "max_pages": 25,
        "is_seed": True,
    },
    {
        "url": "https://www.navthethi.com/the-nav-thethi-show",
        "name": "The Nav Thethi Show Official Page",
        "type": "podcast_show",
        "target_filename": "Podcasts.md",
        "knowledge_base": "Podcasts",
        "max_depth": 2,
        "max_pages": 30,
        "is_seed": True,
    },
    {
        "url": "https://go.navthethi.com",
        "name": "Nav Thethi Link Hub",
        "type": "link_hub",
        "target_filename": "Website.md",
        "knowledge_base": "Website Export",
        "max_depth": 1,
        "max_pages": 10,
        "is_seed": True,
    },
    {
        "url": "https://www.navthethi.com/blog",
        "name": "Nav Thethi Blog Archive",
        "type": "blog_archive",
        "target_filename": "Website.md",
        "knowledge_base": "Website Export",
        "max_depth": 2,
        "max_pages": 50,
        "is_seed": True,
    },
    {
        "url": "https://www.navthethi.com/columns",
        "name": "Nav Thethi Columns Archive",
        "type": "columns_archive",
        "target_filename": "Website.md",
        "knowledge_base": "Website Export",
        "max_depth": 2,
        "max_pages": 50,
        "is_seed": True,
    },
    {
        "url": "https://www.youtube.com/@TheNavThethiShow",
        "name": "The Nav Thethi Show YouTube Channel",
        "type": "youtube_channel",
        "target_filename": "Website.md",
        "knowledge_base": "Website Export",
        "max_depth": 1,
        "max_pages": 1,
        "is_seed": True,
    },
]

DEFAULT_SEED_URLS: List[str] = [s["url"] for s in OFFICIAL_SEED_REGISTRY]
SOCIAL_OR_LEAF_DOMAINS: Set[str] = {
    "youtube.com", "youtu.be", "linkedin.com", "x.com", "twitter.com",
    "instagram.com", "facebook.com"
}


# ============================================================================
# Schemas
# ============================================================================

class CrawlConfig(BaseModel):
    """Configuration options for web crawling and scraping."""
    urls: List[str] = Field(
        default_factory=lambda: list(DEFAULT_SEED_URLS),
        description="List of seed URLs to crawl/scrape (defaults to official Nav Thethi seeds)"
    )
    max_depth: int = Field(default=1, ge=1, le=5, description="Crawl depth (1 = seed URLs only)")
    max_pages: int = Field(default=20, ge=1, le=200, description="Maximum total pages to scrape")
    allowed_domains: Optional[List[str]] = Field(default=None, description="Allowed domains (defaults to seed domains)")
    request_delay: float = Field(default=0.3, ge=0.0, le=5.0, description="Polite delay between requests (seconds)")
    timeout_seconds: float = Field(default=15.0, ge=3.0, le=60.0, description="HTTP request timeout")
    concurrency: int = Field(default=4, ge=1, le=10, description="Concurrent crawler workers")
    target_filename: Optional[str] = Field(default=None, description="Output filename in knowledge_base/ (e.g. Scraped_Site.md or Website.md)")
    append_mode: bool = Field(default=False, description="Append to target file if it already exists")
    auto_ingest: bool = Field(default=True, description="Immediately ingest into vector database")
    kb_dir: str = Field(default="knowledge_base", description="Target knowledge base directory")
    min_content_length: int = Field(default=50, description="Minimum characters for a valid page")


class ScrapedPage(BaseModel):
    """Cleaned page representation ready for knowledge base formatting."""
    url: str
    title: str
    published_date: Optional[str] = None
    category: Optional[str] = None
    content_markdown: str
    char_count: int
    crawled_at: str


class CrawlReport(BaseModel):
    """Summary of the crawl and ingestion operation."""
    success: bool
    target_file: str
    pages_scraped: int
    pages_failed: int
    total_characters: int
    scraped_urls: List[str]
    ingested: bool
    chunks_ingested: int
    message: str
    total_discovered: int = 0
    pages_remaining: int = 0
    max_pages: int = 20


# ============================================================================
# HTML Content Extractor & Markdown Converter
# ============================================================================

class HTMLContentExtractor:
    """Extracts clean article/page text from HTML and converts to clean Markdown."""

    UNWANTED_TAGS = {
        "script", "style", "noscript", "iframe", "svg", "header", "footer",
        "nav", "aside", "form", "button", "input", "select", "textarea",
        "dialog", "menu", "canvas", "object", "embed"
    }

    UNWANTED_SELECTORS = [
        ".nav", ".navbar", ".navigation", ".menu", ".header", ".footer",
        ".sidebar", ".side-bar", ".ad", ".ads", ".advertisement",
        ".cookie", ".cookie-consent", ".cookie-banner", ".cookie-notice",
        ".popup", ".modal", ".social-share", ".share-buttons",
        ".breadcrumb", ".breadcrumbs", ".newsletter-signup",
        "#nav", "#navbar", "#footer", "#header", "#sidebar", "#comments"
    ]

    BINARY_EXTENSIONS = (
        ".pdf", ".zip", ".tar", ".gz", ".rar", ".7z",
        ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico",
        ".mp3", ".mp4", ".wav", ".avi", ".mov", ".mkv",
        ".exe", ".dmg", ".pkg", ".deb", ".rpm",
        ".css", ".js", ".map", ".woff", ".woff2", ".ttf", ".eot"
    )

    @classmethod
    def clean_html(cls, html_content: str, base_url: str) -> Optional[ScrapedPage]:
        """Cleans raw HTML and converts the main content into structured Markdown."""
        try:
            soup = BeautifulSoup(html_content, "html.parser")
        except Exception as e:
            logger.warning(f"Failed to parse HTML for {base_url}: {e}")
            return None

        # 1. Extract Metadata
        title = cls._extract_title(soup, base_url)
        published_date = cls._extract_date(soup)
        category = cls._extract_category(soup, base_url)

        # 2. Decompose unwanted tags
        for tag in soup.find_all(cls.UNWANTED_TAGS):
            tag.decompose()

        for selector in cls.UNWANTED_SELECTORS:
            for elem in soup.select(selector):
                elem.decompose()

        # 3. Locate Main Content Container
        content_container = cls._find_main_container(soup)
        markdown_body = cls._dom_to_markdown(content_container, base_url) if content_container else ""
        clean_markdown = cls._clean_whitespace(markdown_body)

        # 4. If body content is insufficient, attempt metadata and OpenGraph extraction fallback
        if len(clean_markdown.strip()) < 50:
            fallback_md = cls._extract_metadata_fallback(soup, base_url, title)
            if fallback_md and len(fallback_md.strip()) >= 50:
                clean_markdown = fallback_md
            else:
                return None

        return ScrapedPage(
            url=base_url,
            title=title,
            published_date=published_date,
            category=category,
            content_markdown=clean_markdown,
            char_count=len(clean_markdown),
            crawled_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        )

    @classmethod
    def _extract_title(cls, soup: BeautifulSoup, url: str) -> str:
        """Extracts the most representative title."""
        # 1. og:title
        og_title = soup.find("meta", property="og:title")
        if og_title and og_title.get("content"):
            return og_title["content"].strip()

        # 2. <title>
        if soup.title and soup.title.string:
            title_text = soup.title.string.strip()
            # Clean common brand suffixes like "Page | Company"
            if " - " in title_text:
                title_text = title_text.split(" - ")[0].strip()
            elif " | " in title_text:
                title_text = title_text.split(" | ")[0].strip()
            if title_text:
                return title_text

        # 3. First <h1>
        h1 = soup.find("h1")
        if h1:
            h1_text = h1.get_text(strip=True)
            if h1_text:
                return h1_text

        # Fallback to URL path
        path = urlparse(url).path.strip("/").replace("-", " ").replace("_", " ").title()
        return path if path else urlparse(url).netloc

    @classmethod
    def _extract_date(cls, soup: BeautifulSoup) -> Optional[str]:
        """Extracts published date if present in meta tags."""
        date_metas = [
            ("property", "article:published_time"),
            ("name", "date"),
            ("name", "pubdate"),
            ("name", "publishdate"),
            ("name", "DC.date.issued"),
        ]
        for attr, val in date_metas:
            tag = soup.find("meta", {attr: val})
            if tag and tag.get("content"):
                return tag["content"].strip()

        time_tag = soup.find("time")
        if time_tag and time_tag.get("datetime"):
            return time_tag["datetime"].strip()

        return None

    @classmethod
    def _extract_category(cls, soup: BeautifulSoup, url: str) -> str:
        """Extracts category or uses domain hostname."""
        section_meta = soup.find("meta", property="article:section")
        if section_meta and section_meta.get("content"):
            return section_meta["content"].strip()

        # Extract domain
        return urlparse(url).netloc

    @classmethod
    def _find_main_container(cls, soup: BeautifulSoup) -> Optional[Tag]:
        """Finds the most specific article/content container."""
        candidates = [
            soup.find("main"),
            soup.find("article"),
            soup.find(attrs={"role": "main"}),
            soup.find(id=re.compile(r"^(content|main|article|post|body)$", re.I)),
            soup.find(class_=re.compile(r"(post-content|entry-content|article-content|main-content|page-content)", re.I)),
        ]
        for c in candidates:
            if c and len(c.get_text(strip=True)) > 100:
                return c

        return soup.body or soup

    @classmethod
    def _dom_to_markdown(cls, element: Tag, base_url: str) -> str:
        """Recursively converts HTML element to clean Markdown."""
        lines = []

        for child in element.children:
            if isinstance(child, NavigableString):
                text = str(child).strip()
                if text:
                    lines.append(text)
                continue

            if not isinstance(child, Tag):
                continue

            tag_name = child.name.lower()

            if tag_name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                level = int(tag_name[1])
                heading_text = child.get_text(separator=" ", strip=True)
                if heading_text:
                    prefix = "#" * level
                    lines.append(f"\n{prefix} {heading_text}\n")

            elif tag_name == "p":
                p_text = cls._format_inline(child, base_url)
                if p_text:
                    lines.append(f"\n{p_text}\n")

            elif tag_name in ("ul", "ol"):
                list_md = cls._format_list(child, base_url, is_ordered=(tag_name == "ol"))
                if list_md:
                    lines.append(f"\n{list_md}\n")

            elif tag_name == "table":
                table_md = cls._format_table(child, base_url)
                if table_md:
                    lines.append(f"\n{table_md}\n")

            elif tag_name == "blockquote":
                quote_text = child.get_text(separator=" ", strip=True)
                if quote_text:
                    quote_lines = [f"> {line}" for line in quote_text.splitlines() if line.strip()]
                    lines.append("\n" + "\n".join(quote_lines) + "\n")

            elif tag_name in ("pre", "code"):
                code_text = child.get_text()
                if code_text.strip():
                    lines.append(f"\n```\n{code_text.strip()}\n```\n")

            elif tag_name == "a":
                a_text = child.get_text(strip=True)
                href = child.get("href", "").strip()
                if href:
                    href = urljoin(base_url, href)
                    lines.append(f"\n[{a_text or href}]({href})\n")
                elif a_text:
                    lines.append(f"\n{a_text}\n")

            elif tag_name in ("div", "section", "article"):
                btn_link = child.find("a", href=True)
                classes = child.get("class", [])
                class_str = " ".join(classes) if isinstance(classes, list) else str(classes)
                if ("wp-block-button" in class_str or "button" in class_str) and btn_link:
                    btn_text = btn_link.get_text(strip=True)
                    btn_href = urljoin(base_url, btn_link["href"].strip())
                    lines.append(f"\n[{btn_text or btn_href}]({btn_href})\n")
                else:
                    nested = cls._dom_to_markdown(child, base_url)
                    if nested.strip():
                        lines.append(nested)

        return "\n".join(lines)

    @classmethod
    def _format_inline(cls, element: Tag, base_url: str) -> str:
        """Formats inline elements (bold, italic, links, inline code)."""
        output = []
        for part in element.children:
            if isinstance(part, NavigableString):
                output.append(str(part))
            elif isinstance(part, Tag):
                p_tag = part.name.lower()
                text = part.get_text(strip=True)
                if not text:
                    continue

                if p_tag in ("strong", "b"):
                    output.append(f"**{text}**")
                elif p_tag in ("em", "i"):
                    output.append(f"*{text}*")
                elif p_tag == "code":
                    output.append(f"`{text}`")
                elif p_tag == "a" and part.get("href"):
                    href = urljoin(base_url, part["href"])
                    output.append(f"[{text}]({href})")
                else:
                    output.append(cls._format_inline(part, base_url))
        return " ".join("".join(output).split())

    @classmethod
    def _format_list(cls, list_tag: Tag, base_url: str, is_ordered: bool = False) -> str:
        """Converts ul/ol to clean Markdown list."""
        items = []
        index = 1
        for li in list_tag.find_all("li", recursive=False):
            li_text = cls._format_inline(li, base_url)
            if li_text:
                bullet = f"{index}." if is_ordered else "-"
                items.append(f"{bullet} {li_text}")
                index += 1
        return "\n".join(items)

    @classmethod
    def _format_table(cls, table_tag: Tag, base_url: str) -> str:
        """Converts HTML table into Markdown table."""
        rows = table_tag.find_all("tr")
        if not rows:
            return ""

        table_data = []
        for tr in rows:
            cells = tr.find_all(["th", "td"])
            row_data = [c.get_text(separator=" ", strip=True).replace("|", "\\|") for c in cells]
            if any(row_data):
                table_data.append(row_data)

        if not table_data:
            return ""

        # Normalize column count
        col_count = max(len(r) for r in table_data)
        normalized_rows = [r + [""] * (col_count - len(r)) for r in table_data]

        header = normalized_rows[0]
        divider = ["---"] * col_count

        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(divider) + " |"
        ]

        for row in normalized_rows[1:]:
            lines.append("| " + " | ".join(row) + " |")

        return "\n".join(lines)

    @classmethod
    def _extract_metadata_fallback(cls, soup: BeautifulSoup, base_url: str, title: str) -> Optional[str]:
        """Extracts structured Markdown from meta tags, OpenGraph, JSON-LD, and verified links."""
        desc_meta = (
            soup.find("meta", property="og:description")
            or soup.find("meta", {"name": "description"})
            or soup.find("meta", {"name": "twitter:description"})
        )
        description = desc_meta.get("content", "").strip() if desc_meta else ""

        canon_meta = soup.find("link", rel="canonical")
        canonical_url = canon_meta.get("href", "").strip() if canon_meta else base_url

        # Check for links in HTML
        links = []
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            text = a.get_text(strip=True)
            if "youtube.com/redirect" in href and "q=" in href:
                parsed_q = re.search(r"[?&]q=([^&]+)", href)
                if parsed_q:
                    from urllib.parse import unquote
                    href = unquote(parsed_q.group(1))
                    if not href.startswith("http"):
                        href = "https://" + href
            if href.startswith("http") and not any(href.startswith(p) for p in ("https://accounts.google", "https://policies.google")):
                links.append((text or href, href))

        if not description and not links:
            return None

        lines = [f"# {title}", ""]
        if description:
            lines.extend(["## Overview", description, ""])
        if canonical_url:
            lines.extend([f"**Canonical URL:** [{canonical_url}]({canonical_url})", ""])
        if links:
            unique_links = list(dict.fromkeys(links))[:15]
            lines.append("## Verified Official Links & Resources")
            for text, href in unique_links:
                lines.append(f"- [{text}]({href})")
            lines.append("")

        result = "\n".join(lines).strip()
        return result if len(result) >= 50 else None

    @classmethod
    def _clean_whitespace(cls, text: str) -> str:
        """Removes extraneous blank lines, spaces, and Vue hydration artifacts."""
        text = re.sub(r"teleport\s+(?:start|end)\s*(?:anchor)?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"(?:\[\s*){3,}", "", text)
        text = re.sub(r"(?:\s*\]){3,}", "", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


# ============================================================================
# Asynchronous Web Crawler
# ============================================================================

class AsyncWebCrawler:
    """Asynchronous BFS web crawler with politeness and domain filtering."""

    def __init__(self, config: CrawlConfig, progress_callback: Optional[Any] = None):
        self.config = config
        self.progress_callback = progress_callback
        self.visited: Set[str] = set()
        self.discovered_urls: Set[str] = set()
        self.scraped_pages: List[ScrapedPage] = []
        self.failed_urls: List[str] = []
        self.current_url: Optional[str] = None
        self._stop_event = asyncio.Event()

        # Determine allowed domains
        if self.config.allowed_domains:
            self.allowed_domains = {d.lower() for d in self.config.allowed_domains}
        else:
            self.allowed_domains = {
                urlparse(u).netloc.lower() for u in self.config.urls if urlparse(u).netloc
            }

    def _notify_progress(self, status: str = "crawling", queue_size: int = 0, current_url: Optional[str] = None):
        """Notifies optional progress callback of current crawler metrics."""
        if not self.progress_callback:
            return
        try:
            stats = {
                "status": status,
                "pages_scraped": len(self.scraped_pages),
                "pages_failed": len(self.failed_urls),
                "max_pages": self.config.max_pages,
                "queue_remaining": queue_size,
                "total_discovered": len(self.discovered_urls),
                "pages_left_to_fetch": max(0, self.config.max_pages - len(self.scraped_pages)),
                "current_url": current_url or self.current_url or "",
            }
            if asyncio.iscoroutinefunction(self.progress_callback):
                asyncio.create_task(self.progress_callback(stats))
            else:
                self.progress_callback(stats)
        except Exception as e:
            logger.debug(f"Progress callback error: {e}")

    async def crawl(self) -> List[ScrapedPage]:
        """Runs the BFS crawler across all seed URLs with deadlock-free queue draining."""
        queue: asyncio.Queue[Tuple[str, int]] = asyncio.Queue()

        for url in self.config.urls:
            normalized = self._normalize_url(url)
            if normalized:
                self.discovered_urls.add(normalized)
                await queue.put((normalized, 1))

        # Probe automated discovery endpoints (sitemaps, RSS feeds) for root domains (excluding social/leaf domains)
        seen_hosts = set()
        for url in self.config.urls:
            p = urlparse(url)
            host = p.netloc.lower()
            is_social = any(s in host for s in SOCIAL_OR_LEAF_DOMAINS)
            if host and host not in seen_hosts and not is_social:
                seen_hosts.add(host)
                base = f"{p.scheme or 'https'}://{host}"
                for path in ("/sitemap.xml", "/sitemap_index.xml", "/feed", "/rss.xml", "/blog/feed", "/columns/feed"):
                    probe_url = self._normalize_url(f"{base}{path}")
                    if probe_url and probe_url not in self.visited:
                        self.discovered_urls.add(probe_url)
                        await queue.put((probe_url, 1))

        self._notify_progress("crawling", queue.qsize())

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        semaphore = asyncio.Semaphore(self.config.concurrency)

        async with httpx.AsyncClient(
            headers=headers,
            timeout=self.config.timeout_seconds,
            follow_redirects=True,
            verify=False  # Allow crawling self-signed or internal test certs
        ) as client:
            workers = [
                asyncio.create_task(self._worker(queue, client, semaphore))
                for _ in range(self.config.concurrency)
            ]

            # Wait for queue join with guaranteed timeout protection and drain fallback
            try:
                join_timeout = max(30.0, float(self.config.max_pages) * (self.config.timeout_seconds + self.config.request_delay) + 15.0)
                await asyncio.wait_for(queue.join(), timeout=join_timeout)
            except asyncio.TimeoutError:
                logger.warning("Crawler queue.join() reached timeout guard; safely draining queue.")
                self._stop_event.set()
                while not queue.empty():
                    try:
                        queue.get_nowait()
                        queue.task_done()
                    except (asyncio.QueueEmpty, ValueError):
                        break

            # Cancel workers once queue is processed
            for w in workers:
                w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

        logger.info(
            f"Crawler finished: Scraped {len(self.scraped_pages)} pages | "
            f"Failed: {len(self.failed_urls)} URLs | Discovered: {len(self.discovered_urls)} URLs"
        )
        self._notify_progress("finished", 0)
        return self.scraped_pages

    async def _worker(
        self,
        queue: asyncio.Queue,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore
    ):
        """Worker task processing URLs from queue with graceful stop draining."""
        while True:
            try:
                url, depth = await asyncio.wait_for(queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                if self._stop_event.is_set() or queue.empty():
                    break
                continue
            except asyncio.CancelledError:
                break

            # If crawler reached max_pages or stop signal received, drain remaining tasks cleanly
            if self._stop_event.is_set() or len(self.scraped_pages) >= self.config.max_pages:
                self._stop_event.set()
                queue.task_done()
                continue

            if url in self.visited:
                queue.task_done()
                continue

            self.visited.add(url)
            self.current_url = url
            self._notify_progress("crawling", queue.qsize(), current_url=url)

            async with semaphore:
                try:
                    await self._scrape_url(url, depth, queue, client)
                    if self.config.request_delay > 0 and not self._stop_event.is_set():
                        await asyncio.sleep(self.config.request_delay)
                except Exception as e:
                    logger.warning(f"Error scraping {url}: {e}")
                    self.failed_urls.append(url)
                finally:
                    queue.task_done()
                    self._notify_progress("crawling", queue.qsize())

    async def _scrape_url(
        self,
        url: str,
        depth: int,
        queue: asyncio.Queue,
        client: httpx.AsyncClient
    ):
        """Fetches page, extracts content and discovers links."""
        logger.info(f"Crawling [depth {depth}]: {url}")

        try:
            response = await client.get(url)
        except Exception as e:
            logger.warning(f"Failed to fetch {url}: {e}")
            self.failed_urls.append(url)
            return

        if response.status_code != 200:
            logger.warning(f"HTTP {response.status_code} for {url}")
            self.failed_urls.append(url)
            return

        content_type = response.headers.get("content-type", "").lower()
        is_xml_or_feed = (
            "xml" in content_type
            or url.endswith(".xml")
            or url.endswith("/feed")
            or url.endswith("/rss")
            or url.endswith("/rss.xml")
        )

        if is_xml_or_feed:
            discovered = self._extract_xml_urls(response.text, str(response.url))
            if discovered:
                logger.info(f"Discovered {len(discovered)} URLs from sitemap/feed at {url}")
                for link in discovered:
                    self.discovered_urls.add(link)
                    if not self._stop_event.is_set() and link not in self.visited and len(self.visited) + queue.qsize() < self.config.max_pages * 2:
                        await queue.put((link, 1))
            return

        if "text/html" not in content_type and "application/xhtml" not in content_type:
            logger.debug(f"Skipping non-HTML content-type '{content_type}' at {url}")
            return

        html_text = response.text
        page = HTMLContentExtractor.clean_html(html_text, str(response.url))

        if page and len(page.content_markdown) >= self.config.min_content_length:
            self.scraped_pages.append(page)
            logger.info(f"Scraped '{page.title}' ({page.char_count} chars) from {url}")
        else:
            logger.debug(f"Page at {url} had insufficient text or could not be parsed.")

        # If URL belongs to social or leaf domains, do not recurse deeper
        domain = urlparse(url).netloc.lower()
        is_leaf = any(s in domain for s in SOCIAL_OR_LEAF_DOMAINS)
        if is_leaf or depth >= self.config.max_depth or len(self.scraped_pages) >= self.config.max_pages:
            if len(self.scraped_pages) >= self.config.max_pages:
                self._stop_event.set()
            return

        # Extract internal links for next depth level
        new_links = self._extract_links(html_text, str(response.url))
        for link in new_links:
            self.discovered_urls.add(link)
            if not self._stop_event.is_set() and link not in self.visited and len(self.visited) + queue.qsize() < self.config.max_pages * 2:
                await queue.put((link, depth + 1))

    def _extract_xml_urls(self, xml_text: str, base_url: str) -> List[str]:
        """
        Extracts URLs from XML sitemaps (<loc>), nested sitemap indexes,
        or RSS/Atom feeds (<link>, <guid>, <link href="...">).
        """
        urls = []
        try:
            # 1. Structured ElementTree parsing
            import xml.etree.ElementTree as ET
            clean_xml = re.sub(r'\sxmlns(:\w+)?="[^"]+"', '', xml_text, count=1)
            try:
                root = ET.fromstring(clean_xml)
                # Matches <loc> inside <url> or <sitemap> in sitemap indexes
                for loc in root.iter("loc"):
                    if loc.text and loc.text.strip():
                        norm = self._normalize_url(loc.text.strip())
                        if norm and self._is_allowed_domain(norm):
                            urls.append(norm)

                # Matches RSS <item> links
                for item in root.iter("item"):
                    link_elem = item.find("link")
                    if link_elem is not None and link_elem.text:
                        norm = self._normalize_url(link_elem.text.strip())
                        if norm and self._is_allowed_domain(norm):
                            urls.append(norm)
                    guid_elem = item.find("guid")
                    if guid_elem is not None and guid_elem.text and guid_elem.text.startswith("http"):
                        norm = self._normalize_url(guid_elem.text.strip())
                        if norm and self._is_allowed_domain(norm):
                            urls.append(norm)

                # Matches Atom <entry> links
                for entry in root.iter("entry"):
                    for link in entry.iter("link"):
                        href = link.attrib.get("href")
                        if href and href.startswith("http"):
                            norm = self._normalize_url(href.strip())
                            if norm and self._is_allowed_domain(norm):
                                urls.append(norm)
            except Exception:
                pass
        except Exception:
            pass

        # 2. Regex fallback for standard and nested sitemaps (<loc>)
        loc_matches = re.findall(r"<loc>(https?://[^<]+)</loc>", xml_text, re.IGNORECASE)
        for raw in loc_matches:
            norm = self._normalize_url(raw.strip())
            if norm and self._is_allowed_domain(norm):
                urls.append(norm)

        # Regex fallback for RSS feeds (<link>, <guid>)
        feed_matches = re.findall(r"<(?:link|guid)[^>]*>(https?://[^<]+)</(?:link|guid)>", xml_text, re.IGNORECASE)
        for raw in feed_matches:
            norm = self._normalize_url(raw.strip())
            if norm and self._is_allowed_domain(norm):
                urls.append(norm)

        # Regex fallback for Atom feeds (<link ... href="..."/>)
        atom_href_matches = re.findall(r"<link[^>]+href=[\"'](https?://[^\"']+)[\"']", xml_text, re.IGNORECASE)
        for raw in atom_href_matches:
            norm = self._normalize_url(raw.strip())
            if norm and self._is_allowed_domain(norm):
                urls.append(norm)

        return list(dict.fromkeys(urls))

    def _extract_links(self, html_text: str, base_url: str) -> List[str]:
        """Discovers internal links matching allowed domains."""
        try:
            soup = BeautifulSoup(html_text, "html.parser")
        except Exception:
            return []

        links = []
        for a in soup.find_all("a", href=True):
            raw_href = a["href"].strip()
            if not raw_href or raw_href.startswith(("#", "javascript:", "mailto:", "tel:")):
                continue

            full_url = urljoin(base_url, raw_href)
            normalized = self._normalize_url(full_url)
            if normalized and self._is_allowed_domain(normalized):
                links.append(normalized)

        # Also discover feed and sitemap references in <head>
        for link_tag in soup.find_all("link", href=True):
            rel = [r.lower() for r in link_tag.get("rel", [])] if isinstance(link_tag.get("rel"), list) else [str(link_tag.get("rel", "")).lower()]
            if any(r in rel for r in ("alternate", "sitemap", "feed", "next", "prev")):
                raw_href = link_tag["href"].strip()
                full_url = urljoin(base_url, raw_href)
                normalized = self._normalize_url(full_url)
                if normalized and self._is_allowed_domain(normalized):
                    links.append(normalized)

        return links

    def _normalize_url(self, url: str) -> Optional[str]:
        """Cleans URL, removes fragments and skips binary files."""
        clean_url, _ = urldefrag(url)
        parsed = urlparse(clean_url)

        if parsed.scheme not in ("http", "https"):
            return None

        # Unwrap YouTube and other redirect wrappers
        if "youtube.com/redirect" in clean_url and "q=" in clean_url:
            from urllib.parse import parse_qs, unquote
            qs = parse_qs(parsed.query)
            if "q" in qs and qs["q"]:
                dest = unquote(qs["q"][0])
                if not dest.startswith("http"):
                    dest = "https://" + dest
                return self._normalize_url(dest)

        # Check binary file extension
        path_lower = parsed.path.lower()
        if any(path_lower.endswith(ext) for ext in HTMLContentExtractor.BINARY_EXTENSIONS):
            return None

        # Normalize domain to lowercase
        netloc = parsed.netloc.lower()
        path = parsed.path or "/"
        if len(path) > 1 and path.endswith("/"):
            path = path.rstrip("/")

        # Filter out tracking query parameters (utm_*, fbclid, etc.)
        clean_params = []
        if parsed.query:
            from urllib.parse import parse_qsl, urlencode
            tracking_keys = {
                "utm_source", "utm_medium", "utm_campaign", "utm_term",
                "utm_content", "fbclid", "gclid", "ref", "source", "redir_token"
            }
            for k, v in parse_qsl(parsed.query):
                if k.lower() not in tracking_keys:
                    clean_params.append((k, v))
        query = f"?{urlencode(clean_params)}" if clean_params else ""

        return f"{parsed.scheme}://{netloc}{path}{query}"

    def _is_allowed_domain(self, url: str) -> bool:
        """Checks if URL domain is within allowed domains."""
        domain = urlparse(url).netloc.lower()
        return any(
            domain == allowed or domain.endswith("." + allowed)
            for allowed in self.allowed_domains
        )


# ============================================================================
# Knowledge Base Writer
# ============================================================================

class KBWriter:
    """Formats scraped pages into canonical Markdown files for Ivan Chatbot."""

    @staticmethod
    def save_pages(
        pages: List[ScrapedPage],
        target_filename: str,
        kb_dir: str = "knowledge_base",
        append_mode: bool = False
    ) -> str:
        """
        Writes scraped pages into knowledge_base/ target file.
        Returns the absolute path of the written file.
        """
        os.makedirs(kb_dir, exist_ok=True)
        file_path = os.path.join(kb_dir, target_filename)

        existing_urls: Set[str] = set()
        start_entry_num = 1

        if os.path.exists(file_path) and append_mode:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            entries = [int(m) for m in re.findall(r"source_entry:\s*(\d+)", content)]
            start_entry_num = max(entries) + 1 if entries else 1

            updated_content = content
            appended_pages = []

            for page in pages:
                url_pattern = re.compile(
                    rf"(---\s*\nsource_entry:\s*(\d+)\s*\nsource_title:[^\n]*\nretrieval_status:[^\n]*\nsource_of_truth:[^\n]*\n---\s*\n\n###\s*Website Entry\s*\d+:[^\n]*\nSource URL:\s*{re.escape(page.url)}[^\n]*\n[\s\S]*?)(?=\n---\s*\nsource_entry|\Z)",
                    re.IGNORECASE
                )
                m = url_pattern.search(updated_content)
                if m:
                    entry_num = m.group(2)
                    published_line = f"Published: {page.published_date}\n" if page.published_date else ""
                    new_entry_block = (
                        f"---\n"
                        f"source_entry: {entry_num}\n"
                        f"source_title: {page.title}\n"
                        f"retrieval_status: RETRIEVAL_ELIGIBLE\n"
                        f"source_of_truth: web_crawler\n"
                        f"---\n\n"
                        f"### Website Entry {entry_num}: {page.title}\n"
                        f"Source URL: {page.url}\n"
                        f"Crawled: {page.crawled_at}\n"
                        f"{published_line}"
                        f"Categories: {page.category or 'General'}\n\n"
                        f"{page.content_markdown}\n\n"
                        f"---"
                    )
                    updated_content = updated_content[:m.start(1)] + new_entry_block + updated_content[m.end(1):]
                    logger.info(f"Refreshed existing entry {entry_num} for URL: {page.url}")
                else:
                    appended_pages.append(page)

            if appended_pages:
                curr_num = start_entry_num
                for page in appended_pages:
                    published_line = f"Published: {page.published_date}\n" if page.published_date else ""
                    new_block = (
                        f"\n\n---\n"
                        f"source_entry: {curr_num}\n"
                        f"source_title: {page.title}\n"
                        f"retrieval_status: RETRIEVAL_ELIGIBLE\n"
                        f"source_of_truth: web_crawler\n"
                        f"---\n\n"
                        f"### Website Entry {curr_num}: {page.title}\n"
                        f"Source URL: {page.url}\n"
                        f"Crawled: {page.crawled_at}\n"
                        f"{published_line}"
                        f"Categories: {page.category or 'General'}\n\n"
                        f"{page.content_markdown}\n\n"
                        f"---"
                    )
                    updated_content += new_block
                    curr_num += 1

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(updated_content)

            logger.info(f"Updated '{file_path}': Refreshed existing entries and appended {len(appended_pages)} new pages.")
            return file_path

        site_name = target_filename.replace(".md", "").replace("Scraped_", "").replace("_", " ")

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(f"# Web Knowledge: {site_name}\n\n")
            f.write(f"## Purpose\n")
            f.write(f"Knowledge crawled from web sources for question answering and conversational context.\n\n")
            f.write(f"## Source boundary\n")
            f.write(f"Contains scraped web content converted to canonical Markdown entries.\n\n")
            f.write(f"## Entries\n\n")

            current_num = 1
            for page in pages:
                f.write("---\n")
                f.write(f"source_entry: {current_num}\n")
                f.write(f"source_title: {page.title}\n")
                f.write("retrieval_status: RETRIEVAL_ELIGIBLE\n")
                f.write("source_of_truth: web_crawler\n")
                f.write("---\n\n")
                f.write(f"### Website Entry {current_num}: {page.title}\n")
                f.write(f"Source URL: {page.url}\n")
                f.write(f"Crawled: {page.crawled_at}\n")
                if page.published_date:
                    f.write(f"Published: {page.published_date}\n")
                f.write(f"Categories: {page.category or 'General'}\n\n")
                f.write(f"{page.content_markdown}\n\n")
                f.write("---\n\n")
                current_num += 1

        logger.info(f"Saved {len(pages)} pages to '{file_path}'.")
        return file_path


# ============================================================================
# Main Service Facade
# ============================================================================

class WebCrawlerService:
    """Unified service for crawling, saving to KB, and ingesting into DB."""

    @classmethod
    async def run(
        cls,
        config: CrawlConfig,
        progress_callback: Optional[Any] = None
    ) -> CrawlReport:
        """Executes crawl -> save to KB -> optionally ingest into database."""
        # 1. Determine Target File Name and Append Mode
        target_filename = config.target_filename
        append_mode = config.append_mode

        is_official_seed = any("navthethi" in u for u in config.urls)
        if not target_filename:
            if is_official_seed:
                target_filename = "Website.md"
                append_mode = True
            else:
                first_domain = urlparse(config.urls[0]).netloc.replace(".", "_").replace(":", "_") if config.urls else "website"
                target_filename = f"Scraped_{first_domain}.md"

        if not target_filename.endswith(".md"):
            target_filename += ".md"

        # 2. Run Crawler
        logger.info(f"Starting web crawl for {len(config.urls)} seed URLs -> '{target_filename}'")
        crawler = AsyncWebCrawler(config, progress_callback=progress_callback)
        pages = await crawler.crawl()

        total_discovered = len(crawler.discovered_urls)
        pages_remaining = max(0, total_discovered - len(crawler.visited))

        if not pages:
            return CrawlReport(
                success=False,
                target_file=os.path.join(config.kb_dir, target_filename),
                pages_scraped=0,
                pages_failed=len(crawler.failed_urls),
                total_characters=0,
                scraped_urls=[],
                ingested=False,
                chunks_ingested=0,
                total_discovered=total_discovered,
                pages_remaining=pages_remaining,
                max_pages=config.max_pages,
                message="No content could be scraped from the provided URLs."
            )

        # 3. Save to Knowledge Base
        file_path = KBWriter.save_pages(
            pages=pages,
            target_filename=target_filename,
            kb_dir=config.kb_dir,
            append_mode=append_mode
        )

        total_chars = sum(p.char_count for p in pages)
        chunks_created = 0
        ingested = False
        ingest_message = ""

        # 4. Optional Automatic Ingestion into Database
        if config.auto_ingest:
            if progress_callback:
                try:
                    stats = {
                        "status": "ingesting",
                        "pages_scraped": len(pages),
                        "pages_failed": len(crawler.failed_urls),
                        "max_pages": config.max_pages,
                        "queue_remaining": 0,
                        "total_discovered": total_discovered,
                        "pages_left_to_fetch": 0,
                        "current_url": f"Vectorizing and ingesting '{target_filename}' into database...",
                    }
                    if asyncio.iscoroutinefunction(progress_callback):
                        asyncio.create_task(progress_callback(stats))
                    else:
                        progress_callback(stats)
                except Exception:
                    pass

            try:
                from ingestion.runner import IngestionPipeline
                logger.info(f"Auto-ingesting '{target_filename}' into vector database...")
                pipeline = IngestionPipeline(kb_dir=config.kb_dir)
                chunks_created = await pipeline.ingest_file(target_filename)
                ingested = True
                ingest_message = f" Successfully embedded and stored {chunks_created} vector chunks in DB."
            except Exception as e:
                logger.warning(
                    f"KB file saved, but database ingestion skipped or failed: {e}. "
                    f"You can run 'python -m ingestion.runner' once the database is available."
                )
                ingest_message = f" Saved to KB file. (DB ingestion note: {str(e)})"

        return CrawlReport(
            success=True,
            target_file=file_path,
            pages_scraped=len(pages),
            pages_failed=len(crawler.failed_urls),
            total_characters=total_chars,
            scraped_urls=[p.url for p in pages],
            ingested=ingested,
            chunks_ingested=chunks_created,
            total_discovered=total_discovered,
            pages_remaining=pages_remaining,
            max_pages=config.max_pages,
            message=(
                f"Successfully scraped {len(pages)} pages ({total_chars:,} characters) "
                f"into '{target_filename}'. Discovered {total_discovered} total URLs on site ({pages_remaining} unvisited).{ingest_message}"
            )
        )


# ============================================================================
# CLI Runner
# ============================================================================

def main():
    import argparse
    from app.core.logging import setup_logging

    setup_logging()

    parser = argparse.ArgumentParser(
        description="Ivan Chatbot Web Crawler: Scrape websites into Knowledge Base"
    )
    parser.add_argument(
        "--urls", "-u",
        nargs="+",
        default=None,
        help="One or more URLs to crawl/scrape (separated by spaces)"
    )
    parser.add_argument(
        "--file", "-f",
        type=str,
        default=None,
        help="Path to a text file containing URLs (one URL per line)"
    )
    parser.add_argument(
        "--max-depth", "-d",
        type=int,
        default=1,
        help="Maximum crawl depth (1 = seed URLs only, 2 = follow links 1 level, etc.)"
    )
    parser.add_argument(
        "--max-pages", "-m",
        type=int,
        default=15,
        help="Maximum total pages to scrape"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output filename in knowledge_base/ (e.g. Scraped_Site.md or Website.md)"
    )
    parser.add_argument(
        "--append", "-a",
        action="store_true",
        help="Append to target file instead of overwriting"
    )
    parser.add_argument(
        "--no-ingest",
        action="store_true",
        help="Skip database vector ingestion (only save .md file)"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.3,
        help="Delay between requests in seconds (default 0.3s)"
    )

    args = parser.parse_args()

    # Collect URLs from --urls argument and/or --file
    urls = list(args.urls or [])
    if args.file:
        if not os.path.exists(args.file):
            print(f"Error: URLs file '{args.file}' not found.")
            sys.exit(1)
        with open(args.file, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    urls.append(stripped)

    if not urls:
        print("Error: No URLs provided. Please specify --urls <url1> <url2> or --file <path/to/urls.txt>.")
        sys.exit(1)

    config = CrawlConfig(
        urls=urls,
        max_depth=args.max_depth,
        max_pages=args.max_pages,
        target_filename=args.output,
        append_mode=args.append,
        auto_ingest=not args.no_ingest,
        request_delay=args.delay
    )

    report = asyncio.run(WebCrawlerService.run(config))
    print("\n" + "=" * 60)
    print(f"CRAWL REPORT: {'SUCCESS' if report.success else 'FAILED'}")
    print("=" * 60)
    print(f"Target File:    {report.target_file}")
    print(f"Pages Scraped:  {report.pages_scraped}")
    print(f"Pages Failed:   {report.pages_failed}")
    print(f"Total Chars:    {report.total_characters:,}")
    print(f"DB Ingested:    {report.ingested} ({report.chunks_ingested} chunks)")
    print(f"Message:        {report.message}")
    if report.scraped_urls:
        print("\nScraped URLs:")
        for u in report.scraped_urls:
            print(f" - {u}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
