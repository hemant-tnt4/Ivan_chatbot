from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from app.api.v1 import dependencies
from app.main import app
from ingestion.crawler import CrawlReport

TEST_API_KEY = "test-ivan-api-key"


@pytest.fixture(autouse=True)
def configure_test_api_key(monkeypatch):
    monkeypatch.setattr(dependencies.settings, "IVAN_API_KEY", SecretStr(TEST_API_KEY))
    monkeypatch.setattr(dependencies.settings, "IVAN_AUTH_DISABLED", False)


@pytest.mark.asyncio
async def test_crawl_api_endpoint_success():
    """Verify POST /api/v1/crawl returns 200 with crawl summary."""
    mock_report = CrawlReport(
        success=True,
        target_file="knowledge_base/Scraped_example_com.md",
        pages_scraped=3,
        pages_failed=0,
        total_characters=1500,
        scraped_urls=["https://example.com/page1", "https://example.com/page2"],
        ingested=True,
        chunks_ingested=6,
        message="Successfully scraped 3 pages."
    )

    with patch("app.api.v1.crawl.WebCrawlerService.run", return_value=mock_report):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/v1/crawl",
                json={
                    "urls": ["https://example.com"],
                    "max_depth": 2,
                    "max_pages": 5,
                    "target_filename": "Scraped_example_com.md",
                    "auto_ingest": True
                },
                headers={"X-Ivan-API-Key": TEST_API_KEY}
            )

            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True
            assert data["pages_scraped"] == 3
            assert data["chunks_ingested"] == 6
            assert data["target_file"] == "knowledge_base/Scraped_example_com.md"
            assert len(data["scraped_urls"]) == 2


@pytest.mark.asyncio
async def test_crawl_api_endpoint_validation_error():
    """Verify POST /api/v1/crawl validates payload (empty URLs)."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/crawl",
            json={
                "urls": [],
                "max_depth": 1
            },
            headers={"X-Ivan-API-Key": TEST_API_KEY}
        )
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_async_web_crawler_no_deadlock_when_pages_less_than_max():
    """Verify AsyncWebCrawler exits promptly and does not hang when total pages is less than max_pages."""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    from ingestion.crawler import AsyncWebCrawler, CrawlConfig

    config = CrawlConfig(
        urls=["https://example.com"],
        max_depth=1,
        max_pages=20,  # 20 max, but only 1 page available
        request_delay=0.0
    )
    crawler = AsyncWebCrawler(config)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "text/html"}
    mock_resp.url = "https://example.com"
    mock_resp.text = "<html><body><h1>Example Header</h1><p>This is test content that has enough length to qualify as valid markdown.</p></body></html>"

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_resp
        # Must finish within 3 seconds, proving no deadlock occurs
        pages = await asyncio.wait_for(crawler.crawl(), timeout=3.0)
        assert len(pages) >= 1

