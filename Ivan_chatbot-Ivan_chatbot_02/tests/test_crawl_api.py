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
