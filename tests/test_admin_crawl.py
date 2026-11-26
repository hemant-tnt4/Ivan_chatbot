"""
Tests for Admin Panel Web Crawl background execution and progress polling endpoints.
"""

from unittest.mock import AsyncMock, patch
import uuid
import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.admin.router import _require_admin_role, _require_admin
from app.db.models import AdminUserModel
from ingestion.crawler import CrawlReport


@pytest.fixture
def mock_admin_user():
    return AdminUserModel(
        id=uuid.uuid4(),
        username="admin_test",
        email="admin@test.com",
        hashed_password="mock_hash",
        role="admin",
        is_active=True,
    )


@pytest.fixture(autouse=True)
def override_admin_auth(mock_admin_user):
    app.dependency_overrides[_require_admin_role] = lambda: mock_admin_user
    app.dependency_overrides[_require_admin] = lambda: mock_admin_user
    yield
    app.dependency_overrides.pop(_require_admin_role, None)
    app.dependency_overrides.pop(_require_admin, None)


@pytest.mark.asyncio
async def test_admin_crawl_background_dispatch():
    """Verify POST /api/v1/admin/kb/crawl returns 200 with job_id and status=running."""
    mock_report = CrawlReport(
        success=True,
        target_file="knowledge_base/Website.md",
        pages_scraped=5,
        pages_failed=0,
        total_characters=25000,
        scraped_urls=["https://www.navthethi.com"],
        ingested=True,
        chunks_ingested=12,
        total_discovered=18,
        pages_remaining=13,
        max_pages=5,
        message="Crawl completed successfully.",
    )

    with patch("app.admin.router._log_audit", new_callable=AsyncMock), \
         patch("ingestion.crawler.WebCrawlerService.run", new_callable=AsyncMock, return_value=mock_report):

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/v1/admin/kb/crawl",
                json={
                    "urls": ["https://www.navthethi.com"],
                    "max_depth": 1,
                    "max_pages": 5,
                    "target_filename": "Website.md",
                    "auto_ingest": True,
                    "sync": False,
                },
            )

            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True
            assert "job_id" in data
            assert data["status"] == "running"
            assert data["pages_left_to_fetch"] == 5
            assert data["total_discovered"] == 1


@pytest.mark.asyncio
async def test_admin_crawl_status_polling():
    """Verify GET /api/v1/admin/kb/crawl/status returns current job status and metrics."""
    import app.admin.router as router_mod

    test_job_id = "crawl_test_polling_123"
    router_mod._crawl_jobs[test_job_id] = {
        "job_id": test_job_id,
        "status": "running",
        "started_at": "2026-10-22T06:00:00Z",
        "completed_at": None,
        "user": "admin_test",
        "target_filename": "Website.md",
        "max_pages": 10,
        "pages_scraped": 4,
        "pages_failed": 0,
        "pages_left_to_fetch": 6,
        "queue_remaining": 8,
        "total_discovered": 12,
        "current_url": "https://www.navthethi.com/insights",
        "progress_pct": 40,
        "result": None,
        "error": None,
    }
    router_mod._latest_job_id = test_job_id

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Poll specific job_id
        response = await client.get(f"/api/v1/admin/kb/crawl/status?job_id={test_job_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == test_job_id
        assert data["status"] == "running"
        assert data["pages_scraped"] == 4
        assert data["pages_left_to_fetch"] == 6
        assert data["total_discovered"] == 12
        assert data["current_url"] == "https://www.navthethi.com/insights"

        # Poll latest without query param
        resp_latest = await client.get("/api/v1/admin/kb/crawl/status")
        assert resp_latest.status_code == 200
        data_latest = resp_latest.json()
        assert data_latest["job_id"] == test_job_id
        assert data_latest["progress_pct"] == 40


@pytest.mark.asyncio
async def test_admin_crawl_sync_mode():
    """Verify POST /api/v1/admin/kb/crawl with sync=True waits and returns final result report."""
    import app.admin.router as router_mod
    # Reset latest job id to prevent overlap check
    router_mod._latest_job_id = None

    mock_report = CrawlReport(
        success=True,
        target_file="knowledge_base/Website.md",
        pages_scraped=3,
        pages_failed=0,
        total_characters=18000,
        scraped_urls=["https://www.navthethi.com"],
        ingested=True,
        chunks_ingested=8,
        total_discovered=15,
        pages_remaining=12,
        max_pages=3,
        message="Crawl and ingestion completed.",
    )

    with patch("app.admin.router._log_audit", new_callable=AsyncMock), \
         patch("ingestion.crawler.WebCrawlerService.run", new_callable=AsyncMock, return_value=mock_report):

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/v1/admin/kb/crawl",
                json={
                    "urls": ["https://www.navthethi.com"],
                    "max_depth": 1,
                    "max_pages": 3,
                    "target_filename": "Website.md",
                    "auto_ingest": True,
                    "sync": True,
                },
            )

            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True
            assert data["pages_scraped"] == 3
            assert data["total_discovered"] == 15
            assert data["pages_remaining"] == 12
            assert data["chunks_ingested"] == 8
