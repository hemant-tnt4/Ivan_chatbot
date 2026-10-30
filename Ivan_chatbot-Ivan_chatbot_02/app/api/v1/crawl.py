"""
Crawl API endpoint for crawling web links into the knowledge base.
"""

from typing import List, Optional

from fastapi import APIRouter, HTTPException, Security, status
from pydantic import BaseModel, Field, field_validator

from app.api.v1.dependencies import require_api_key
from app.core.logging import logger
from ingestion.crawler import CrawlConfig, WebCrawlerService

router = APIRouter(tags=["Crawler"])


class CrawlRequest(BaseModel):
    """Request payload to initiate a website crawl and knowledge ingestion."""
    urls: Optional[List[str]] = Field(default=None, description="List of seed URLs to scrape or crawl (defaults to official Nav Thethi seeds if omitted)")
    max_depth: int = Field(default=1, ge=1, le=5, description="Crawl depth (1 = seed URLs only, 2 = follow 1 level of links)")
    max_pages: int = Field(default=20, ge=1, le=100, description="Maximum total pages to scrape")
    target_filename: Optional[str] = Field(default="Website.md", description="Target Markdown filename in knowledge_base/ (e.g. Website.md)")
    append_mode: bool = Field(default=True, description="Append to file instead of overwriting")
    auto_ingest: bool = Field(default=True, description="Automatically chunk, embed, and store in vector database")
    request_delay: float = Field(default=0.3, ge=0.0, le=5.0, description="Polite delay between requests (seconds)")

    @field_validator("urls")
    @classmethod
    def validate_urls(cls, v):
        if v is not None and len(v) == 0:
            raise ValueError("urls list cannot be empty when provided.")
        return v


class CrawlResponse(BaseModel):
    """Response payload returned upon completing the crawl."""
    success: bool
    target_file: str
    pages_scraped: int
    pages_failed: int
    total_characters: int
    scraped_urls: List[str]
    ingested: bool
    chunks_ingested: int
    total_discovered: int = 0
    pages_remaining: int = 0
    max_pages: int = 20
    message: str


@router.post("/crawl", response_model=CrawlResponse, status_code=status.HTTP_200_OK)
async def crawl_websites(
    request: CrawlRequest,
    _: None = Security(require_api_key)
):
    """
    Crawl one or more websites, extract structured knowledge in Markdown format,
    save to the knowledge base, and optionally ingest vector embeddings into the DB.
    """
    from ingestion.crawler import DEFAULT_SEED_URLS
    seed_urls = request.urls if (request.urls and len(request.urls) > 0) else list(DEFAULT_SEED_URLS)
    logger.info(f"Received crawl request: {len(seed_urls)} URLs, max_depth={request.max_depth}, max_pages={request.max_pages}")

    try:
        config = CrawlConfig(
            urls=seed_urls,
            max_depth=request.max_depth,
            max_pages=request.max_pages,
            target_filename=request.target_filename,
            append_mode=request.append_mode,
            auto_ingest=request.auto_ingest,
            request_delay=request.request_delay
        )

        report = await WebCrawlerService.run(config)
        return CrawlResponse(
            success=report.success,
            target_file=report.target_file,
            pages_scraped=report.pages_scraped,
            pages_failed=report.pages_failed,
            total_characters=report.total_characters,
            scraped_urls=report.scraped_urls,
            ingested=report.ingested,
            chunks_ingested=report.chunks_ingested,
            total_discovered=report.total_discovered,
            pages_remaining=report.pages_remaining,
            max_pages=report.max_pages,
            message=report.message
        )

    except Exception as e:
        logger.error(f"Crawl API execution failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "CrawlExecutionError",
                "message": f"Failed to complete web crawl: {str(e)}"
            }
        )
