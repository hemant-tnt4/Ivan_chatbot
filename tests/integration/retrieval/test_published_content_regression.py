import pytest
from app.core.config import settings
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentResult, IntentType, KnownTopic
from app.retrieval.embeddings import get_embedding_service
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope
from ingestion.crawler import AsyncWebCrawler, CrawlConfig


def test_kb_router_published_content_mappings():
    """Verify KBRouter maps PODCASTS, WEBSITE, and MEDIA to published knowledge bases."""
    router = KBRouter()

    # PODCASTS must include both Podcasts and Website Export
    assert KnownTopic.PODCASTS in router.TOPIC_TO_KNOWLEDGE_BASES
    assert "Podcasts" in router.TOPIC_TO_KNOWLEDGE_BASES[KnownTopic.PODCASTS]
    assert "Website Export" in router.TOPIC_TO_KNOWLEDGE_BASES[KnownTopic.PODCASTS]

    # WEBSITE must include Website Export and Podcasts
    assert KnownTopic.WEBSITE in router.TOPIC_TO_KNOWLEDGE_BASES
    assert "Website Export" in router.TOPIC_TO_KNOWLEDGE_BASES[KnownTopic.WEBSITE]
    assert "Podcasts" in router.TOPIC_TO_KNOWLEDGE_BASES[KnownTopic.WEBSITE]

    # MEDIA must include Media and Website Export
    assert KnownTopic.MEDIA_CONTENT in router.TOPIC_TO_KNOWLEDGE_BASES
    assert "Media" in router.TOPIC_TO_KNOWLEDGE_BASES[KnownTopic.MEDIA_CONTENT]
    assert "Website Export" in router.TOPIC_TO_KNOWLEDGE_BASES[KnownTopic.MEDIA_CONTENT]


def test_kb_router_infers_published_guest_topics():
    """Verify router infers both PODCASTS and WEBSITE topics for known published interviewees."""
    router = KBRouter()

    topics = router._infer_topics_from_query("There is a podcast with Rhona Bradshaw. What was it about?")
    assert KnownTopic.PODCASTS in topics
    assert KnownTopic.WEBSITE in topics

    # Follow-up episode question
    ep_topics = router._infer_topics_from_query("Where can I watch the full episode?")
    assert KnownTopic.PODCASTS in ep_topics


def test_kb_router_cross_references_published_bases():
    """Verify that selecting Podcasts automatically includes Website Export and vice versa."""
    router = KBRouter()

    # Dynamic selection of 'Podcasts'
    intent = IntentResult(
        intent_type=IntentType.INFORMATIONAL,
        query="There is a podcast with Rhona Bradshaw. What was it about?",
        topics=["podcasts"],
        selected_knowledge_bases=["Podcasts"],
        confidence=0.9,
        requires_knowledge=True
    )
    decision = router.route(intent, available_knowledge_bases=["Podcasts", "Website Export"])
    assert "Podcasts" in decision.knowledge_base_filters
    assert "Website Export" in decision.knowledge_base_filters


def test_crawler_sitemap_and_rss_discovery():
    """Verify crawler correctly parses sitemap XML <loc> and RSS feed <link> tags."""
    crawler = AsyncWebCrawler(CrawlConfig(urls=["https://www.navthethi.com"]))

    sitemap_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
        <url>
            <loc>https://www.navthethi.com/blog/2026/05/how-ai-creates-full-stack-customer-experience-from-legacy-systems-to-hyper-personalization.html</loc>
        </url>
        <url>
            <loc>https://www.navthethi.com/blog/2026/06/beyond-transformation-theater.html</loc>
        </url>
    </urlset>
    """
    discovered_urls = crawler._extract_xml_urls(sitemap_xml, "https://www.navthethi.com/sitemap.xml")
    assert len(discovered_urls) == 2
    assert "https://www.navthethi.com/blog/2026/05/how-ai-creates-full-stack-customer-experience-from-legacy-systems-to-hyper-personalization.html" in discovered_urls

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
        <channel>
            <item>
                <title>Titan Panel</title>
                <link>https://www.navthethi.com/blog/titan-panel.html</link>
            </item>
        </channel>
    </rss>
    """
    discovered_feed = crawler._extract_xml_urls(rss_xml, "https://www.navthethi.com/feed")
    assert len(discovered_feed) == 1
    assert "https://www.navthethi.com/blog/titan-panel.html" in discovered_feed


@pytest.mark.asyncio
async def test_rhona_bradshaw_article_retrieval(db_session):
    """Verify actual vector retrieval returns Website.md chunks for Rhona Bradshaw."""
    embedding_service = get_embedding_service()
    retriever = Retriever(db_session, embedding_service)

    query = RetrievalQuery(
        query_text="There is a podcast with Rhona Bradshaw. What was it about?",
        top_k=5,
        knowledge_base_filters=["Podcasts", "Website Export"],
        min_score=settings.RETRIEVAL_MIN_SIMILARITY_SCORE,
        scope=RetrievalScope(
            include_global=True,
            include_shared=True,
            include_persona=False
        )
    )

    result = await retriever.retrieve(query)
    assert len(result.evidence) > 0

    # Top chunk must be from Website.md discussing Rhona Bradshaw
    top_chunk = result.evidence[0]
    assert top_chunk.document_name == "Website.md"
    assert "Rhona Bradshaw" in top_chunk.content or "Podcast Highlights" in top_chunk.content


@pytest.mark.asyncio
async def test_rhona_bradshaw_watch_link_retrieval(db_session):
    """Verify Chunk 595 containing the official watch link is retrieved with score threshold 0.25."""
    embedding_service = get_embedding_service()
    retriever = Retriever(db_session, embedding_service)

    query = RetrievalQuery(
        query_text="Where can I watch the full episode with Rhona Bradshaw?",
        top_k=5,
        knowledge_base_filters=["Podcasts", "Website Export"],
        min_score=settings.RETRIEVAL_MIN_SIMILARITY_SCORE,
        scope=RetrievalScope(
            include_global=True,
            include_shared=True,
            include_persona=False
        )
    )

    result = await retriever.retrieve(query)
    assert len(result.evidence) > 0

    # Ensure chunk with YouTube watch link is retrieved
    has_watch_link = any("https://nav.ac/cmc24" in ev.content for ev in result.evidence)
    assert has_watch_link, "Expected official episode link https://nav.ac/cmc24 in retrieved evidence"


@pytest.mark.asyncio
async def test_second_published_article_retrieval_generalization(db_session):
    """Verify vector retrieval generalizes to another published article (Titan Panel with Scott Brinker)."""
    embedding_service = get_embedding_service()
    retriever = Retriever(db_session, embedding_service)

    query = RetrievalQuery(
        query_text="What was discussed in the Titan panel with Scott Brinker?",
        top_k=5,
        knowledge_base_filters=["Podcasts", "Website Export"],
        min_score=settings.RETRIEVAL_MIN_SIMILARITY_SCORE,
        scope=RetrievalScope(
            include_global=True,
            include_shared=True,
            include_persona=False
        )
    )

    result = await retriever.retrieve(query)
    assert len(result.evidence) > 0

    # Evidence must contain Scott Brinker / Titan panel from Website.md
    has_scott_brinker = any("Scott Brinker" in ev.content for ev in result.evidence)
    assert has_scott_brinker, "Expected Scott Brinker / Titan Panel evidence in retrieved chunks"
