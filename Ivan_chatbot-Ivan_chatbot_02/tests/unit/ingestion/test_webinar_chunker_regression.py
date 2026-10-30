"""Unit and regression tests for webinar chunking, date normalization, and URL extraction."""

import pytest
from ingestion.chunker import StructureAwareChunker
from ingestion.parser import MarkdownASTParser
from ingestion.schemas import IngestionFileSpec, KnowledgeSourceType, ScopeType


@pytest.fixture
def chunker():
    return StructureAwareChunker()


@pytest.fixture
def parser():
    return MarkdownASTParser()


@pytest.fixture
def podcasts_file_spec():
    return IngestionFileSpec(
        file_path="knowledge_base/Podcasts.md",
        file_name="Podcasts.md",
        knowledge_base="Podcasts",
        source_type=KnowledgeSourceType.PUBLISHED_CONTENT,
        scope_type=ScopeType.SHARED,
        persona_id=None,
        checksum="dummy-podcasts-checksum"
    )


# ==============================================================================
# Date Parsing & Normalization Tests
# ==============================================================================

def test_parse_date_compact_yyyymmdd():
    """16. Compact dates such as 20261014 normalize correctly to YYYY-MM-DD."""
    assert StructureAwareChunker._parse_date("20261014") == "2026-10-14"
    assert StructureAwareChunker._parse_date("20260803") == "2026-08-03"
    assert StructureAwareChunker._parse_date("20260818") == "2026-08-18"
    assert StructureAwareChunker._parse_date("20260612") == "2026-06-12"


def test_parse_date_markdown_formatted():
    """17. Markdown-formatted date values parse correctly after stripping formatting."""
    assert StructureAwareChunker._parse_date("** 20261014 **") == "2026-10-14"
    assert StructureAwareChunker._parse_date("**20260818**") == "2026-08-18"
    assert StructureAwareChunker._parse_date(": 2026-10-14") == "2026-10-14"
    assert StructureAwareChunker._parse_date("**Upload date:** 20260803") == "2026-08-03"
    assert StructureAwareChunker._parse_date("July 15, 2026") == "2026-07-15"
    assert StructureAwareChunker._parse_date("2026-07-15") == "2026-07-15"


# ==============================================================================
# Webinar Metadata Extraction Tests
# ==============================================================================

def test_watch_url_extracted_from_webinar_link(chunker, parser, podcasts_file_spec):
    """18. 'Webinar Link:' direct URLs are extracted correctly."""
    raw_content = (
        "# Who Owns the Customer? | W3\n\n"
        "**Channel:** Cracking the Maturity Code with Nav Thethi\n\n"
        "**Upload date:** 20261014\n\n"
        "### URL\n"
        "Webinar Link: https://www.youtube.com/watch?v=B68lSxKSR8o\n"
    )
    nodes = parser.parse(raw_content)
    chunks = chunker.chunk_document(podcasts_file_spec, nodes)

    assert len(chunks) > 0
    meta = chunks[0].metadata
    assert meta.get("watch_url") == "https://www.youtube.com/watch?v=B68lSxKSR8o"
    assert meta.get("recording_url") == "https://www.youtube.com/watch?v=B68lSxKSR8o"
    assert meta.get("direct_watch_url") == "https://www.youtube.com/watch?v=B68lSxKSR8o"


def test_w3_ingestion_metadata(chunker, parser, podcasts_file_spec):
    """19. W3 receives the correct classification, publication date, and canonical URL."""
    raw_content = (
        "# Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3\n\n"
        "**Channel:** Cracking the Maturity Code with Nav Thethi\n\n"
        "**Upload date:** 20261014\n\n"
        "**Publication Date:** 2026-10-14\n\n"
        "**Direct Watch URL:** https://www.youtube.com/watch?v=B68lSxKSR8o\n\n"
        "# Podcast Episode Report: \"Who Owns the Customer? What Metrics Matter? Future of the C-Suite | W3\"\n\n"
        "## Participants\n"
        "### Host\n"
        "**Nav Thethi**\n\n"
        "### URL\n"
        "Webinar Link: https://www.youtube.com/watch?v=B68lSxKSR8o\n"
    )
    nodes = parser.parse(raw_content)
    chunks = chunker.chunk_document(podcasts_file_spec, nodes)

    assert len(chunks) > 0
    meta = chunks[0].metadata
    assert meta.get("content_kind") == "webinar"
    assert meta.get("is_webinar") is True
    assert meta.get("publication_date") == "2026-10-14"
    assert meta.get("webinar_number") == 3
    assert meta.get("watch_url") == "https://www.youtube.com/watch?v=B68lSxKSR8o"
    assert meta.get("recording_url") == "https://www.youtube.com/watch?v=B68lSxKSR8o"
    assert meta.get("canonical_url") == "https://www.youtube.com/watch?v=B68lSxKSR8o"


def test_ordinary_podcast_episode_metadata_preserved(chunker, parser, podcasts_file_spec):
    """20. Ordinary podcast episode metadata remains unchanged (podcast_episode, not webinar)."""
    raw_content = (
        "#### Episode 27: Why AI Model Collapse Is the Ultimate Enterprise GTM Risk\n\n"
        "- **Show:** The Nav Thethi Show\n"
        "- **Episode Number:** 27\n"
        "- **Publication Date:** 2026-07-15\n"
        "- **Guest:** Gary Lyng, Executive GTM Leader\n"
        "- **Direct Watch URL:** [Watch on YouTube](https://www.youtube.com/watch?v=FrhkVtVsGK0)\n"
    )
    nodes = parser.parse(raw_content)
    chunks = chunker.chunk_document(podcasts_file_spec, nodes)

    assert len(chunks) > 0
    meta = chunks[0].metadata
    assert meta.get("content_kind") == "podcast_episode"
    assert meta.get("is_webinar") is False
    assert meta.get("episode_number") == 27
    assert meta.get("publication_date") == "2026-07-15"
    assert meta.get("watch_url") == "https://www.youtube.com/watch?v=FrhkVtVsGK0"


def test_w1_and_w2_metadata_extracted(chunker, parser, podcasts_file_spec):
    """Verify W1 and W2 are correctly classified as webinars with normalized dates."""
    w1_content = (
        "# The Biggest Crack in the AI Business Case Has Finally Arrived | State of Strategic Maturity | W1\n\n"
        "**Channel:** Cracking the Maturity Code with Nav Thethi\n\n"
        "**Upload date:** 20260803\n\n"
        "### URL :\n"
        "Webinar Link: https://www.youtube.com/watch?v=Q1NoprQy21A\n"
    )
    nodes_w1 = parser.parse(w1_content)
    chunks_w1 = chunker.chunk_document(podcasts_file_spec, nodes_w1)
    assert chunks_w1[0].metadata.get("content_kind") == "webinar"
    assert chunks_w1[0].metadata.get("is_webinar") is True
    assert chunks_w1[0].metadata.get("publication_date") == "2026-08-03"
    assert chunks_w1[0].metadata.get("watch_url") == "https://www.youtube.com/watch?v=Q1NoprQy21A"

    w2_content = (
        "# Why CEOs Are Losing Trust in Marketing | The Integration Mandate | W2\n\n"
        "**Channel:** Cracking the Maturity Code with Nav Thethi\n\n"
        "**Upload date:** 20260818\n\n"
        "### URL\n"
        "Webinar Link: https://www.youtube.com/watch?v=DYcQNcwqw2Q\n"
    )
    nodes_w2 = parser.parse(w2_content)
    chunks_w2 = chunker.chunk_document(podcasts_file_spec, nodes_w2)
    assert chunks_w2[0].metadata.get("content_kind") == "webinar"
    assert chunks_w2[0].metadata.get("is_webinar") is True
    assert chunks_w2[0].metadata.get("publication_date") == "2026-08-18"
    assert chunks_w2[0].metadata.get("watch_url") == "https://www.youtube.com/watch?v=DYcQNcwqw2Q"


def test_pending_or_unapproved_candidates_not_classified_as_approved(chunker, parser, podcasts_file_spec):
    """21. Pending webinar candidates remain unapproved unless explicitly confirmed."""
    raw_content = (
        "# Future Strategic Topics | Draft Ideas\n\n"
        "Unapproved notes discussing potential future webinar topics.\n"
    )
    nodes = parser.parse(raw_content)
    chunks = chunker.chunk_document(podcasts_file_spec, nodes)
    assert len(chunks) > 0
    # Does not have explicit webinar classification
    assert chunks[0].metadata.get("content_kind") != "webinar"
    assert chunks[0].metadata.get("is_webinar") is not True
