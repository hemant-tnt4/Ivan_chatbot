"""
Regression test suite for Ingestion Metadata Extraction in chunker.py.

Tests verified corrections for:
- Hierarchy-aware guest extraction (e.g. `## Guests` -> `### Scott Brinker`).
- Numbered and unnumbered guest headings (e.g. `### 1. Scott Berg`).
- Content-based formats (`- **Guest:** Scott Berg`, `Guest\n\n**Name**`).
- Editorial classification (webinar vs podcast episode).
- Preserving non-person headings (Host, URL, Summary, Uncertainty) without treating them as guest names.
- Host exclusion (Nav Thethi is host, not guest).
"""

import pytest
from ingestion.chunker import StructureAwareChunker
from ingestion.schemas import IngestionFileSpec, KnowledgeSourceType, ScopeType


@pytest.fixture
def podcast_file_spec():
    return IngestionFileSpec(
        file_path="knowledge_base/Podcasts.md",
        file_name="Podcasts.md",
        knowledge_base="Podcasts",
        source_type=KnowledgeSourceType.PUBLISHED_CONTENT,
        scope_type=ScopeType.SHARED,
        checksum="test-checksum"
    )


class TestChunkerMetadataExtraction:
    """Verifies that chunker accurately extracts structured metadata and guest names."""

    def test_extract_guest_under_guests_heading(self, podcast_file_spec):
        # Structure: ## Guests \n ### Scott Brinker
        hierarchy = [
            'Podcast Episode Report: "The Biggest Crack in the AI Business Case Has Finally Arrived"',
            'Guests',
            'Scott Brinker'
        ]
        raw_content = (
            "Scott Brinker\n\n"
            "- **Professional Role/Organization**: Editor at ChiefMartec.com\n"
            "- **Career Background**: Longtime observer of marketing technology trends\n"
            "- **Areas of Expertise**: Marketing technology stacks\n"
        )
        meta = StructureAwareChunker._extract_structured_metadata(
            nodes=[],
            raw_content=raw_content,
            hierarchy=hierarchy,
            file_spec=podcast_file_spec
        )
        assert meta.get("guest_name") == "Scott Brinker"
        assert meta.get("guest_role") == "Editor at ChiefMartec.com"
        assert meta.get("content_kind") in ("webinar", "podcast_episode")

    def test_extract_numbered_guest_heading(self, podcast_file_spec):
        # Structure: ## Guests \n ### 1. Scott Berg
        hierarchy = [
            'Podcast Episode Report: "Why CEOs Are Losing Trust in Marketing | The Integration Mandate | W2"',
            'Guests',
            '1. Scott Berg'
        ]
        raw_content = (
            "1. Scott Berg\n\n"
            "- **Professional Role/Organization**: Strategic Growth Advisor\n"
            "- **Areas of Expertise**: GTM metrics, marketing-sales alignment\n"
        )
        meta = StructureAwareChunker._extract_structured_metadata(
            nodes=[],
            raw_content=raw_content,
            hierarchy=hierarchy,
            file_spec=podcast_file_spec
        )
        assert meta.get("guest_name") == "Scott Berg"
        assert meta.get("content_kind") == "webinar"
        assert meta.get("is_webinar") is True

    def test_extract_guest_from_markdown_bold_format(self, podcast_file_spec):
        # Structure: - **Guest:** Scott Berg
        hierarchy = ['Episode 10: Why CMOs Are Failing?']
        raw_content = (
            "- **Show:** The Nav Thethi Show\n"
            "- **Episode Number:** 10\n"
            "- **Guest:** Scott Berg, Chief Marketing Officer\n"
        )
        meta = StructureAwareChunker._extract_structured_metadata(
            nodes=[],
            raw_content=raw_content,
            hierarchy=hierarchy,
            file_spec=podcast_file_spec
        )
        assert meta.get("guest_name") == "Scott Berg"
        assert meta.get("guest_role") == "Chief Marketing Officer"
        assert meta.get("content_kind") == "podcast_episode"

    def test_panelist_and_speaker_headings(self, podcast_file_spec):
        hierarchy = [
            'State of Strategic Maturity',
            'Keynote Panelists',
            'Antonio Nieto-Rodriguez (The Executioner)'
        ]
        raw_content = "Global authority on project management and organizational agility."
        meta = StructureAwareChunker._extract_structured_metadata(
            nodes=[],
            raw_content=raw_content,
            hierarchy=hierarchy,
            file_spec=podcast_file_spec
        )
        assert meta.get("guest_name") == "Antonio Nieto-Rodriguez"

    def test_unrelated_section_headings_not_extracted_as_guests(self, podcast_file_spec):
        hierarchy = [
            'Podcast Episode Report: "The Biggest Crack in the AI Business Case Has Finally Arrived"',
            'Guests',
            'URL :'
        ]
        meta = StructureAwareChunker._extract_structured_metadata(
            nodes=[],
            raw_content="https://www.youtube.com/watch?v=xyz",
            hierarchy=hierarchy,
            file_spec=podcast_file_spec
        )
        assert meta.get("guest_name") == ""

    def test_host_not_extracted_as_guest(self, podcast_file_spec):
        hierarchy = [
            'Podcast Episode Report: "The Biggest Crack in the AI Business Case Has Finally Arrived"',
            'Host'
        ]
        raw_content = "Nav Thethi - Host of the YouTube podcast Cracking the Maturity Code"
        meta = StructureAwareChunker._extract_structured_metadata(
            nodes=[],
            raw_content=raw_content,
            hierarchy=hierarchy,
            file_spec=podcast_file_spec
        )
        assert meta.get("guest_name") == ""

    def test_guest_profile_hierarchy_extracts_person_not_child_section(self, podcast_file_spec):
        # Structure: ## Guest Profile: Zack Hamilton -> ### Professional Role and Organization
        hierarchy = [
            'Podcast Episode Report: "The Real Reason Customers Leave Your Brand"',
            'Guest Profile: Zack Hamilton',
            'Professional Role and Organization'
        ]
        raw_content = (
            "- **Current/Best-Supported Role:** Chief Customer Officer\n"
            "- **Areas of Expertise:** Customer retention and CX strategy\n"
        )
        meta = StructureAwareChunker._extract_structured_metadata(
            nodes=[],
            raw_content=raw_content,
            hierarchy=hierarchy,
            file_spec=podcast_file_spec
        )
        assert meta.get("guest_name") == "Zack Hamilton"
        assert meta.get("guest_role") == "Chief Customer Officer"
        assert meta.get("content_kind") == "podcast_episode"

    def test_webinar_metadata_inherited_from_document_context(self, podcast_file_spec):
        # Even if inner hierarchy lacks W1 due to markdown AST structure, inherited_meta provides webinar context
        hierarchy = [
            'Podcast Episode Report: "The Biggest Crack in the AI Business Case Has Finally Arrived" | State of Strategic Maturity',
            'Guests',
            'Scott Brinker'
        ]
        raw_content = "Scott Brinker discusses the marketing technology stack."
        inherited_meta = {
            "is_webinar": True,
            "webinar_number": 1,
            "episode_number": 1,
            "show_name": "Cracking the Maturity Code with Nav Thethi"
        }
        meta = StructureAwareChunker._extract_structured_metadata(
            nodes=[],
            raw_content=raw_content,
            hierarchy=hierarchy,
            file_spec=podcast_file_spec,
            inherited_meta=inherited_meta
        )
        assert meta.get("guest_name") == "Scott Brinker"
        assert meta.get("content_kind") == "webinar"
        assert meta.get("is_webinar") is True
        assert meta.get("webinar_number") == 1
        assert meta.get("show_name") == "Cracking the Maturity Code with Nav Thethi"

    def test_multiple_guests_under_same_webinar(self, podcast_file_spec):
        guests = ["1. Scott Berg", "2. Rhona Bradshaw", "3. Russ Finney"]
        expected = ["Scott Berg", "Rhona Bradshaw", "Russ Finney"]
        for g_heading, exp_name in zip(guests, expected):
            hierarchy = [
                'Podcast Episode Report: "Why CEOs Are Losing Trust in Marketing | The Integration Mandate | W2"',
                'Guests',
                g_heading
            ]
            meta = StructureAwareChunker._extract_structured_metadata(
                nodes=[],
                raw_content=f"{g_heading}\nDiscussion on integration.",
                hierarchy=hierarchy,
                file_spec=podcast_file_spec
            )
            assert meta.get("guest_name") == exp_name
            assert meta.get("content_kind") == "webinar"

    def test_parenthetical_role_extraction_from_heading(self, podcast_file_spec):
        hierarchy = [
            'State of Strategic Maturity',
            'The Titan Panel',
            'Scott Brinker (The Architect)'
        ]
        raw_content = "Discussion of marketing technology ecosystem orchestration."
        meta = StructureAwareChunker._extract_structured_metadata(
            nodes=[],
            raw_content=raw_content,
            hierarchy=hierarchy,
            file_spec=podcast_file_spec
        )
        assert meta.get("guest_name") == "Scott Brinker"
        assert meta.get("guest_role") == "The Architect"

    def test_guest_prefix_under_participants(self, podcast_file_spec):
        hierarchy = [
            'Podcast Episode Report: Brand Clarity, AI & the Future of Business Trust',
            'Participants',
            'Guest: Rich Kozak'
        ]
        raw_content = "Rich Kozak discusses brand clarity and trust."
        meta = StructureAwareChunker._extract_structured_metadata(
            nodes=[],
            raw_content=raw_content,
            hierarchy=hierarchy,
            file_spec=podcast_file_spec
        )
        assert meta.get("guest_name") == "Rich Kozak"

    def test_host_prefix_under_participants_not_extracted(self, podcast_file_spec):
        hierarchy = [
            'Podcast Episode Report: Brand Clarity, AI & the Future of Business Trust',
            'Participants',
            'Host: Nav Thethi'
        ]
        raw_content = "Nav Thethi hosting the discussion."
        meta = StructureAwareChunker._extract_structured_metadata(
            nodes=[],
            raw_content=raw_content,
            hierarchy=hierarchy,
            file_spec=podcast_file_spec
        )
        assert meta.get("guest_name") == ""

    def test_non_person_headings_never_extracted_as_guest(self, podcast_file_spec):
        non_person_sections = ["Summary", "Notes on Uncertainty", "Key Takeaways", "Limitations", "Co-Host"]
        for section in non_person_sections:
            hierarchy = [
                'Podcast Episode Report: "The Biggest Crack in the AI Business Case Has Finally Arrived"',
                'Guests',
                section
            ]
            meta = StructureAwareChunker._extract_structured_metadata(
                nodes=[],
                raw_content=f"{section} content details.",
                hierarchy=hierarchy,
                file_spec=podcast_file_spec
            )
            assert meta.get("guest_name") == "", f"Heading '{section}' was incorrectly extracted as guest name"

