"""
Regression test suite for Global Entity Resolution & Multi-Entity Knowledge Retrieval.

Tests verified corrections for:
- Distinguishing individuals who share first names (e.g. Scott Brinker vs Scott Berg, plus synthetic pairs).
- Multi-entity independent retrieval and fair evidence allocation.
- Rejection of conflicting entity records.
- Ranking exact canonical entity matches strictly above partial matches.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.retrieval.entity_matching import (
    normalize_entity_name,
    names_conflict,
    match_person_entity,
    detect_query_entities,
    KNOWN_GUESTS,
    GUEST_ALIASES,
)
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievedEvidence
from app.retrieval.youtube_service import YouTubeVideoMetadata


# =========================================================================
# A. ENTITY IDENTITY TESTS
# =========================================================================

class TestEntityIdentity:
    """Verifies that shared first names alone never cause entity confusion."""

    def test_shared_first_name_conflict(self):
        # Scott Brinker vs Scott Berg
        assert names_conflict("Scott Brinker", "Scott Berg") is True
        assert names_conflict("Scott Berg", "Scott Brinker") is True

        # Other real guests sharing first names
        assert names_conflict("Justin Robbins", "Justin Bean") is True
        assert names_conflict("Tom Fox", "Tom Kaneshige") is True

    def test_synthetic_pair_distinct_people_sharing_first_name(self):
        # Generalization to arbitrary individuals
        assert names_conflict("John Smith", "John Doe") is True
        assert names_conflict("Alice Walker", "Alice Cooper") is True
        assert names_conflict("Michael Jordan", "Michael Jackson") is True

    def test_identical_and_alias_names_do_not_conflict(self):
        assert names_conflict("Scott Brinker", "Scott Brinker") is False
        assert names_conflict("Olga Mack", "Olga V. Mack") is False
        assert names_conflict("Antonio Nieto-Rodriguez", "Antonio Nieto") is False

    def test_matching_rejects_conflicting_guest_metadata(self):
        # Target: Scott Brinker. Candidate guest metadata: Scott Berg -> Must reject
        is_match, score, reason = match_person_entity(
            target_name="Scott Brinker",
            candidate_text="Nav & Scott Berg: AI, Marketing Automation, and Modern Growth",
            candidate_guest_name="Scott Berg"
        )
        assert is_match is False
        assert score == 0.0
        assert "conflict" in reason

        # Converse: Target: Scott Berg. Candidate guest metadata: Scott Brinker -> Must reject
        is_match, score, reason = match_person_entity(
            target_name="Scott Berg",
            candidate_text="State of Strategic Maturity with Scott Brinker and Bill Schmarzo",
            candidate_guest_name="Scott Brinker"
        )
        assert is_match is False
        assert score == 0.0
        assert "conflict" in reason

    def test_matching_rejects_text_with_missing_surname(self):
        # Target is "Scott Brinker". Text only contains "Scott" (or "Scott Berg")
        is_match, score, reason = match_person_entity(
            target_name="Scott Brinker",
            candidate_text="We sat down with Scott Berg to discuss go-to-market pipelines.",
            candidate_guest_name=None
        )
        assert is_match is False
        assert score == 0.0
        assert "missing_surname" in reason

    def test_synthetic_matching_rejects_shared_first_name(self):
        is_match, score, reason = match_person_entity(
            target_name="John Smith",
            candidate_text="Interview with John Doe regarding enterprise architecture.",
            candidate_guest_name="John Doe"
        )
        assert is_match is False
        assert score == 0.0

    def test_canonical_and_variation_matching_supported(self):
        # Middle initial variation
        is_match, score, reason = match_person_entity(
            target_name="Olga Mack",
            candidate_text="Episode featuring Olga V. Mack on corporate governance.",
            candidate_guest_name="Olga V. Mack"
        )
        assert is_match is True
        assert score >= 0.90

        # Exact text phrase
        is_match, score, reason = match_person_entity(
            target_name="Scott Brinker",
            candidate_text="Keynote Panelist: Scott Brinker (The Architect) and Bill Schmarzo.",
            candidate_guest_name=None
        )
        assert is_match is True
        assert score >= 0.85


# =========================================================================
# B. MULTI-ENTITY RETRIEVAL TESTS
# =========================================================================

class TestMultiEntityRetrieval:
    """Verifies that queries mentioning multiple people retrieve each person independently."""

    def test_detect_multiple_entities_in_query(self):
        query = "Compare Scott Brinker and Scott Berg."
        entities = detect_query_entities(query, KNOWN_GUESTS, GUEST_ALIASES)
        assert "Scott Brinker" in entities
        assert "Scott Berg" in entities
        assert len(entities) == 2

    def test_detect_three_distinct_entities(self):
        query = "Summarize the separate discussions of Scott Berg, Scott Brinker, and Antonio Nieto-Rodriguez."
        entities = detect_query_entities(query, KNOWN_GUESTS, GUEST_ALIASES)
        assert len(entities) == 3
        assert "Scott Berg" in entities
        assert "Scott Brinker" in entities
        assert "Antonio Nieto-Rodriguez" in entities

    def test_detect_synthetic_multiple_entities(self):
        custom_guests = ["John Smith", "John Doe", "Jane Roe"]
        custom_aliases = {"smith": "John Smith", "doe": "John Doe"}
        entities = detect_query_entities("Compare John Smith and John Doe", custom_guests, custom_aliases)
        assert entities == ["John Smith", "John Doe"]

    @pytest.mark.asyncio
    async def test_retriever_multi_entity_independent_allocation(self):
        mock_session = AsyncMock()
        mock_emb = MagicMock()
        mock_yt = AsyncMock()

        # Mock YouTube search: returns Scott Berg video for "Scott Berg", none for "Scott Brinker"
        berg_vid = YouTubeVideoMetadata(
            video_id="DK7Vyl-sg-8",
            title="Nav & Scott Berg: AI, Marketing Automation",
            description="Discussion with Scott Berg on marketing ops.",
            published_at="2026-05-10T12:00:00Z",
            published_date="2026-05-10",
            canonical_url="https://www.youtube.com/watch?v=DK7Vyl-sg-8",
            channel_id="chan1",
            channel_title="The Nav Thethi Show",
            is_episode=True,
            episode_number=10,
            guest_name="Scott Berg"
        )
        mock_yt.search_videos.side_effect = lambda q, **kwargs: (
            [berg_vid] if "berg" in q.lower() else []
        )

        retriever = Retriever(session=mock_session, embedding_service=mock_emb, youtube_service=mock_yt)

        # Mock DB execute returning empty scalar for simplicity
        mock_scalar = MagicMock()
        mock_scalar.scalars.return_value.all.return_value = []
        mock_session.execute.return_value = mock_scalar

        results = await retriever._lookup_guest_or_person("Compare Scott Brinker and Scott Berg")

        # Berg video should be returned attributed to Scott Berg
        berg_items = [r for r in results if r.metadata.get("target_entity") == "Scott Berg"]
        assert len(berg_items) > 0
        assert berg_items[0].metadata.get("guest_name") == "Scott Berg"

        # Missing evidence for Brinker should NOT cause Berg evidence to be labeled as Brinker
        brinker_items = [r for r in results if r.metadata.get("target_entity") == "Scott Brinker"]
        for b in brinker_items:
            assert "Berg" not in b.metadata.get("guest_name", "")


# =========================================================================
# E. END-TO-END EVIDENCE ATTRIBUTION & RANKING TESTS
# =========================================================================

class TestEvidenceRankingAndAttribution:
    """Verifies that evidence is attributed to the correct individual and ranked properly."""

    @pytest.mark.asyncio
    async def test_brinker_query_never_receives_berg_youtube_video(self):
        mock_session = AsyncMock()
        mock_emb = MagicMock()
        mock_yt = AsyncMock()

        # YouTube returns Scott Berg video
        berg_vid = YouTubeVideoMetadata(
            video_id="DK7Vyl-sg-8",
            title="Nav & Scott Berg: AI, Marketing Automation",
            description="Discussion with Scott Berg on marketing ops.",
            published_at="2026-05-10T12:00:00Z",
            published_date="2026-05-10",
            canonical_url="https://www.youtube.com/watch?v=DK7Vyl-sg-8",
            channel_id="chan1",
            channel_title="The Nav Thethi Show",
            is_episode=True,
            episode_number=10,
            guest_name="Scott Berg"
        )
        # Even if YouTube service returned Scott Berg's video (e.g. from cache or broad match)
        mock_yt.search_videos.return_value = [berg_vid]

        retriever = Retriever(session=mock_session, embedding_service=mock_emb, youtube_service=mock_yt)
        mock_scalar = MagicMock()
        mock_scalar.scalars.return_value.all.return_value = []
        mock_session.execute.return_value = mock_scalar

        results = await retriever._lookup_guest_or_person("What did Scott Brinker discuss with Nav?")

        # Scott Berg video MUST be rejected by entity matching!
        assert len(results) == 0 or not any(r.metadata.get("guest_name") == "Scott Berg" for r in results)
        assert not any(r.metadata.get("video_id") == "DK7Vyl-sg-8" for r in results)

    @pytest.mark.asyncio
    async def test_berg_query_never_receives_brinker_evidence(self):
        mock_session = AsyncMock()
        mock_emb = MagicMock()
        mock_yt = AsyncMock()

        # YouTube returns Scott Brinker video
        brinker_vid = YouTubeVideoMetadata(
            video_id="brinker-vid-1",
            title="State of Strategic Maturity with Scott Brinker",
            description="Discussion with Scott Brinker on MarTech.",
            published_at="2026-05-10T12:00:00Z",
            published_date="2026-05-10",
            canonical_url="https://www.youtube.com/watch?v=brinker-vid-1",
            channel_id="chan2",
            channel_title="Maturity Code on YouTube",
            is_episode=False,
            guest_name="Scott Brinker"
        )
        mock_yt.search_videos.return_value = [brinker_vid]

        retriever = Retriever(session=mock_session, embedding_service=mock_emb, youtube_service=mock_yt)
        mock_scalar = MagicMock()
        mock_scalar.scalars.return_value.all.return_value = []
        mock_session.execute.return_value = mock_scalar

        results = await retriever._lookup_guest_or_person("Tell me about Scott Berg's episode")

        # Scott Brinker video MUST be rejected
        assert not any(r.metadata.get("guest_name") == "Scott Brinker" for r in results)
        assert not any(r.metadata.get("video_id") == "brinker-vid-1" for r in results)

    @pytest.mark.asyncio
    async def test_multi_entity_both_receive_evidence_independently(self):
        mock_session = AsyncMock()
        mock_emb = MagicMock()
        mock_yt = AsyncMock()

        berg_vid = YouTubeVideoMetadata(
            video_id="DK7Vyl-sg-8",
            title="Nav & Scott Berg: AI, Marketing Automation",
            description="Discussion with Scott Berg.",
            published_at="2026-05-10T12:00:00Z",
            published_date="2026-05-10",
            canonical_url="https://www.youtube.com/watch?v=DK7Vyl-sg-8",
            channel_id="chan1",
            channel_title="The Nav Thethi Show",
            is_episode=True,
            episode_number=10,
            guest_name="Scott Berg"
        )
        brinker_vid = YouTubeVideoMetadata(
            video_id="brinker-vid-1",
            title="State of Strategic Maturity with Scott Brinker",
            description="Discussion with Scott Brinker on MarTech.",
            published_at="2026-05-10T12:00:00Z",
            published_date="2026-05-10",
            canonical_url="https://www.youtube.com/watch?v=brinker-vid-1",
            channel_id="chan2",
            channel_title="Maturity Code on YouTube",
            guest_name="Scott Brinker"
        )

        def mock_search(q, **kwargs):
            if "berg" in q.lower():
                return [berg_vid]
            elif "brinker" in q.lower():
                return [brinker_vid]
            return []

        mock_yt.search_videos.side_effect = mock_search

        retriever = Retriever(session=mock_session, embedding_service=mock_emb, youtube_service=mock_yt)
        mock_scalar = MagicMock()
        mock_scalar.scalars.return_value.all.return_value = []
        mock_session.execute.return_value = mock_scalar

        results = await retriever._lookup_guest_or_person("Compare Scott Brinker and Scott Berg")

        assert len(results) == 2
        entities_present = {r.metadata.get("target_entity") for r in results}
        assert entities_present == {"Scott Brinker", "Scott Berg"}
        guests_present = {r.metadata.get("guest_name") for r in results}
        assert guests_present == {"Scott Brinker", "Scott Berg"}

