import re
from unittest.mock import AsyncMock, MagicMock
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentChunkModel, DocumentModel
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievedEvidence
from app.retrieval.youtube_service import YouTubePodcastService


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture
def mock_session():
    session = AsyncMock(spec=AsyncSession)
    session.execute = AsyncMock()
    return session


@pytest.fixture
def mock_embedding_service():
    service = AsyncMock()
    service.embed_text = AsyncMock(return_value=[0.1] * 1536)
    return service


@pytest.fixture
def mock_youtube_service():
    """YouTube service that returns no videos (indexed records only)."""
    service = AsyncMock(spec=YouTubePodcastService)
    service.get_channel_videos = AsyncMock(return_value=[])
    service.primary_channel_id = "UC096iJatjqhDG0JQrjtEK2Q"
    service.secondary_channel_id = "UCAXegx7fGly_3S-urgpg3vQ"
    return service


@pytest.fixture
def retriever(mock_session, mock_embedding_service, mock_youtube_service):
    return Retriever(
        session=mock_session,
        embedding_service=mock_embedding_service,
        youtube_service=mock_youtube_service,
    )


def create_guest_chunk(
    chunk_id: str,
    guest_name: str,
    guest_role: str = "",
    show_name: str = "The Nav Thethi Show",
    episode_number: int = None,
    episode_title: str = "",
    watch_url: str = "",
    content_kind: str = "podcast_episode",
) -> DocumentChunkModel:
    chunk = MagicMock(spec=DocumentChunkModel)
    chunk.id = chunk_id
    chunk.document_id = "doc-123"
    chunk.content = f"{show_name} Episode {episode_number} | {guest_name}" if episode_number else f"{show_name} | {guest_name}"
    chunk.heading_path = f"Podcasts > {show_name} | E{episode_number}" if episode_number else f"Podcasts > {show_name}"
    chunk.section = "Podcasts"
    chunk.subsection = show_name
    chunk.source_type = "PUBLISHED_CONTENT"
    chunk.scope_type = "shared"
    chunk.persona_id = None
    chunk.token_count = 120
    chunk.chunk_index = 0
    chunk.chunk_metadata = {
        "guest_name": guest_name,
        "guest_role": guest_role,
        "content_kind": content_kind,
        "show_name": show_name,
        "episode_number": episode_number,
        "episode_title": episode_title,
        "watch_url": watch_url,
        "direct_watch_url": watch_url,
    }
    doc = MagicMock(spec=DocumentModel)
    doc.name = "Podcasts.md"
    doc.knowledge_base = "Podcasts"
    chunk.document = doc
    return chunk


def _set_db_chunks(mock_session, chunks):
    result = MagicMock()
    result.scalars.return_value.all.return_value = chunks
    mock_session.execute = AsyncMock(return_value=result)


# ==============================================================================
# 1. Intent detection
# ==============================================================================

@pytest.mark.parametrize(
    "question",
    [
        "Can you provide me a list of guests who appeared on Nav's podcast?",
        "List all podcast guests.",
        "Who has Nav interviewed?",
        "Who were the guests on The Nav Thethi Show?",
        "Who has appeared on the podcast?",
        "How many guests have been on the show?",
        "Give me the guest roster of CTMC.",
    ],
)
def test_roster_intent_positive(retriever, question):
    assert Retriever._is_guest_roster_query(question) is True


@pytest.mark.parametrize(
    "question",
    [
        "Has Scott Brinker appeared on the podcast?",   # named person -> per-guest path
        "Find episodes featuring Bill Schmarzo.",       # named person
        "Who was the latest guest?",                    # recency -> latest-episode path
        "What was episode 27 about?",                   # exact episode
        "Show episodes about customer experience.",     # topic search
        "How many views did the latest video get?",     # stats
        "Do you have a podcast?",                       # no consolidated roster ask
    ],
)
def test_roster_intent_negative(retriever, question):
    assert Retriever._is_guest_roster_query(question) is False


# ==============================================================================
# 2. Roster built from structured metadata, deduplicated, show-grouped
# ==============================================================================

@pytest.mark.asyncio
async def test_roster_consolidates_guests_without_duplicates(retriever, mock_session):
    """Gary Lyng appears in 3 indexed episode chunks but must be listed once with 3 episodes."""
    chunks = [
        create_guest_chunk("c27", "Gary Lyng", "Executive GTM Leader", episode_number=27,
                           episode_title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
                           watch_url="https://www.youtube.com/watch?v=FrhkVtVsGK0"),
        create_guest_chunk("c26", "Gary Lyng", "Executive GTM Leader", episode_number=26,
                           episode_title="The Hidden Budget Drain Destroying Your Pipeline (How to Fix the Broken CMO-CFO Relationship for GTM Growth)",
                           watch_url="https://www.youtube.com/watch?v=UkSgGhiPec4"),
        create_guest_chunk("c25", "Gary Lyng", "Executive GTM Leader", episode_number=25,
                           episode_title='Why Modern GTM Fails Without a "Content Mesh" Integration',
                           watch_url="https://www.youtube.com/watch?v=UU8BNp3UYak"),
        create_guest_chunk("c24", "Thomas (Tom) Fox", "Chief Compliance Officer", episode_number=24,
                           episode_title="From Red Tape to ROI: The Ethics Profit Advantage",
                           watch_url="https://www.youtube.com/watch?v=Kc6lQXWizwc"),
    ]
    _set_db_chunks(mock_session, chunks)

    roster = await retriever._lookup_guest_roster("Can you provide me a list of guests who appeared on Nav's podcast?")
    assert roster is not None
    assert roster.metadata.get("content_kind") == "podcast_guest_roster"
    assert roster.metadata.get("guest_counts", {}).get("tnt") == 2
    # "Nav's podcast" scopes the roster to The Nav Thethi Show, not CTMC
    assert roster.metadata.get("guest_counts", {}).get("ctmc") == 0
    assert "Cracking the Maturity Code (CTMC)" not in roster.content

    # Gary Lyng must have all three verifiable episode links, each exactly once
    assert roster.content.count("watch?v=FrhkVtVsGK0") == 1
    assert roster.content.count("watch?v=UkSgGhiPec4") == 1
    assert roster.content.count("watch?v=UU8BNp3UYak") == 1
    assert roster.content.count("**Thomas (Tom) Fox**") == 1
    # Non-exhaustive guardrail is explicit
    assert "not an exhaustive claim" in roster.content


@pytest.mark.asyncio
async def test_roster_alias_dedupe_variants(retriever, mock_session):
    """'Dr. David Gruder' and 'David Gruder' index variants resolve to a single entry."""
    chunks = [
        create_guest_chunk("g20", "Dr. David Gruder", "America's Integrity Expert", episode_number=20,
                           episode_title="Leadership and Inner Alignment: Overcoming Fear and Building Trust",
                           watch_url="https://www.youtube.com/watch?v=Uv8jrBfEzMc"),
        create_guest_chunk("g20b", "David Gruder", "Psychologist", episode_number=20,
                           episode_title="Leadership and Inner Alignment: Overcoming Fear and Building Trust",
                           watch_url="https://www.youtube.com/watch?v=Uv8jrBfEzMc"),
    ]
    _set_db_chunks(mock_session, chunks)

    roster = await retriever._lookup_guest_roster("List all podcast guests.")
    assert roster is not None
    gruder_lines = [ln for ln in roster.content.splitlines() if "Gruder" in ln and "Episode " in ln]
    assert len(gruder_lines) == 1


@pytest.mark.asyncio
async def test_roster_distinguishes_both_shows_when_unscoped(retriever, mock_session):
    chunks = [
        create_guest_chunk("c1", "Gary Lyng", "Executive GTM Leader", show_name="The Nav Thethi Show",
                           episode_number=27, episode_title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
                           watch_url="https://www.youtube.com/watch?v=FrhkVtVsGK0"),
        create_guest_chunk("c2", "Bill Schmarzo", "AI & Big Data Strategist", show_name="Cracking the Maturity Code",
                           episode_number=19, episode_title="Data Economics & Value", watch_url="https://www.youtube.com/watch?v=oxcKCAV6N6I"),
    ]
    _set_db_chunks(mock_session, chunks)

    roster = await retriever._lookup_guest_roster("List all podcast guests.")
    assert roster.metadata.get("guest_counts") == {"tnt": 1, "ctmc": 1}
    # The two shows must be presented in separate, labeled groups
    idx_tnt = roster.content.find("The Nav Thethi Show (TNT)")
    idx_ctmc = roster.content.find("Cracking the Maturity Code (CTMC)")
    assert idx_tnt != -1 and idx_ctmc != -1
    assert roster.content.find("**Gary Lyng**") < idx_ctmc  # TNT block precedes CTMC block
    assert roster.content.find("**Bill Schmarzo**") > idx_ctmc


@pytest.mark.asyncio
async def test_roster_ctmc_scope_only_returns_ctmc_group(retriever, mock_session):
    chunks = [
        create_guest_chunk("c1", "Gary Lyng", show_name="The Nav Thethi Show", episode_number=27),
        create_guest_chunk("c2", "Bill Schmarzo", show_name="Cracking the Maturity Code",
                           episode_number=19, episode_title="Data Economics & Value", watch_url="https://www.youtube.com/watch?v=oxcKCAV6N6I"),
        create_guest_chunk("c3", "Tabitha Dunn", show_name="Cracking the Maturity Code",
                           episode_number=20, episode_title="CX Leadership at Global Scale", watch_url="https://www.youtube.com/watch?v=m2rEnj4Rf6g"),
    ]
    _set_db_chunks(mock_session, chunks)

    roster = await retriever._lookup_guest_roster("Who has been a guest on Cracking the Maturity Code?")
    assert roster is not None
    assert roster.metadata.get("guest_counts") == {"tnt": 0, "ctmc": 2}
    assert "Gary Lyng" not in roster.content
    assert "**Bill Schmarzo**" in roster.content and "**Tabitha Dunn**" in roster.content


# ==============================================================================
# 3. No fabrication: no verified records -> no roster evidence
# ==============================================================================

@pytest.mark.asyncio
async def test_roster_returns_none_without_records(retriever, mock_session):
    _set_db_chunks(mock_session, [])
    roster = await retriever._lookup_guest_roster("List all podcast guests.")
    assert roster is None


# ==============================================================================
# 4. Named-person queries bypass the roster path
# ==============================================================================

@pytest.mark.asyncio
async def test_roster_skips_named_person_queries(retriever, mock_session):
    chunks = [create_guest_chunk("c1", "Gary Lyng", episode_number=27,
                                 episode_title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
                                 watch_url="https://www.youtube.com/watch?v=FrhkVtVsGK0")]
    _set_db_chunks(mock_session, chunks)

    roster = await retriever._lookup_guest_roster("Has Gary Lyng appeared on the podcast?")
    assert roster is None


# ==============================================================================
# 5. Live YouTube enrichment merges without duplicating indexed episodes
# ==============================================================================

@pytest.mark.asyncio
async def test_roster_youtube_enrichment_dedupes_by_episode_number(
    mock_embedding_service, mock_session
):
    indexed = create_guest_chunk("c27", "Gary Lyng", "Executive GTM Leader", episode_number=27,
                                 episode_title="Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
                                 watch_url="https://www.youtube.com/watch?v=FrhkVtVsGK0")
    _set_db_chunks(mock_session, [indexed])

    from app.retrieval.youtube_service import YouTubeVideoMetadata

    def vid(video_id, title, guest, ep_num, is_episode=True):
        return YouTubeVideoMetadata(
            video_id=video_id, title=title, description="", published_at="",
            published_date="", canonical_url=f"https://www.youtube.com/watch?v={video_id}",
            channel_id="UC096iJatjqhDG0JQrjtEK2Q", channel_title="The Nav Thethi Show",
            is_episode=is_episode, episode_number=ep_num, guest_name=guest,
        )

    yt = AsyncMock(spec=YouTubePodcastService)
    yt.primary_channel_id = "UC096iJatjqhDG0JQrjtEK2Q"
    yt.secondary_channel_id = "UCAXegx7fGly_3S-urgpg3vQ"
    # Live channel already knows ep 27 (same guest) plus a brand-new ep 28 guest
    yt.get_channel_videos = AsyncMock(return_value=[
        vid("FrhkVtVsGK0", "Why AI Model Collapse Is the Ultimate Enterprise GTM Risk | Gary Lyng | E27", "Gary Lyng", 27),
        vid("N3wVidE000", "Brand New Topic | Dana Newcomer | E28", "Dana Newcomer", 28),
    ])

    retriever = Retriever(
        session=mock_session,
        embedding_service=mock_embedding_service,
        youtube_service=yt,
    )

    roster = await retriever._lookup_guest_roster("List all podcast guests.")
    assert roster is not None
    assert roster.metadata.get("guest_counts", {}).get("tnt") == 2
    assert "**Dana Newcomer**" in roster.content
    assert "N3wVidE000" in roster.content            # new live episode link included
    assert roster.content.count("watch?v=FrhkVtVsGK0") == 1  # ep27 not duplicated


# ==============================================================================
# 6. Data-quality cleanup: inverted role|guest metadata, junk labels, placeholders
# ==============================================================================

@pytest.mark.parametrize("name,role,expect_name", [
    ("Celebrity CMO", "Jeffrey Hayzlett", "Jeffrey Hayzlett"),
    ("HBR PMI Exec", "Antonio Nieto-Rodriguez", "Antonio Nieto-Rodriguez"),
    ("Speaking Coach", "Dr. Dennis Cummins", "Dr. Dennis Cummins"),
])
def test_inverted_guest_fields_swapped(name, role, expect_name):
    assert Retriever._fix_inverted_guest_fields(name, role)[0] == expect_name


def test_inverted_guest_fields_untouched_for_real_guest():
    assert Retriever._fix_inverted_guest_fields("Gary Lyng", "Executive GTM Leader") == ("Gary Lyng", "Executive GTM Leader")


def test_non_person_guest_labels_rejected():
    assert Retriever._is_non_person_guest_label("Future of the C Suite Series") is True
    assert Retriever._is_non_person_guest_label("Channel Trailer") is True
    assert Retriever._is_non_person_guest_label("Gary Lyng") is False


def test_generic_episode_titles_detected():
    assert Retriever._is_generic_episode_title("Podcast Episode") is True
    assert Retriever._is_generic_episode_title("Episode 3") is True
    assert Retriever._is_generic_episode_title("") is True
    assert Retriever._is_generic_episode_title("Beyond Productivity: Turning AI into an Economic Asset") is False


def test_implausible_episode_numbers_clamped():
    assert Retriever._normalize_episode_number(2026) is None   # a year in the title, not an ep
    assert Retriever._normalize_episode_number("17") == 17
    assert Retriever._normalize_episode_number(None) is None
    assert Retriever._normalize_episode_number("The 2026 Enterprise Audit") is None


def test_junk_roster_roles_dropped_or_capped():
    assert Retriever._clean_roster_role("Not explicitly stated in the transcript; referred to by first name only") == ""
    long_role = "A" * 200
    cleaned = Retriever._clean_roster_role(long_role)
    assert len(cleaned) < len(long_role) and cleaned.endswith("…")


@pytest.mark.asyncio
async def test_live_inverted_role_metadata_merges_into_real_guest(
    mock_embedding_service, mock_session
):
    """A live title parsed as guest_name='Celebrity CMO', guest_role='Jeffrey Hayzlett'
    must fold into the existing Jeffrey Hayzlett record, not create a role-guest entry."""
    _set_db_chunks(mock_session, [])
    from app.retrieval.youtube_service import YouTubeVideoMetadata
    yt = AsyncMock(spec=YouTubePodcastService)
    yt.primary_channel_id = "UC096iJatjqhDG0JQrjtEK2Q"
    yt.secondary_channel_id = "UCAXegx7fGly_3S-urgpg3vQ"
    yt.get_channel_videos = AsyncMock(return_value=[
        YouTubeVideoMetadata(
            video_id="s6lzoXCJqI8", title="E11: Celebrity CMO (Jeffrey Hayzlett) | Personal Brand",
            description="", published_at="", published_date="",
            canonical_url="https://www.youtube.com/watch?v=s6lzoXCJqI8",
            channel_id="UC096iJatjqhDG0JQrjtEK2Q", channel_title="The Nav Thethi Show",
            is_episode=True, episode_number=11,
            guest_name="Celebrity CMO", guest_role="Jeffrey Hayzlett",
        ),
    ])
    retriever = Retriever(session=mock_session,
                          embedding_service=mock_embedding_service,
                          youtube_service=yt)
    roster = await retriever._lookup_guest_roster("List all podcast guests.")
    assert roster is not None
    content = roster.content
    assert "**Celebrity CMO**" not in content
    assert "**Jeffrey Hayzlett**" in content
    assert roster.metadata.get("guest_counts", {}).get("tnt") == 1


@pytest.mark.asyncio
async def test_roster_suppresses_placeholder_and_junk_metadata(mock_session, retriever):
    """Placeholder titles, series-as-guest labels, years-as-episode-numbers and
    misattributed transcript mentions must not reach the rendered roster."""
    chunks = [
        # Real, verified chunk
        create_guest_chunk("c19", "Bill Schmarzo", "AI & Big Data Strategist", show_name="Cracking the Maturity Code",
                           episode_number=19, episode_title="Beyond Productivity: Turning AI into an Economic Asset",
                           watch_url="https://www.youtube.com/watch?v=oxcKCAV6N6I"),
        # Placeholder-title chunk with several "guests" attributed from a transcript scrape
        create_guest_chunk("j1", "Antonio Nieto-Rodriguez", "Not explicitly stated in the transcript",
                           show_name="Cracking the Maturity Code", episode_number=1,
                           episode_title="Podcast Episode", watch_url="https://www.youtube.com/watch?v=Q1NoprQy21A"),
        create_guest_chunk("j2", "Scott Brinker", "Editor at ChiefMartec.com",
                           show_name="Cracking the Maturity Code", episode_number=1,
                           episode_title="Podcast Episode", watch_url="https://www.youtube.com/watch?v=Q1NoprQy21A"),
        # A series label parsed as a guest, with a year parsed as an episode number
        create_guest_chunk("j3", "Future of the C Suite Series", "",
                           show_name="Cracking the Maturity Code", episode_number=2026,
                           episode_title="Stop Funding Transformation Theater: The 2026 Enterprise Audit",
                           watch_url="https://www.youtube.com/watch?v=8P4Zq3NMndI"),
    ]
    _set_db_chunks(mock_session, chunks)
    roster = await retriever._lookup_guest_roster("List all podcast guests.")
    assert roster is not None
    content = roster.content
    assert "**Bill Schmarzo**" in content
    assert "Podcast Episode" not in content          # placeholder titles removed
    assert "Episode 2026" not in content             # year-as-episode-number removed
    assert "Future of the C Suite Series" not in content  # non-person label removed
    # Placeholder-title claims cannot be placed on the shared video: never rendered at all
    assert "watch?v=Q1NoprQy21A" not in content


@pytest.mark.asyncio
async def test_roster_same_video_variants_collapse_to_best_record(mock_session, retriever):
    """Same guest, same YouTube video under two parsed episode numbers -> one record."""
    chunks = [
        create_guest_chunk("c16", "Christelle El Metni", "Sales leader", show_name="Cracking the Maturity Code",
                           episode_number=16, episode_title="Why Customers Hate Repeating Their Story",
                           watch_url="https://www.youtube.com/watch?v=v6fsWv042SE"),
        create_guest_chunk("j9", "Christelle El Metni", "Sales leader", show_name="Cracking the Maturity Code",
                           episode_number=3, episode_title="Podcast Episode",
                           watch_url="https://www.youtube.com/watch?v=v6fsWv042SE&t=40s"),
        create_guest_chunk("j10", "Christelle El Metni", "Sales leader", show_name="Cracking the Maturity Code",
                           episode_number=3, episode_title="Episode 3", watch_url=""),
    ]
    _set_db_chunks(mock_session, chunks)
    roster = await retriever._lookup_guest_roster("List all podcast guests.")
    assert roster is not None
    lines = [ln for ln in roster.content.splitlines() if ln.startswith("- **Christelle El Metni**")]
    assert len(lines) == 1
    assert "Episode 16" in lines[0]
    assert "Podcast Episode" not in roster.content
