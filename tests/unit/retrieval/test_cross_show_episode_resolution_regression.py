"""Unit and regression tests for cross-show episode identity resolution and YouTube isolation.

Covers all 8 scenarios required by the cross-show episode resolution specification:
1. CTMC Episode 20 (Tabitha Dunn, m2rEnj4Rf6g, no Gruder)
2. The Nav Thethi Show Episode 20 (David Gruder, Uv8jrBfEzMc, no Tabitha Dunn)
3. Unavailable CTMC Episode 2 (returns None, never substitutes TNT Ep 2)
4. Unspecified Episode 20 (detects both distinct records, asks which show)
5. CTMC Episode 28 (Germain St-Denis, The Boardroom Mistake Killing Transformation, E8KnXgAkLdI)
6. YouTube fallback isolation (strict channel_id, no cross-channel leakage)
7. Alias handling (CTMC aliases, TNTS aliases, unrecognized show names blocked)
8. Synchronous and streaming parity (consistent clarification and explicit retrieval)
"""

from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.conversation.schemas import ConversationContext
from app.db.models import DocumentChunkModel, DocumentModel
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.orchestration.schemas import QARequest, QAStatus
from app.retrieval.retriever import Retriever, extract_clean_episode_title
from app.retrieval.schemas import RetrievalQuery, RetrievalResult, RetrievalScope, RetrievedEvidence
from app.retrieval.youtube_service import YouTubeEpisode, YouTubePodcastService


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


def create_mock_chunk(
    chunk_id: str,
    content: str,
    metadata: dict,
    heading_path: str = "Podcasts > The Nav Thethi Show",
    doc_name: str = "Podcasts.md"
) -> DocumentChunkModel:
    chunk = MagicMock(spec=DocumentChunkModel)
    chunk.id = chunk_id
    chunk.document_id = "doc-123"
    chunk.content = content
    chunk.heading_path = heading_path
    chunk.section = "Podcasts"
    chunk.subsection = metadata.get("show_name") or "The Nav Thethi Show"
    chunk.source_type = "PUBLISHED_CONTENT"
    chunk.scope_type = "shared"
    chunk.persona_id = None
    chunk.token_count = 120
    chunk.embedding = [0.1] * 1536
    chunk.chunk_metadata = dict(metadata)
    chunk.chunk_index = 0
    doc = MagicMock(spec=DocumentModel)
    doc.name = doc_name
    doc.knowledge_base = "Podcasts"
    chunk.document = doc
    return chunk


# ==============================================================================
# Scenario 1: CTMC Episode 20
# ==============================================================================
@pytest.mark.asyncio
async def test_ctmc_episode_20_retrieval(mock_session, mock_embedding_service):
    """Explicit CTMC Episode 20 must retrieve Tabitha Dunn and m2rEnj4Rf6g, not David Gruder."""
    ctmc_chunk = create_mock_chunk(
        chunk_id="chunk-ctmc-ep20",
        content="Why AI Alone Won’t Fix Your CX Strategy | Tabitha Dunn | E20",
        metadata={
            "content_kind": "podcast_episode",
            "show_name": "Cracking the Maturity Code with Nav Thethi",
            "episode_number": 20,
            "guest_name": "Tabitha Dunn",
            "watch_url": "https://www.youtube.com/watch?v=m2rEnj4Rf6g"
        },
        heading_path="Podcasts > Cracking the Maturity Code with Nav Thethi > Why AI Alone Won’t Fix Your CX Strategy | Tabitha Dunn | E20"
    )

    mock_res = MagicMock()
    mock_res.scalars.return_value.all.return_value = [ctmc_chunk]
    mock_session.execute.return_value = mock_res

    yt_service = YouTubePodcastService()
    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=yt_service)

    evidence = await retriever._lookup_exact_episode("Can you share Episode 20 of CTMC?")

    assert evidence is not None
    assert isinstance(evidence, list) is False
    assert evidence.metadata.get("guest_name") == "Tabitha Dunn"
    assert "m2rEnj4Rf6g" in (evidence.metadata.get("watch_url") or "")
    assert "Cracking the Maturity Code" in evidence.metadata.get("show_name")
    assert "Why AI Alone Won’t Fix Your CX Strategy" in evidence.metadata.get("title")
    assert evidence.metadata.get("guest_name") != "David Gruder"


# ==============================================================================
# Scenario 2: The Nav Thethi Show Episode 20
# ==============================================================================
@pytest.mark.asyncio
async def test_tnts_episode_20_retrieval(mock_session, mock_embedding_service):
    """Explicit The Nav Thethi Show Episode 20 must retrieve David Gruder and Uv8jrBfEzMc, not Tabitha Dunn."""
    tnts_chunk = create_mock_chunk(
        chunk_id="chunk-tnts-ep20",
        content="Episode 20: Leadership and Inner Alignment: Overcoming Fear and Building Trust | David Gruder",
        metadata={
            "content_kind": "podcast_episode",
            "show_name": "The Nav Thethi Show",
            "episode_number": 20,
            "episode_title": "Leadership and Inner Alignment: Overcoming Fear and Building Trust",
            "guest_name": "David Gruder",
            "watch_url": "https://www.youtube.com/watch?v=Uv8jrBfEzMc"
        },
        heading_path="Podcasts > The Nav Thethi Show > Episode 20: Leadership and Inner Alignment: Overcoming Fear and Building Trust | David Gruder"
    )

    mock_res = MagicMock()
    mock_res.scalars.return_value.all.return_value = [tnts_chunk]
    mock_session.execute.return_value = mock_res

    yt_service = YouTubePodcastService()
    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=yt_service)

    evidence = await retriever._lookup_exact_episode("Can you share Episode 20 of The Nav Thethi Show?")

    assert evidence is not None
    assert isinstance(evidence, list) is False
    assert evidence.metadata.get("guest_name") == "David Gruder"
    assert "Uv8jrBfEzMc" in (evidence.metadata.get("watch_url") or "")
    assert "The Nav Thethi Show" in evidence.metadata.get("show_name")
    assert "Leadership and Inner Alignment" in evidence.metadata.get("title")
    assert evidence.metadata.get("guest_name") != "Tabitha Dunn"


# ==============================================================================
# Scenario 3: Unavailable CTMC Episode 2
# ==============================================================================
@pytest.mark.asyncio
async def test_unavailable_ctmc_episode_2_no_fallback(mock_session, mock_embedding_service):
    """When CTMC Episode 2 does not exist, return None and never substitute TNT Episode 2."""
    mock_res = MagicMock()
    mock_res.scalars.return_value.all.return_value = []
    mock_session.execute.return_value = mock_res

    yt_service = YouTubePodcastService()
    # Mock youtube service get_episode_by_number to return None for CTMC channel
    with patch.object(yt_service, "get_episode_by_number", return_value=None) as mock_get_ep:
        retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=yt_service)

        evidence = await retriever._lookup_exact_episode("Can you share Episode 2 of CTMC?")
        assert evidence is None

        # Verify get_episode_by_number was called with CTMC channel ID
        mock_get_ep.assert_called_once_with(2, channel_id="UCAXegx7fGly_3S-urgpg3vQ")


# ==============================================================================
# Scenario 4: Unspecified Episode 20 Ambiguity Detection
# ==============================================================================
@pytest.mark.asyncio
async def test_unspecified_episode_20_detects_both_records(mock_session, mock_embedding_service):
    """Unspecified Episode 20 must detect both independent episode records across shows and flag ambiguity."""
    tnt_chunk = create_mock_chunk(
        chunk_id="chunk-tnt-20",
        content="Episode 20: Leadership and Inner Alignment",
        metadata={
            "content_kind": "podcast_episode",
            "show_name": "The Nav Thethi Show",
            "episode_number": 20,
            "guest_name": "David Gruder",
            "watch_url": "https://www.youtube.com/watch?v=Uv8jrBfEzMc"
        },
        heading_path="Podcasts > The Nav Thethi Show > Episode 20: Leadership and Inner Alignment"
    )
    ctmc_chunk = create_mock_chunk(
        chunk_id="chunk-ctmc-20",
        content="Why AI Alone Won’t Fix Your CX Strategy | Tabitha Dunn | E20",
        metadata={
            "content_kind": "podcast_episode",
            "show_name": "Cracking the Maturity Code with Nav Thethi",
            "episode_number": 20,
            "guest_name": "Tabitha Dunn",
            "watch_url": "https://www.youtube.com/watch?v=m2rEnj4Rf6g"
        },
        heading_path="Podcasts > Cracking the Maturity Code with Nav Thethi > Why AI Alone Won’t Fix Your CX Strategy | Tabitha Dunn | E20"
    )

    mock_res = MagicMock()
    mock_res.scalars.return_value.all.return_value = [tnt_chunk, ctmc_chunk]
    mock_session.execute.return_value = mock_res

    yt_service = YouTubePodcastService()
    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=yt_service)

    evidence_list = await retriever._lookup_exact_episode("Can you share Episode 20?")

    assert isinstance(evidence_list, list)
    assert len(evidence_list) == 2

    shows = {e.metadata.get("show_name") for e in evidence_list}
    guests = {e.metadata.get("guest_name") for e in evidence_list}

    assert "The Nav Thethi Show" in shows
    assert "Cracking the Maturity Code" in shows
    assert "David Gruder" in guests
    assert "Tabitha Dunn" in guests

    assert evidence_list[0].metadata.get("ambiguous_episode_referent") is True
    ambig_eps = evidence_list[0].metadata.get("ambiguous_episodes") or []
    assert len(ambig_eps) == 2

    # Verify clarification prompt builder formatting
    clarification = ConversationQAOrchestrator._build_ambiguous_episode_clarification(ambig_eps)
    assert "The Nav Thethi Show" in clarification
    assert "Cracking the Maturity Code" in clarification
    assert "Which show were you looking for?" in clarification


# ==============================================================================
# Scenario 5: CTMC Episode 28 (Germain St-Denis)
# ==============================================================================
@pytest.mark.asyncio
async def test_ctmc_episode_28_retrieval(mock_session, mock_embedding_service):
    """CTMC Episode 28 must retrieve Germain St-Denis with the correct published title and URL."""
    ctmc28_chunk = create_mock_chunk(
        chunk_id="chunk-ctmc-ep28",
        content="Guest **Germain St-Denis** Creator of the People First Framework",
        metadata={
            "content_kind": "podcast_episode",
            "show_name": "Cracking the Maturity Code with Nav Thethi",
            "episode_number": 28,
            "episode_title": "Episode 28",  # Generic in DB
            "guest_name": "Germain St-Denis",
            "watch_url": "https://www.youtube.com/watch?v=E8KnXgAkLdI"
        },
        heading_path="Podcast Episode Report: The Boardroom Mistake Killing Transformation | Germain St-Denis | E28 > Participants > Guest"
    )

    mock_res = MagicMock()
    mock_res.scalars.return_value.all.return_value = [ctmc28_chunk]
    mock_session.execute.return_value = mock_res

    yt_service = YouTubePodcastService()
    retriever = Retriever(session=mock_session, embedding_service=mock_embedding_service, youtube_service=yt_service)

    evidence = await retriever._lookup_exact_episode("Can you share Episode 28 of CTMC?")

    assert evidence is not None
    assert evidence.metadata.get("guest_name") == "Germain St-Denis"
    assert "E8KnXgAkLdI" in (evidence.metadata.get("watch_url") or "")
    assert evidence.metadata.get("title") == "The Boardroom Mistake Killing Transformation"


# ==============================================================================
# Scenario 6: YouTube Fallback Channel Isolation
# ==============================================================================
@pytest.mark.asyncio
async def test_youtube_fallback_channel_isolation():
    """A CTMC lookup must use CTMC channel ID, and never fall back to primary channel."""
    yt_service = YouTubePodcastService()

    fake_tnt_video = MagicMock()
    fake_tnt_video.is_episode = True
    fake_tnt_video.episode_number = 20
    fake_tnt_video.channel_id = "UC096iJatjqhDG0JQrjtEK2Q"
    fake_tnt_video.title = "TNT Ep 20"

    with patch.object(yt_service, "get_channel_videos", return_value=[fake_tnt_video]):
        # CTMC lookup requesting CTMC channel
        ep = await yt_service.get_episode_by_number(20, channel_id="UCAXegx7fGly_3S-urgpg3vQ")
        # Since fake_tnt_video belongs to UC096..., it must NOT be returned for UCAX...
        assert ep is None

        # Existing channel-less callers retain intended default behavior
        ep_default = await yt_service.get_episode_by_number(20, channel_id=None)
        assert ep_default is not None


# ==============================================================================
# Scenario 7: Alias Handling
# ==============================================================================
def test_alias_handling_and_unrecognized_shows():
    """Verify supported CTMC & TNT aliases, and ensure unrecognized shows are flagged as unverified."""
    yt_service = YouTubePodcastService()

    # CTMC aliases
    for q in [
        "Can you share Episode 20 of CTMC?",
        "Can you share Episode 20 of cmtc?",
        "Can you share Episode 20 of CTM?",
        "Can you share Episode 20 of Maturity Code?",
        "Can you share Episode 20 of Cracking the Maturity Code?"
    ]:
        cid, name, unverified = yt_service.resolve_channel_target(q, default_to_primary=False)
        assert cid == "UCAXegx7fGly_3S-urgpg3vQ", f"Failed for query: {q}"
        assert unverified is False, f"Flagged unverified for valid query: {q}"

    # TNT aliases
    for q in [
        "Can you share Episode 20 of The Nav Thethi Show?",
        "Can you share Episode 20 of Nav Thethi Show?",
        "Can you share Episode 20 of TNT?",
        "Can you share Episode 20 of TNTS?",
        "Can you share Episode 20 of Nav Thethi podcast?"
    ]:
        cid, name, unverified = yt_service.resolve_channel_target(q, default_to_primary=False)
        assert cid == "UC096iJatjqhDG0JQrjtEK2Q", f"Failed for query: {q}"
        assert unverified is False, f"Flagged unverified for valid query: {q}"

    # Unrecognized show names must NOT accidentally become unrestricted lookups
    for q in [
        "Can you share Episode 20 of CTNC?",
        "Can you share Episode 20 of The Daily Tech Show?",
        "Can you share Episode 20 of Marketing Over Coffee podcast?"
    ]:
        cid, name, unverified = yt_service.resolve_channel_target(q, default_to_primary=False)
        assert unverified is True, f"Unrecognized show was not flagged unverified: {q}"
        assert cid is None, f"Unrecognized show resolved to a channel ID: {q}"


# ==============================================================================
# Scenario 8: Synchronous and Streaming Parity
# ==============================================================================
@pytest.mark.asyncio
async def test_sync_and_stream_parity_for_ambiguous_episodes(mock_session, mock_embedding_service):
    """Verify both synchronous and streaming paths handle ambiguous show requests consistently."""
    tnt_chunk = create_mock_chunk(
        chunk_id="chunk-tnt-20",
        content="Episode 20: Leadership and Inner Alignment",
        metadata={
            "content_kind": "podcast_episode",
            "show_name": "The Nav Thethi Show",
            "episode_number": 20,
            "guest_name": "David Gruder",
            "title": "Leadership and Inner Alignment: Overcoming Fear and Building Trust",
            "watch_url": "https://www.youtube.com/watch?v=Uv8jrBfEzMc"
        },
        heading_path="Podcasts > The Nav Thethi Show > Episode 20: Leadership and Inner Alignment"
    )
    ctmc_chunk = create_mock_chunk(
        chunk_id="chunk-ctmc-20",
        content="Why AI Alone Won’t Fix Your CX Strategy | Tabitha Dunn | E20",
        metadata={
            "content_kind": "podcast_episode",
            "show_name": "Cracking the Maturity Code with Nav Thethi",
            "episode_number": 20,
            "guest_name": "Tabitha Dunn",
            "title": "Why AI Alone Won’t Fix Your CX Strategy",
            "watch_url": "https://www.youtube.com/watch?v=m2rEnj4Rf6g"
        },
        heading_path="Podcasts > Cracking the Maturity Code with Nav Thethi > Why AI Alone Won’t Fix Your CX Strategy | Tabitha Dunn | E20"
    )

    retrieval_res = RetrievalResult(
        query="Can you share Episode 20?",
        evidence=[
            RetrievedEvidence(
                chunk_id="chunk-tnt-20",
                document_id="doc-1",
                document_name="Podcasts.md",
                content="Episode 20",
                heading_path="The Nav Thethi Show",
                section="Podcasts",
                subsection="The Nav Thethi Show",
                source_type="PUBLISHED_CONTENT",
                scope_type="shared",
                persona_id=None,
                token_count=50,
                similarity_score=1.0,
                metadata={
                    "show_name": "The Nav Thethi Show",
                    "episode_number": 20,
                    "guest_name": "David Gruder",
                    "title": "Leadership and Inner Alignment: Overcoming Fear and Building Trust",
                    "watch_url": "https://www.youtube.com/watch?v=Uv8jrBfEzMc",
                    "ambiguous_episode_referent": True,
                    "ambiguous_episodes": [
                        {
                            "show_name": "The Nav Thethi Show",
                            "episode_number": 20,
                            "title": "Leadership and Inner Alignment: Overcoming Fear and Building Trust",
                            "guest_name": "David Gruder",
                            "watch_url": "https://www.youtube.com/watch?v=Uv8jrBfEzMc"
                        },
                        {
                            "show_name": "Cracking the Maturity Code",
                            "episode_number": 20,
                            "title": "Why AI Alone Won’t Fix Your CX Strategy",
                            "guest_name": "Tabitha Dunn",
                            "watch_url": "https://www.youtube.com/watch?v=m2rEnj4Rf6g"
                        }
                    ]
                }
            ),
            RetrievedEvidence(
                chunk_id="chunk-ctmc-20",
                document_id="doc-2",
                document_name="Podcasts.md",
                content="Why AI Alone Won’t Fix Your CX Strategy",
                heading_path="Cracking the Maturity Code",
                section="Podcasts",
                subsection="Cracking the Maturity Code",
                source_type="PUBLISHED_CONTENT",
                scope_type="shared",
                persona_id=None,
                token_count=50,
                similarity_score=1.0,
                metadata={
                    "show_name": "Cracking the Maturity Code",
                    "episode_number": 20,
                    "guest_name": "Tabitha Dunn",
                    "title": "Why AI Alone Won’t Fix Your CX Strategy",
                    "watch_url": "https://www.youtube.com/watch?v=m2rEnj4Rf6g",
                    "ambiguous_episode_referent": True,
                    "ambiguous_episodes": [
                        {
                            "show_name": "The Nav Thethi Show",
                            "episode_number": 20,
                            "title": "Leadership and Inner Alignment: Overcoming Fear and Building Trust",
                            "guest_name": "David Gruder",
                            "watch_url": "https://www.youtube.com/watch?v=Uv8jrBfEzMc"
                        },
                        {
                            "show_name": "Cracking the Maturity Code",
                            "episode_number": 20,
                            "title": "Why AI Alone Won’t Fix Your CX Strategy",
                            "guest_name": "Tabitha Dunn",
                            "watch_url": "https://www.youtube.com/watch?v=m2rEnj4Rf6g"
                        }
                    ]
                }
            )
        ],
        total_found=2,
        retrieval_metadata={
            "ambiguous_episode_referent": True,
            "ambiguous_episodes": [
                {
                    "show_name": "The Nav Thethi Show",
                    "episode_number": 20,
                    "title": "Leadership and Inner Alignment: Overcoming Fear and Building Trust",
                    "guest_name": "David Gruder",
                    "watch_url": "https://www.youtube.com/watch?v=Uv8jrBfEzMc"
                },
                {
                    "show_name": "Cracking the Maturity Code",
                    "episode_number": 20,
                    "title": "Why AI Alone Won’t Fix Your CX Strategy",
                    "guest_name": "Tabitha Dunn",
                    "watch_url": "https://www.youtube.com/watch?v=m2rEnj4Rf6g"
                }
            ]
        }
    )

    orchestrator = ConversationQAOrchestrator(session=mock_session)
    mock_res = MagicMock()
    mock_res.scalars.return_value.all.return_value = ["Podcasts"]
    mock_session.execute.return_value = mock_res

    mock_guest = MagicMock()
    mock_guest.session_id = "66666666-7777-8888-9999-000000000000"
    mock_guest.token_hash = "mock_hash"
    orchestrator.guest_session_service = AsyncMock()
    orchestrator.guest_session_service.resolve = AsyncMock(return_value=mock_guest)
    orchestrator.fact_ledger_service = AsyncMock()
    orchestrator.fact_ledger_service.get_facts_for_conversation = AsyncMock(return_value=[])
    orchestrator.user_memory_service = AsyncMock()
    orchestrator.user_memory_service.get_memory_profile = AsyncMock(return_value={})
    orchestrator.appointment_booking_service = AsyncMock()
    orchestrator.appointment_booking_service.get_active_booking = AsyncMock(return_value=None)
    orchestrator._retrieve = AsyncMock(return_value=retrieval_res)

    mock_intent = MagicMock()
    mock_intent.query = "Can you share Episode 20?"
    mock_intent.intent_type.value = "informational"
    mock_intent.confidence = 1.0
    mock_intent.metadata = {}
    orchestrator._analyze_intent = AsyncMock(return_value=mock_intent)

    mock_conv_context = ConversationContext(
        conversation_id="11111111-2222-3333-4444-555555555555",
        session_id="66666666-7777-8888-9999-000000000000",
        recent_messages=[],
        metadata={}
    )

    req = QARequest(
        question="Can you share Episode 20?",
        conversation_id="11111111-2222-3333-4444-555555555555",
        session_id="66666666-7777-8888-9999-000000000000"
    )

    with patch.object(orchestrator, "_load_conversation_context", new_callable=AsyncMock) as mock_ctx, \
         patch.object(orchestrator, "_persist_conversation", new_callable=AsyncMock):
        mock_ctx.return_value = mock_conv_context

        # Synchronous response
        sync_resp = await orchestrator.answer(req)
        assert sync_resp.status == QAStatus.SUCCESS

        # Streaming response
        stream_tokens = []
        stream_done_answer = None
        async for chunk in orchestrator.answer_stream(req):
            if chunk.get("type") == "token":
                stream_tokens.append(chunk["token"])
            elif chunk.get("type") == "done":
                stream_done_answer = chunk["answer"]

        # Verify parity
        assert stream_done_answer == sync_resp.answer
        assert "".join(stream_tokens) == sync_resp.answer
        assert "Which show were you looking for?" in sync_resp.answer
